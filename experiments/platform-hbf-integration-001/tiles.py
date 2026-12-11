"""Compare the native sliced and unsliced embedding with real gated CUDA Tile loads."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from inference import gpu_sample
from run import ROOT, configuration, digest, put


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--cupti", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    catalog = ROOT / "tests/platform/cases-v2.json"
    rows = []

    def execute(binary, action, session, dest, *extra):
        sample = gpu_sample()
        if not sample["compute_pids"] and sample["gpu_util_percent"] >= 50:
            time.sleep(2)
            sample = gpu_sample()
        if sample["compute_pids"] or sample["gpu_util_percent"] >= 50:
            put(out / "resource-deferred.json", {"action": action, "observed": sample, "completed": rows})
            raise SystemExit(75)
        command = [binary, "contract-test", action, catalog, session, args.cupti.resolve(), dest, *extra]
        with dest.with_suffix(".json").open("x") as stdout, dest.with_suffix(".log").open("x") as stderr:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True,
                           env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0"})

    for mode in ("timing_only", "ram_store", "ssd_store"):
        trial = out / mode
        trial.mkdir()
        config = configuration(trial, remap="c10")
        config.update(data_mode=mode, store_path=str(trial / "weights.store"))
        session = trial / "session.json"
        put(session, config)
        if mode == "timing_only":
            execute(args.native, "tile-plan", session, out / "plan")
            execute(args.native, "tile-calibrate", session, out / "calibration", out / "plan/plan.json")
        profile = out / "calibration/compute-profile.json"
        execute(args.result, "tile-plan", session, trial / "ready", profile)
        execute(args.result, "tile-run", session, trial / "measurement", trial / "ready/plan.json", profile, "0")
        measured = json.loads((trial / "measurement/result.json").read_text())
        output = digest(trial / "measurement/controlled.f32")
        if (measured["status"] != "passed" or output != digest(out / "calibration/unsliced.f32") or
            output != digest(out / "calibration/sliced.f32") or int(measured["tiles"]) != 192 or
            int(measured["actual_source_loads"]) != 6144 or int(measured["target"]["parent_reads_completed"]) != 128):
            raise ValueError("GPU Tile numerical or demand mismatch")
        row = {"mode": mode, "sha256": output, "tiles": 192, "source_loads": 6144, "unique_requests": 128,
               "same_epoch_reuse": int(measured["target"]["ready_reuses"]),
               "target_elapsed_ps": int(measured["target"]["elapsed_ps"])}
        if mode != "timing_only":
            delivery = measured["data_delivery"]
            if not (delivery["captured_d2h_bytes"] == delivery["delivered_h2d_bytes"] == 8192 and
                    delivery["external_write_bytes"] == 8192 and delivery["external_read_bytes"] == 128*4096):
                raise ValueError("GPU Tile transfer accounting mismatch")
            row.update(delivery)
        rows.append(row)
        print(mode, row["target_elapsed_ps"], output, flush=True)
    put(out / "summary.json", {"status": "passed", "native_probe_sha256": digest(args.native),
                              "gated_probe_sha256": digest(args.result), "cupti_sha256": digest(args.cupti), "rows": rows})


if __name__ == "__main__":
    main()
