"""Exercise the production PTX page and tile mailboxes with an isolated wrong CUDA backing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from cases import ROOT, case
from source_session import identity, put


def execute(directory, name, command, gpu=True):
    if gpu:
        def sample():
            return [subprocess.check_output(["nvidia-smi", flag, "--format=csv,noheader,nounits"],
                                            text=True).strip() for flag in
                    ("--query-compute-apps=pid", "--query-gpu=utilization.gpu")]
        pids, utilization = sample()
        if not pids and int(utilization) >= 50:
            time.sleep(2)
            pids, utilization = sample()
        if pids or int(utilization) >= 50:
            put(directory / (name + "-deferred.json"), {"pids": pids, "utilization": utilization})
            raise SystemExit(75)
    with (directory / (name + ".json")).open("x") as out, (directory / (name + ".log")).open("x") as err:
        subprocess.run(command, stdout=out, stderr=err, check=True, env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0"})
    return json.loads((directory / (name + ".json")).read_text())


def read(path):
    return json.loads(path.read_text())


def delivery(counters, h2d):
    assert counters["captured_d2h_bytes"] == 8192
    assert counters["delivered_h2d_bytes"] == h2d
    assert counters["external_read_bytes"] >= h2d
    assert counters["pinned_before_consumer_mapping"] == counters["cache_selections"] + counters["nand_selections"]
    assert counters["nand_selections"] and counters["mapped_fragments"] >= counters["pinned_before_consumer_mapping"]
    assert not any(counters[key] for key in ("host_failures", "outstanding_attempts", "outstanding_tickets"))


def pages(args, out):
    rows = []
    for unit in (32, 64, 4096):
        for mode in ("ram_store", "ssd_store"):
            dest = out / f"{unit}-{mode}"
            dest.mkdir()
            session = case(bytes(8192), dest / "weights.store", mode=mode)
            session["gpu_request_bytes"] = unit
            session["time"] = {**session["time"], "contract": "ptx_observed_fifo_v1",
                               "arrival_source": "observed_fifo_cohorts"}
            put(dest / "session.json", session)
            measured = execute(dest, "converted", [args.result, "check-protocol", dest / "trace", "1000000", dest / "session.json"])
            trace = execute(dest, "replayed", [args.result, "replay", "--trace", dest / "trace"], gpu=False)
            media = read(dest / "trace/selected-media.json")
            counters = media["data_delivery"]
            delivery(counters, 3 * 8192)
            assert measured["poisoned_before_each_epoch"] and measured["status"] == "passed" and measured["trace_complete"]
            assert measured["requests_per_epoch"] == 8192 // unit
            assert trace["status"] == "passed" and trace["requests"] == 3 * measured["requests_per_epoch"]
            assert trace["model_end_ps"] == measured["final_model_ps"] and trace["drained"]
            rows.append({"unit": unit, "mode": mode, "requests": trace["requests"], "cohorts": trace["batches"],
                         "trace_model_end_ps": trace["model_end_ps"], "data": counters})
    return rows


def tiles(args, out):
    rows = []
    catalog = ROOT / "tests/platform/cases-v2.json"
    oracle = None
    for mode in ("timing_only", "ram_store", "ssd_store"):
        dest = out / mode
        dest.mkdir()
        session = case(bytes(8192), dest / "weights.store", mode=mode, channels=16, remap="c10")
        config = dest / "session.json"
        put(config, session)

        def run(binary, action, name, *more):
            return execute(dest, name, [binary, "contract-test", action, catalog, config, args.cupti, dest / name, *more])

        if mode == "timing_only":
            run(args.native, "tile-plan", "plan")
            run(args.native, "tile-calibrate", "native", dest / "plan/plan.json")
            oracle = identity(dest / "native/unsliced.f32")
            assert identity(dest / "native/sliced.f32") == oracle
        profile = out / "timing_only/native/compute-profile.json"
        run(args.result, "tile-plan", "armed", profile)
        run(args.result, "tile-run", "measured", dest / "armed/plan.json", profile, "0")
        measured = read(dest / "measured/result.json")
        assert measured["status"] == "passed" and identity(dest / "measured/controlled.f32") == oracle
        assert int(measured["actual_source_loads"]) == 6144 and int(measured["tiles"]) == 192
        assert int(measured["target"]["parent_reads_completed"]) == 128 and int(measured["target"]["ready_reuses"]) == 64
        row = {"mode": mode, "tiles": 192, "loads": 6144, "parents": 128, "reuses": 64, "output_sha256": oracle,
               "target_elapsed_ps": int(measured["target"]["elapsed_ps"]), "profile_sha256": identity(profile)}
        if mode != "timing_only":
            delivery(measured["data_delivery"], 8192)
            row["data"] = measured["data_delivery"]
            assert row["target_elapsed_ps"] == rows[0]["target_elapsed_ps"]
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frontend", choices=["pages", "tiles"], required=True)
    for arg in ("out", "result"):
        p.add_argument("--" + arg, required=True, type=Path)
    for arg in ("native", "cupti"):
        p.add_argument("--" + arg, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = pages(args, args.out) if args.frontend == "pages" else tiles(args, args.out)
    put(args.out / "summary.json", {"status": "passed", "frontend": args.frontend, "probe_sha256": identity(args.result),
                                   "arrival_source": "observed_fifo_cohorts" if args.frontend == "pages" else "logical_dependencies",
                                   "rows": rows})


if __name__ == "__main__":
    main()
