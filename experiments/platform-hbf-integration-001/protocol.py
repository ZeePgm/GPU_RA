"""Record real F16 CUDA load gates, then replay every completion without a visible GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from inference import gpu_sample
from run import configuration, digest, put


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    binary, out = args.bin.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for unit in (4096, 64, 32):
        trial = out / str(unit)
        trial.mkdir()
        trace = trial / "trace"
        cmd = [str(binary), "check-protocol", str(trace), "10000000"]
        if unit != 4096:
            session = configuration(trial, remap="c10")
            session["gpu_request_bytes"] = unit
            put(trial / "session.json", session)
            cmd.append(str(trial / "session.json"))
        observed = gpu_sample()
        if not observed["compute_pids"] and observed["gpu_util_percent"] >= 50:
            time.sleep(2)
            observed = gpu_sample()
        if observed["compute_pids"] or observed["gpu_util_percent"] >= 50:
            put(out / "resource-deferred.json", {"bytes": unit, "observed": observed, "completed": rows})
            raise SystemExit(75)
        with (trial / "record.json").open("x") as stdout, (trial / "record.log").open("x") as stderr:
            subprocess.run(cmd, stdout=stdout, stderr=stderr, check=True)
        with (trial / "replay.json").open("x") as stdout, (trial / "replay.log").open("x") as stderr:
            subprocess.run([str(binary), "replay", "--trace", str(trace)],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, stdout=stdout, stderr=stderr, check=True)
        live = json.loads((trial / "record.json").read_text())
        replay = json.loads((trial / "replay.json").read_text())
        if (live["status"] != "passed" or replay["status"] != "passed" or not live["trace_complete"] or
            live["gate_bytes"] != unit or live["requests_per_epoch"] != 8192 // unit or
            live["trace_records"] != replay["requests"] or live["trace_records"] != 3 * (8192 // unit) or
            live["final_model_ps"] != replay["model_end_ps"] or not replay["drained"]):
            raise ValueError(f"GPU gate or replay mismatch for {unit} bytes")
        if unit != 4096:
            header = json.loads((trace / "header.json").read_text())
            if not header["effective_ini"] or header["gpu_remap"] != "c10" or int(header["gpu_request_bytes"]) != unit:
                raise ValueError("recorded media configuration mismatch")
        rows.append({"gate_bytes": unit, "requests_per_epoch": live["requests_per_epoch"],
                     "recorded_requests": live["trace_records"], "completed_ps": live["final_model_ps"],
                     "replay_completed_ps": replay["model_end_ps"], "observed_before_gpu": observed})
        print(unit, live["trace_records"], live["final_model_ps"], flush=True)
    put(out / "summary.json", {"status": "passed", "epochs": 3, "source_bytes": 8192,
                              "binary_sha256": digest(binary), "rows": rows})


if __name__ == "__main__":
    main()
