"""Build the public Host reader and check the two archived L20 records on a CPU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/olmoe"))
from replay_cost import check_cost, replay
from src.adapters.vllm.common import expect, product, read, sha, write

BUNDLE_SHA256 = "fa4774b0cecf208ca546e2b27e60b93f4da02b48cafc1cd59c09b03cac8c4f01"
REPORT = ROOT / "reports/platform-moe-001/l20"


def build_host(vendor, work):
    build = work / "build"
    binaries = build / "bin"
    subprocess.run([
        "cmake", "-G", "Ninja", "-S", str(ROOT / "host"), "-B", str(build),
        "-DGPU_RA_BUILD_ACTIVITY=OFF", "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release",
        f"-DLLAMA_VENDOR={vendor}", f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE={binaries}",
    ], check=True)
    log = work / "host-build.log"
    print(f"Building the Host replay reader. Compiler output: {log}", flush=True)
    with log.open("xb") as stream:
        subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--target",
                        "gpu-ra-host-cli", "--parallel", "4"], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    host = binaries / ("gpu-ra-host-cli.exe" if os.name == "nt" else "gpu-ra-host-cli")
    registry = work / "adapters.local.json"
    write(registry, {"schema": 1, "runtime_path": [str(binaries)], "adapters": {
        "host": {"binary": str(host), "products": [product(host)]},
    }})
    os.environ["GPU_RA_ADAPTERS"] = str(registry)
    return host


def check_record(directory, profile, accepted):
    trace = directory / "request-0/trace"
    header = read(trace / "header.json")
    expect(header["profile_sha256"] == sha(profile), "Frozen profile digest differs")
    recorded = [(r["boundary"], r["cost_ps"]) for r in header["costs"]]
    frozen = [(r["boundary"], r["duration_ps"]) for r in read(profile)["rows"]]
    expect(recorded == frozen, "Frozen window costs differ")

    result = replay(trace)
    expect(result == accepted, "Host result differs from the sealed replay receipt")
    worker = read(directory / "worker-0.json")["device"]
    for key in ("target", "hashes", "terminal_tick_ps"):
        expect(result[key] == worker["execution"][key], f"GPU record differs in {key}")

    counts = Counter()
    for chunk in read(trace / "footer.json")["chunks"]:
        for line in (trace / chunk["file"]).read_bytes().splitlines():
            event = json.loads(line)
            counts[event["epoch"], event["event"]] += 1
    phases = []
    witnesses = read(directory / "request-0/witness.json")["phases"]
    for phase, witness in zip(worker["phases"], witnesses, strict=True):
        epoch = phase["epoch"]
        reads = counts[epoch, "READ_COMPLETED"]
        tiles = counts[epoch, "TILE_GPU_COMPLETED"]
        expect(reads == int(phase["cold_parents"]) and tiles == int(phase["tiles"])
               and epoch == witness["epoch"], "Phase counters differ")
        phases.append({**phase, "wall_ns": witness["wall_ns"]})
    expect([(p["epoch"], p["cold_parents"], p["source_loads"]) for p in phases] ==
           [("1", "4", "8192"), ("2", "0", "0")], "Selected W2 access differs")
    return {**result, "phases": phases,
            "request_wall_ns": read(directory / "engine-result.json")["request_wall_ns"][0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this check")
    args = parser.parse_args()
    expect(sha(args.bundle) == BUNDLE_SHA256, "Replay archive SHA-256 differs from this release")
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    inputs = work / "inputs"
    with ZipFile(args.bundle) as archive:
        archive.extractall(inputs)
    host = build_host(inputs / "llama.cpp/vendor", work)
    reference = read(REPORT / "replay.json")
    records = {mode: check_record(inputs / mode, inputs / "calibration/profile.json",
                                  reference["public"]["positive"][mode]) for mode in ("base", "hold")}
    check_cost(inputs / "base/request-0/trace", work / "negative")
    negative = read(work / "negative/cost-replay.json")
    expect(negative["public_replay"] == reference["public_cost_negative"]["public_replay"],
           "Cost control differs from the sealed rejection")
    receipt = {"status": "passed", "checkout": subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "archive_sha256": BUNDLE_SHA256, "host_sha256": sha(host), "records": records,
        "cost_control": negative}
    write(work / "replay-check.json", receipt)
    for mode, result in records.items():
        print(f'{mode}: {result["target_gpu_media_time_ps"]} ps, '
              f'terminal {result["terminal_tick_ps"]} ps, pending {result["target"]["pending"]}')
    print(f'{negative["public_replay"]["error_code"]} (+1 ps)')
    print(work / "replay-check.json")


if __name__ == "__main__":
    main()
