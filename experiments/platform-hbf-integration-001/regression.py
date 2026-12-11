"""Run upstream CTest and exercise the original host evidence formats."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from run import ROOT, put


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ctest-build", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    build = args.ctest_build.resolve()
    with (out / "ctest.log").open("x") as stream:
        subprocess.run(["ctest", "--test-dir", str(build), "-j", "6", "--output-on-failure"],
                       check=True, stdout=stream, stderr=subprocess.STDOUT)
    summary = re.search(r"100% tests passed, 0 tests failed out of (\d+)", (out / "ctest.log").read_text())
    if not summary or int(summary[1]) != 542:
        raise ValueError("missing complete upstream suite")
    with (out / "ptx-address.log").open("x") as stream:
        subprocess.run([sys.executable, "-B", "-m", "unittest", "test_lookup"], cwd=ROOT / "ptx",
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    results = {}
    for mode, config in (("tile", ROOT / "configs/ptx.json"),
                         ("region", ROOT / "configs/matrix.ini")):
        trace = out / (mode + "-trace")
        with (out / (mode + "-record.json")).open("x") as stream:
            subprocess.run([args.cli, mode + "-evidence-fixture", config, trace], stdout=stream, check=True)
        with (out / (mode + "-replay.json")).open("x") as stream:
            subprocess.run([args.cli, "replay", "--trace", trace], stdout=stream, check=True)
        replay = json.loads((out / (mode + "-replay.json")).read_text())
        if not replay["replay_complete"] or replay["status"] != "passed":
            raise ValueError("incomplete legacy replay")
        results[mode] = replay["target_gpu_media_time_ps"]
    put(out / "summary.json", {"status": "passed", "ctest_passed": int(summary[1]),
                              "legacy_replay_target_ps": results})


if __name__ == "__main__":
    main()
