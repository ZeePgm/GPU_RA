"""Check the public Host replay with a valid container carrying one wrong frozen cost."""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/vllm")]
from replay import replay
from src.adapters.vllm.common import canonical, expect, read, sha, write


def check_cost(trace, output):
    header_file = trace / "header.json"
    footer_file = trace / "footer.json"
    original = {"header": sha(header_file), "footer": sha(footer_file)}
    output.mkdir(parents=True, exist_ok=False)
    derived = output / "wrong-cost"
    shutil.copytree(trace, derived, ignore=shutil.ignore_patterns("header.json", "footer.json"))
    header = read(header_file)
    footer = read(footer_file)
    expect(footer["header_sha256"] == canonical(header), "SOURCE_ENVELOPE_MISMATCH")
    row = header["costs"][0]
    expect(row["boundary"] == "1/prefix" and not row["tile"], "UNEXPECTED_FIRST_COST")
    old_cost = row["cost_ps"]
    row["cost_ps"] = str(int(old_cost) + 1)
    footer["header_sha256"] = canonical(header)
    write(derived / "header.json", header)
    write(derived / "footer.json", footer)
    expect(read(derived / "footer.json")["header_sha256"] == canonical(read(derived / "header.json")),
           "DERIVED_ENVELOPE_MISMATCH")
    for chunk in footer["chunks"]:
        expect(sha(derived / chunk["file"]) == chunk["sha256"], "DERIVED_CHUNK_MISMATCH")
    outcome = replay(derived, "PROFILE_BOUNDARY_MISMATCH")
    expect(not outcome["target_valid"] and not outcome["replay_complete"], "WRONG_COST_ACCEPTED")
    expect(original == {"header": sha(header_file), "footer": sha(footer_file)}, "SOURCE_CHANGED")
    write(output / "cost-replay.json", {
        "status": "passed", "original": original, "boundary": row["boundary"],
        "old_cost_ps": old_cost, "derived_cost_ps": row["cost_ps"],
        "derived_header_digest": footer["header_sha256"],
        "valid_envelope": True, "public_replay": outcome,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_cost(args.trace, args.output)
