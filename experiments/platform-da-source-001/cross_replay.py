"""Predict alternate target configurations from one Region record and check against their live runs."""
import argparse
import json
from pathlib import Path
from cases import ROOT
from source_replay import replay
from source_session import identity, put


def main():
    p = argparse.ArgumentParser()
    for name in ("library", "image", "baseline", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reference", action="append", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    base = json.loads(args.baseline.read_text())
    image = args.image.read_bytes()
    rows = []
    for path in args.reference:
        actual = json.loads(path.read_text())
        key = path.parent.name
        for field in ("image_sha256", "steps", "profile", "library_sha256"):
            if actual["header"][field] != base["header"][field]:
                raise ValueError(f"different {field} in live reference {key}")
        options = actual["header"]["config"]
        original = base["header"]["config"]
        permitted = ("effective_ini", "gpu_remap", "gpu_mshrs", "gpu_max_outstanding", "gpu_issue_width", "gpu_merge_reads")
        override = {k: options[k] for k in permitted if k in options and options[k] != original.get(k)}
        result = replay("simulate", base, args.library, image, args.out / key, override)
        if result["logical"] != actual["logical"]:
            raise ValueError("predicted selections, arrivals, completions or statistics differ for " + key)
        l = result["logical"]
        rows.append({"case": key, "live_record_sha256": identity(path), "override": sorted(override),
                     "target_elapsed_ps": l["target_elapsed_ps"], "parents": len(l["parents"]),
                     "selected_attempts": len(l["selections"]), "all_logical_fields_identical": True})
    put(args.out / "summary.json", {"status": "passed", "source_record_sha256": identity(args.baseline),
        "input_sha256": identity(args.image), "rows": rows, "scope": "fixed verified data-dependent address chain and compute profile"})


if __name__ == "__main__":
    main()
