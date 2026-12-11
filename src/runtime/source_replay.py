"""Strict semantic verification and counterfactual simulation of logical-dependency cohorts."""
import argparse
import json
from pathlib import Path
from source_session import Session, TIME, identity, js_hash, put, run_schedule, sha


def record(library, config, image, steps, logical, profile):
    if config["time"] != TIME or not config["record_selections"]:
        raise ValueError("logical recording requires the declared time contract and complete selections")
    header = {"library_sha256": identity(library), "image_sha256": sha(image), "config": config,
              "steps": steps, "profile": profile, "format": "model_selected_logical_v1"}
    return {"header": header, "header_sha256": js_hash(header), "logical": logical}


def replay(action, record, library, image, out, override=None):
    h = record["header"]
    if (h["format"] != "model_selected_logical_v1" or js_hash(h) != record["header_sha256"]
            or identity(library) != h["library_sha256"] or sha(image) != h["image_sha256"]
            or h["config"]["time"] != TIME):
        raise ValueError("replay identity mismatch")
    if action not in ("verify", "simulate") or (action == "verify") != (override is None):
        raise ValueError("verify binds the original configuration; simulate requires an override")
    config = dict(h["config"])
    if override:
        allowed = {"effective_ini", "gpu_remap", "gpu_mshrs", "gpu_max_outstanding", "gpu_issue_width", "gpu_merge_reads"}
        if set(override)-allowed:
            raise ValueError("unsupported counterfactual override")
        config.update(override)
    effective_identity = js_hash(config)
    if action == "simulate" and effective_identity == js_hash(h["config"]):
        raise ValueError("counterfactual has unchanged configuration identity")
    out.mkdir(parents=True, exist_ok=False)
    # Same semantic sink with symbolic extents. Physical timestamps belong to the original run.
    replay_config = {**config, "data_mode": "timing_only"}
    put(out/"session.json", replay_config)
    with Session(library, out/"session.json", image) as session:
        logical = run_schedule(session, h["steps"])
    if action == "verify" and logical != record["logical"]:
        raise ValueError("semantic replay mismatch")
    result = {"action": action, "source_header_sha256": record["header_sha256"],
              "effective_config_sha256": effective_identity, "effective_config": config,
              "arrival_source": TIME["arrival_source"], "logical": logical}
    put(out/"result.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["verify", "simulate"])
    for key in ("record", "library", "image", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--override", type=Path)
    a = p.parse_args()
    replay(a.action, json.loads(a.record.read_text()), a.library, a.image.read_bytes(), a.out,
           json.loads(a.override.read_text()) if a.override else None)
