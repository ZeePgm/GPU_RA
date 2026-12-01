"""Freeze the management checkout's source map, integration decision and Git witnesses."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = "dff80177c565776295d861619a51c9fb5e3633c4"
VERSIONS = {"v1": "main", "v2": "codex/v2-readonly", "v3": "codex/v3-joint"}
INTEGRATION = "66fe0f393f392d40ad7ca252cfad3328f7b13914"


def git(*argv):
    return subprocess.check_output(["git", "-C", str(ROOT), *argv])


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def blob(ref, path):
    if path is None:
        return None
    raw = git("show", f"{ref}:{path}")
    return {"path": path, "bytes": len(raw), "sha256": digest(raw),
            "blob": git("rev-parse", f"{ref}:{path}").decode().strip()}


def prepare(dst, pack_path):
    heads = {key: git("rev-parse", ref).decode().strip() for key, ref in VERSIONS.items()}
    entries = [
        ("weight_inventory_registration", "src/ptx/model.cpp", "adapters/llama_cpp/integrated_weights.cu",
         "adapters/llama_cpp/integrated_weights.cu", "joint/source/adapters/llama_cpp/joint_weights.cu", "The public loader registers original CUDA allocations."),
        ("ptx_pass", "ptx/rewrite_ptx.py", "src/ptx.cpp", "src/ptx.cpp", "joint/source/ptx/rewrite_ptx.py", "Use the public build-time PTX pass."),
        ("page_service", "src/ptx/page_service.cu", None, None, "joint/source/adapters/llama_cpp/weight_page_service.cu", "The public runtime owns the page protocol."),
        ("matrix_profile", "src/matrix/matrix.cpp", "platform/matrix.cpp", None, None, "Retain synchronized gap/node/tail calibration and table identity."),
        ("cupti_collector", "src/matrix/matrix.cpp", "platform/matrix.cpp", None, None, "The public port copies packed timestamps. New decoder/window contracts belong to P2."),
        ("framework_admission", "src/ptx/model.cpp", "adapters/llama_cpp/integrated_runner.cpp", "adapters/llama_cpp/integrated_runner.cpp",
         "joint/source/adapters/llama_cpp/integrated_runner.cpp", "Existing graph observations are the source of the later prelaunch admission work."),
        ("experiment_manager", None, "reproduction/experiment.py", "reproduction/experiment.py", "reproduction/experiment.py", "Retain v1 management and the already qualified v2 Linux launcher."),
        ("applicable_AGENTS", None, "AGENTS.md", "AGENTS.md", "AGENTS.md", "Preserve the registered baseline rules and the outer workspace instructions."),
        ("current_roadmap", None, None, None, None, "The source of the current ledger is the managing workspace, outside the three development refs."),
    ]
    mapped = []
    v3_blobs = set()
    for name, pub, v1, v2, v3, reason in entries:
        path = pub or {"experiment_manager": "reproduction/experiment.py", "applicable_AGENTS": "AGENTS.md",
                       "current_roadmap": "docs/platform-v2/roadmap-at-registration.md"}[name]
        sources = {k: blob(heads[k], p) for k, p in zip(heads, (v1, v2, v3))}
        if sources["v3"]:
            v3_blobs.add(sources["v3"]["blob"])
        mapped.append({"feature": name, "public": blob(PUBLIC, pub), "versions": sources,
                       "candidate": {"path": path, "sha256": digest((ROOT/path).read_bytes())},
                       "change_kind": "retain_or_port", "compatibility_reason": reason})
    write(dst/"source-map.json", mapped)
    ancestor_rc = {v: subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", PUBLIC, h]).returncode for v, h in heads.items()}
    write(dst/"integration-manifest.json", {
        "experiment_id": dst.parent.name, "version_refs": VERSIONS, "version_commits": heads, "public": PUBLIC,
        "common_ancestor_v1_public": git("merge-base", heads["v1"], PUBLIC).decode().strip(),
        "public_is_ancestor_exit_codes_before_integration": ancestor_rc,
        "integration": INTEGRATION, "parents": git("show", "-s", "--format=%P", INTEGRATION).decode().split(),
        "tree": git("rev-parse", INTEGRATION+"^{tree}").decode().strip(),
        "conflicts": {"DATASETS.json": "Preserved the v1 run index byte-for-byte.",
                      "src/matrix/gate.hpp": "Public MatrixGate uses the local embedded effective_ini and optional output contracts with Linux paths."},
        "management_paths": ["AGENTS.md", "DATASETS.json", "VERSION_MAP.md", "reproduction", "reports", "evidence", "provenance"],
        "workspace_agents_sha256": digest((ROOT/"docs/platform-v2/workspace-agents.md").read_bytes()),
        "ledger_sha256": digest((ROOT/"docs/platform-v2/roadmap-at-registration.md").read_bytes()),
        "legacy_report": "reports/v1-platform-matrix-001/fresh-table-001.json",
        "comparison_baselines": {"management": heads["v1"], "product": PUBLIC, "numerical": "same candidate, same endpoint, matching native witness"}})
    calibration = {"engine_origin_commit": heads["v1"], "origin_method_introduction": git("rev-parse", "611f0a1").decode().strip(),
                   "historical_run": json.loads(git("show", "main:reports/v1-platform-matrix-001/fresh-table-001.json")),
                   "source_evidence": blob(heads["v1"], "platform/matrix.cpp"),
                   "candidate_evidence": blob(INTEGRATION, "src/matrix/matrix.cpp"),
                   "items": []}
    for name, symbols, status in [
        ("first_use", ["if(o.table.empty())", "model.generate(MatrixGraph::callback", "graph.boundary"], "preserved"),
        ("table", ["segments_sha256", "table.at(\"identity\")==identity"], "preserved"),
        ("collector", ["cuptiActivityGetNextRecord", "cuptiActivityGetNumDroppedRecords"], "preserved"),
        ("shared_engine_and_decoder", [], "pending_PLAT-P2"), ("native_tile_window", [], "pending_PLAT-P2"),
        ("calibration_isolation", [], "pending_PLAT-P2")]:
        calibration["items"].append({"capability": name, "stage": "PLAT-P0" if symbols else "PLAT-P2", "status": status,
                                     "source_evidence": calibration["source_evidence"]["sha256"],
                                     "candidate_evidence": calibration["candidate_evidence"]["sha256"], "symbols": symbols})
    write(dst/"calibration-adoption.json", calibration)
    # The Linux witness database needs only V3 commits/trees and the source-map
    # blobs. No historical payloads are transported. Other refs exist on the endpoint.
    objects = git("rev-list", "--objects", "--no-object-names", "--filter=blob:none", heads["v3"],
                  "^"+heads["v1"], "^"+heads["v2"], "^"+PUBLIC).decode().splitlines()
    with pack_path.open("xb") as out:
        subprocess.run(["git", "-C", str(ROOT), "pack-objects", "--stdout"], check=True, stdout=out,
                       input=("\n".join(sorted(set(objects)|v3_blobs))+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--proof-pack", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.output, args.proof_pack)
