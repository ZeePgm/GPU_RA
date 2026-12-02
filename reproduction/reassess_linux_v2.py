"""Offline reassessment of the frozen SM89 delivery. Reads sealed files and Git objects only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/platform"))
import acceptance_rules as rules
from acceptance_rules import load, require, sha

EXP = "v1-platform-v2-linux-001"
RELEASE = "e81898e5b76c5f183e6d309c3af8cea8fa599a5e"
RETENTION = "201c4c08036e3582490894636b2a190119ebe1c2"
REPORTS = "reports/" + EXP + "/"
ERRORS = (ValueError, OSError, KeyError, IndexError, TypeError, subprocess.CalledProcessError)


def frozen(path, commit=RELEASE):
    raw = subprocess.check_output(["git", "-C", str(ROOT), "show", commit + ":" + path])
    return json.loads(raw)


def original_report(run):
    return frozen(REPORTS + run + ".json")


class Run:
    def __init__(self, run, data, integrity):
        self.id = run
        self.path = data / run
        manifest = frozen("evidence/" + EXP + "/" + run + "/manifest.json")
        self.inventory = {r["path"]: r for r in manifest["files"]}
        self.verification = integrity[run]
        self.report = original_report(run)
        self.check_file(self.path / "run.json")
        self.record = load(self.path / "run.json")
        require(self.record["experiment_id"] == manifest["experiment_id"] == EXP
                and self.record["run_id"] == manifest["run_id"] == run
                and self.record["code_commit"] == self.report["code_commit"] == manifest["code_commit"]
                and self.verification["report_committed"]
                and frozen(REPORTS + run + ".json", self.verification["report_commit"]) == self.report,
                "Execution and report identity " + run)
        if self.verification["mode"] == "retained":
            require(self.verification["retention_committed"] and not self.verification["full_payload_present"],
                    "Missing retention commit")
        else:
            require(self.verification["full_payload_present"], "Missing full verification")

    def check_file(self, path):
        rel = path.relative_to(self.path).as_posix()
        require(not path.is_symlink() and path.is_file() and self.inventory.get(rel) == {"path": rel, **rules.file_id(path)},
                self.id + "/" + rel + " differs from its sealed manifest")

    def check_directory(self, directory):
        for f in directory.rglob("*"):
            if f.is_file():
                self.check_file(f)

    def read(self, name):
        p = self.path / name
        self.check_file(p)
        return load(p)


def fixtures(case, r, folder):
    if case == "PLAT-P1-SCOPE":
        ids = [f["id"] for f in r["fixtures"]]
        require(r["status"] == "passed" and len(set(ids)) == r["executed"] == 18, "Scope fixture coverage")
        return {"scope_fixtures": ids}
    if case == "PLAT-P1-HOOK-REVIEW":
        require(r["hooks"] == 9 and len(r["receipts"]) == 4 and sha(folder / "hook-manifest.json") == r["hook_manifest_sha256"],
                "Dispatch hook manifest")
        return {"hooks": r["hooks"], "ptx_units": list(r["receipts"]), "hook_manifest_sha256": r["hook_manifest_sha256"]}
    if case == "PLAT-P1-ADMISSION":
        selected, outside = r["selected"], r["unselected"]
        require(selected["error_code"] == "UNKNOWN_SELECTED_DISPATCH" and selected["refused_subdispatch_launches"] == "0"
                and outside["subdispatch_launches"] == "1" and not outside["expanded_selected_scope"], "Admission contrast")
        return {"selected_launches": 0, "unselected_launches": 1, "error_code": selected["error_code"]}
    if case in ("PLAT-P2-CLOCK", "PLAT-P2-PTX-CLOCK"):
        prefix = "C" if case == "PLAT-P2-CLOCK" else "PTC"
        a, b, rejected = r[prefix + "02"], r[prefix + "03"], r[prefix + "04"]
        require(r["status"] == "passed" and a["elapsed_ps"] == b["elapsed_ps"] and a["pending"] == b["pending"] == "0"
                and all(item["error_code"] and int(item["exit_code"]) != 0 for item in rejected.values()), "Clock pair or rejection codes")
        return {"paired_elapsed_ps": int(a["elapsed_ps"]), "negative_codes": {k: v["error_code"] for k, v in rejected.items()}}
    if case == "PLAT-P2-COLLECTOR":
        require(r["status"] == "passed" and int(r["cpu_union_ps"]) == 25000 and int(r["known_union_ps"]) > 0
                and int(r["empty_records"]) == int(r["dropped"]) == 0 and not r["warmup_collector_enabled"], "CUPTI fixture")
        return {k: r[k] for k in ("cpu_union_ps", "known_union_ps", "empty_records", "dropped", "cupti_sha256", "negative_cases")}
    if case == "PLAT-P2-PTX-PROFILE":
        path = folder / "native/compute-profile.json"
        table = rules.calibrated(path)
        plan = load(folder / "ready/plan.json")
        require(sha(path) == plan["table_sha256"] and table["identity_sha256"] == plan["compatibility"] == r["profile"]["compatibility"]
                and r["base"]["semantic_sha256"] == r["hold"]["semantic_sha256"] and r["base"]["target"] == r["hold"]["target"]
                and len(r["faults"]) == 4 and r["profile"]["formal_windows"] == "576", "Short native table, hold or fault evidence")
        return {"table_sha256": sha(path), "identity_sha256": table["identity_sha256"], "tf32": table["identity"]["tf32"],
                "tiles": len(table["rows"]), "formal_windows": r["profile"]["formal_windows"], "source_loads": r["base"]["actual_source_loads"],
                "faults": list(r["faults"])}
    if case == "PLAT-P3-ABI":
        require(r["status"] == "passed" and int(r["size"]) == 80 and len(r["negatives"]) == 2
                and all(r["products"].values()), "ABI layout or negative evidence")
        return {k: r[k] for k in ("size", "offsets", "buffer_too_small", "negatives", "products")}
    if case == "PLAT-P3-EVIDENCE":
        require(r["status"] == "passed" and all(v["positive"]["replay_complete"] and v["negatives"] for v in r["suites"].values()),
                "Replay suite evidence")
        return {"negative_cases": {k: list(v["negatives"]) for k, v in r["suites"].items()}}
    raise ValueError("No offline rule for " + case)


def prior_links(run, rec, required, stage):
    pool = {k: v["dependency_fingerprint"] for k, v in stage.items() if v["verdict"] == "passed"}
    options = {"PLAT-P0-BASELINE": "receipt.json", "PLAT-P0-ENV": "receipt.json",
               "PLAT-P1-HOOK-REVIEW": "hook-review/hook-manifest.json", "PLAT-P1-ADMISSION": "marker-in.stdout"}
    links = {}
    for name in required:
        value = rec["dependencies"][name]
        rel = "data/prerequisites/" + options.get(name, "")
        if value == run.inventory.get(rel, {}).get("sha256") and value:
            links[name] = {"path": rel, "sha256": value}
        else:
            require(value and value == pool.get(name), "Unresolved prior receipt " + name)
            links[name] = {"case_id": name, "original_dependency_fingerprint": value}
    return links


def between_settings(folder):
    diff = {}
    for name in rules.MODEL_FILES:
        a, b = [(folder / leg / name).read_bytes() for leg in ("tf32-unset", "tf32-zero")]
        require(len(a) == len(b), "Delivered witness sizes differ: " + name)
        delta = {"bytes":len(a), "changed_bytes":sum(x != y for x, y in zip(a,b)),
                 "first_changed_byte":next((i for i,(x,y) in enumerate(zip(a,b)) if x != y), None)}
        if name.endswith(".f32"):
            u,v = [[x for x, in struct.iter_unpack("<f", raw)] for raw in (a,b)]
            delta.update(elements=len(u), changed_elements=sum(x != y for x,y in zip(u,v)),
                         max_abs=max(abs(x-y) for x,y in zip(u,v)), unset_argmax=max(range(len(u)), key=u.__getitem__),
                         zero_argmax=max(range(len(v)), key=v.__getitem__))
        diff[name] = delta
    return diff


def reassess_p0(data, integrity, source):
    name = "p0-sm89-002"
    result = {"run_id": name, "case_id": "PLAT-P0-IDENTITY"}
    try:
        run = Run(name, data, integrity)
        case = "data/PLAT-P0-IDENTITY"
        folder = run.path / case
        run.check_directory(folder)
        rec = run.read(case + "/receipt.json")
        stage = run.read("data/stage-receipt.json")
        require(rec == next((c for c in stage["cases"] if c["case_id"] == result["case_id"]), None)
                and run.inventory["data/stage-receipt.json"]["sha256"] == source["stage_receipt_sha256"]
                and stage["run_id"] == name and stage["candidate_commit"] == rec["candidate_commit"] == run.record["code_commit"],
                "Historical P0 identity")
        comparison = rules.compare_p0(folder, rec, name)
        require(comparison["comparison"] != "INCONCLUSIVE", comparison.get("reason", "Incomplete comparison"))
        delta = between_settings(folder)
        require(delta == source["between_settings"], "Published P0 difference disagrees with sealed output")
        legs = comparison["legs"]
        result.update(comparison, stage_receipt_sha256=source["stage_receipt_sha256"], between_settings=delta,
                      case_receipt_sha256=sha(folder / "receipt.json"), original_catalog_sha256=stage["catalog_sha256"],
                      dependency_fingerprint=rec["dependency_fingerprint"], report_commit=run.verification["report_commit"],
                      code_commit=run.record["code_commit"])
    except ERRORS as e:
        result.update(verdict="inconclusive", comparison="INCONCLUSIVE", full_witness_equality=None, reason=str(e))
        return result
    try:
        reverse = []
        for tag, setting in (("zero", "0"), ("unset", None)):
            repeated = Run("p0-repeat-" + tag + "-001", data, integrity)
            repeated.check_file(repeated.path / "stdout.log")
            repeated.check_directory(repeated.path / "data")
            observed = rules.p0_leg(repeated.path / "stdout.log", repeated.path / "data", setting)
            require(observed == legs["tf32-" + tag] and observed["tokens"] == source["samples"][tag]["tokens"]
                    and all(v == {k: source["samples"][tag]["files"][f][k] for k in ("bytes", "sha256")}
                            for f, v in observed["files"].items()), "Within-setting reverse repeat " + tag)
            reverse.append({"run_id": repeated.id, "started_utc": repeated.record["started_utc"],
                            "report_commit": repeated.verification["report_commit"], "code_commit": repeated.record["code_commit"]})
        require(rec["commands"][0]["argv"][-1].endswith("tf32-unset") and rec["commands"][1]["argv"][-1].endswith("tf32-zero")
                and run.record["started_utc"] < reverse[0]["started_utc"] < reverse[1]["started_utc"], "Execution order")
        result.update(reverse_order=reverse, within_setting_reproducibility="confirmed")
    except ERRORS as e:
        result.update(within_setting_reproducibility="inconclusive", repeat_reason=str(e))
    return result


def supporting_files(run, case, group, details):
    names = []
    if group == "live_model":
        names = ["native.stdout", "native-repeat.stdout", "controlled/result.json"]
        if "replayed_requests" in details:
            names.append("replay.stdout")
    elif group == "target_model":
        names = ["case.json", "native/audit.json", "native-repeat/audit.json", "ready/plan.json", "profile/compute-profile.json"]
        names += ["replay.stdout" if leg == "replay" else leg + "/result.json" for leg in details["target_ps"]]
    elif group in ("torch_linear", "torch_linear_b8", "torch_guard"):
        names = ["f1/metadata.json", "torch/result.json"]
        if group != "torch_guard":
            names += ["torch/plan.json", "torch/compute-profile.json", "torch/native-capture.json"]
    elif case == "PLAT-P2-PTX-PROFILE":
        names = ["native/compute-profile.json", "ready/plan.json", "base/result.json", "held/result.json"]
    elif case == "PLAT-P1-HOOK-REVIEW":
        names = ["hook-manifest.json"]
    return [run.inventory["data/" + case + "/" + n] for n in [*names, "receipt.json"]]


def rules_commit():
    files = ["tests/platform/acceptance_rules.py", "tests/platform/cases-v2-erratum-1.json", "tests/platform/inspect_p1.py",
             "scripts/verify-platform.ps1", "reproduction/reassess_linux_v2.py"]
    cmd = ["git", "-C", str(ROOT)]
    revision = subprocess.check_output([*cmd, "log", "-1", "--format=%H", "--", *files],text=True).strip()
    for name in files:
        obj = subprocess.run([*cmd, "show", revision + ":" + name], capture_output=True)
        if obj.returncode or obj.stdout != (ROOT / name).read_bytes():
            return None
    return revision


def p0_cases(data, integrity, matrix, comparison):
    rows = []
    for old in matrix["cases"]:
        if old["stage"] != "PLAT-P0":
            continue
        case = old["case"]
        rel = "data/" + case + "/receipt.json"
        row = {"case_id": case, "stage": old["stage"], "run_id": old["run_id"],
               "original_report_commit": old["report_commit"], "case_receipt": rel}
        try:
            run = Run(old["run_id"], data, integrity)
            stage = run.read("data/stage-receipt.json")
            rec = run.read(rel)
            require(rec == next((c for c in stage["cases"] if c["case_id"] == case), None)
                    and rec["verdict"] == old["verdict"] and rec["candidate_commit"] == run.record["code_commit"]
                    and run.verification["report_commit"] == old["report_commit"], "Historical case provenance")
            row.update(case_receipt_sha256=run.inventory[rel]["sha256"], original_dependency_fingerprint=rec["dependency_fingerprint"])
            if case == comparison["case_id"]:
                require(comparison["run_id"] == run.id, "TF32 comparison run identity")
                row.update(verdict=comparison["verdict"], comparison=comparison["comparison"])
                if comparison["verdict"] != "passed":
                    row["reason"] = comparison["reason"]
            else:
                row["verdict"] = rec["verdict"]
        except ERRORS as exc:
            row.update(verdict="inconclusive", reason=str(exc))
        rows.append(row)
    return rows


def evaluate(data):
    catalog = rules.catalog()
    cases = [c for c in catalog["cases"] if "linux-sm89" in c["endpoints"]]
    matrix = frozen(REPORTS + "linux-case-matrix.json")
    original = {c["case"]: c for c in matrix["cases"]}
    retained = frozen(REPORTS + "linux-retention-verification.json", RETENTION)
    integrity = {r["run_id"]: r for r in retained["runs"]}
    build = frozen(REPORTS + "linux-build-identities.json")
    catalog_sha = load(rules.RULES)["base_sha256"]
    p0 = reassess_p0(data, integrity, frozen(REPORTS + "linux-p0-comparison.json"))
    results, run_index = [], {}
    for run_name, stage_identity in build["verified_stage_receipts"].items():
        batch = [c for c in cases if original[c["id"]]["run_id"] == run_name]
        try:
            run = Run(run_name, data, integrity)
            stage = run.read("data/stage-receipt.json")
            require(stage["catalog_sha256"] == catalog_sha and stage["run_id"] == run_name and stage["endpoint"] == "linux-sm89"
                    and stage["candidate_commit"] == run.record["code_commit"] == build["matched_run_code_commits"][run_name]
                    and stage["experiment_id"] == EXP and run.inventory["data/stage-receipt.json"]["sha256"] == stage_identity["stage_receipt_sha256"],
                    "Historical stage association")
            raw_cases = {r["case_id"]: r for r in stage["cases"]}
            require(set(raw_cases) == {c["id"] for c in batch}, "Release case set")
            compact = REPORTS + run_name + ".cases.json"
            require(sha(ROOT / compact) == stage_identity["compact_report_sha256"], "Compact receipt identity")
            prereq_receipt = run.read("data/prerequisites/receipt.json")
            prereq = prereq_receipt["result"]
            command, = [c for c in prereq_receipt["commands"] if "dependencies" in c["argv"]]
            require(command["exit_code"] == 0 and command["stdout_sha256"] == run.inventory["data/prerequisites/prerequisites.stdout"]["sha256"],
                    "Original fixed-TF32 startup check")
            require(prereq["reference_decision"]["future_reference"]["NVIDIA_TF32_OVERRIDE"] == "0", "Execution baseline")
            run_index[run_name] = dict(stage_identity, execution_commit=run.record["code_commit"],
                original_catalog_sha256=catalog_sha, original_manifest_sha256=stage["manifest_sha256"],
                verification=run.verification, prerequisites_sha256=run.inventory["data/prerequisites/receipt.json"]["sha256"],
                stage_receipt="data/stage-receipt.json", compact_receipt=compact, original_run_report=REPORTS + run_name + ".json")
            failure = None
        except ERRORS as exc:
            failure = str(exc)
        for c in batch:
            name = c["id"]
            row = {"case_id": name, "stage": c["stage"], "run_id": run_name, "original_verdict": original[name]["verdict"],
                   "original_report_commit": original[name]["report_commit"], "case_receipt": "data/" + name + "/receipt.json"}
            try:
                require(failure is None, failure)
                directory = run.path / "data" / name
                run.check_directory(directory)
                receipt = run.read(row["case_receipt"])
                require(receipt == raw_cases[name] and receipt["state"] == "executed" and receipt["verdict"] == "passed"
                        and receipt["candidate_commit"] == original[name]["candidate_commit"] == run.record["code_commit"]
                        and receipt["endpoint"] == stage["endpoint"] and receipt["experiment_id"] == EXP
                        and row["original_report_commit"] == run.verification["report_commit"], "Case receipt association")
                row.update(original_dependency_fingerprint=receipt["dependency_fingerprint"], case_receipt_sha256=sha(directory / "receipt.json"))
                row["applicable_prior_evidence"] = prior_links(run, receipt, c["requires"]["prior_case_refs"], raw_cases)
                group = c["requires"].get("acceptance_group")
                row["required_evidence"] = c["requires"].get("case_evidence", ["original_case_checks"])
                details = rules.case_evidence(directory, receipt, group) if group else fixtures(name, receipt["result"], directory)
                if "outputs" in details:
                    prior = build["full_witness_byte_comparisons"][name]
                    observed = details["outputs"]
                    require(prior["run"] == run_name and prior["data"] == observed["files"] and prior["reference"] == observed["reference"]
                            and set(prior["compared_variants"]) == set(observed["variants"][1:]), "Historical full-output evidence")
                if group in ("live_model", "target_model"):
                    require(details["model_sha256"] == prereq["environment"]["models"][c["model"]]["actual_sha256"]
                            and details["native_cuda_sha256"] == build["compute_pair"]["native_cuda_sha256"]
                            and details["controlled_cuda_sha256"] == build["compute_pair"]["gated_cuda_sha256"], "Loaded module pair or model identity")
                if group in ("torch_linear", "torch_linear_b8", "torch_guard"):
                    require(details["environment_sha256"] == build["pytorch"]["wheel_manifest_sha256"]
                            and details["weight_sha256"] == build["pytorch"]["weight_sha256"], "Framework build or weight identity")
                row.update(verdict="passed", evidence=details, supporting_files=supporting_files(run, name, group, details))
            except rules.NumericalMismatch as exc:
                row.update(verdict="failed", reason=str(exc))
            except ERRORS as exc:
                row.update(verdict="inconclusive", reason=str(exc))
            results.append(row)
    require({r["case_id"] for r in results} == {c["id"] for c in cases if c["stage"] != "PLAT-P0"}, "Offline coverage")
    capability_counts = dict(Counter(r["verdict"] for r in results))
    current = p0_cases(data, integrity, matrix, p0) + results
    require(Counter(r["case_id"] for r in current) == Counter(c["id"] for c in cases), "Current Linux case coverage")
    return {"schema":"gpu_ra.linux_acceptance_reassessment.v2", "experiment_id":EXP, "endpoint":"linux-sm89",
            "acceptance_revision":catalog["acceptance_revision"], "rules_sha256":sha(rules.RULES),
            "rule_implementation_sha256":sha(Path(rules.__file__)), "reassessment_implementation_sha256":sha(Path(__file__)),
            "execution_delivery_commit":RELEASE, "scientific_source_commit":build["scientific_source_commit"],
            "original_catalog_sha256":catalog_sha, "acceptance_rules_commit":rules_commit(), "retention_report_commit":RETENTION,
            "sealed_run_root":retained["run_root"], "new_gpu_runs":0,
            "source_case_matrix":REPORTS + "linux-case-matrix.json", "baseline":"NVIDIA_TF32_OVERRIDE=0", "p0_comparison":p0,
            "runs":run_index, "cases":current, "counts":dict(Counter(r["verdict"] for r in current)),
            "p1_p4_capability_counts":capability_counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = evaluate(args.runs.resolve())
    if args.output:
        require(report["acceptance_rules_commit"], "Commit the acceptance revision before publishing an offline report")
        args.output.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
    p0 = report["p0_comparison"]
    print(p0["case_id"], p0["verdict"], p0["comparison"])
    print("Linux", report["counts"], "P1-P4", report["p1_p4_capability_counts"])
    for row in report["cases"]:
        if row["verdict"] != "passed":
            print(row["case_id"], row["reason"])
    return int(any(r["verdict"] != "passed" for r in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
