"""Resolve V2 erratum 1 and check existing case materials without launching an experiment."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RULES = HERE / "cases-v2-erratum-1.json"
MODEL_FILES = ("logits-0.f32", "logits-1.f32", "kv.bin")
TORCH_FILES = ("output-1.f16", "output-2.f16")


class NumericalMismatch(ValueError):
    """Complete, matched-configuration outputs disagree."""


def load(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def catalog():
    rules = load(RULES)
    base = HERE / rules["base_catalog"]
    require(sha(base) == rules["base_sha256"], "Original catalog identity")
    doc = load(base)
    groups = {}
    for kind, group in rules["replacement_groups"].items():
        for name in group["cases"]:
            require(name not in groups, "Duplicate replacement " + name)
            groups[name] = kind
    p0 = rules["p0"]["case_id"]
    direct = {c["id"] for c in doc["cases"] if p0 in c["requires"].get("prior_case_refs", [])}
    require(direct == set(groups), "Incomplete mapping of original direct dependencies")
    for c in doc["cases"]:
        if c["id"] == p0:
            checks = c["expected"]["checks"]
            index, = [i for i, check in enumerate(checks) if check["id"] == rules["p0"]["observed_check"]]
            checks[index] = rules["p0"]["required_check"]
            c["observations"] = {"full_witness_equality": "boolean for valid comparisons, otherwise null",
                                 "comparison": rules["p0"]["outcomes"]}
            c["on_numerical_difference"] = rules["p0"]["outcomes"]["DIFFERENT"]
        if c["id"] in direct:
            group = groups[c["id"]]
            c["requires"]["prior_case_refs"].remove(p0)
            c["requires"]["acceptance_group"] = group
            c["requires"]["case_evidence"] = rules["replacement_groups"][group]["evidence"]
    doc["acceptance_revision"] = rules["revision"]
    return doc


def file_id(path):
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def witness(folder, names):
    return {n: file_id(folder / n) for n in names}


def compare_outputs(folder, names, variants):
    first, *others = variants
    ref = witness(folder / first, names)
    require(all(v["bytes"] > 0 for v in ref.values()), "Empty native output")
    for variant in others:
        if witness(folder / variant, names) != ref:
            raise NumericalMismatch("Same-configuration output mismatch in " + variant)
    return {"reference": first, "variants": list(variants), "files": ref}


def p0_leg(stdout, folder, expected_tf):
    data = load(stdout)
    e = data["effective"]
    require(data["status"] == "passed" and data["drained"] and e["reference"] is True
            and e["profile"] == "p0_ptx_numeric_reference_v1" and e["eventlab_enabled"] is False
            and e["tf32_before_cuda"] == expected_tf and e["cublas_compute_type"] == "f32", "Effective P0 configuration")
    prompt, tokens = data["prompt_tokens"], data["tokens"]
    require(prompt and len(tokens) == e["max_new_tokens"] == 2
            and [p["input_count"] for p in data["epochs"]] == [len(prompt), 1]
            and all(p["requests"] == 0 for p in data["epochs"]), "Incomplete two-step workload")
    ids = witness(folder, MODEL_FILES)
    for name, token in zip(MODEL_FILES[:2], tokens):
        values = array.array("f")
        values.frombytes((folder / name).read_bytes())
        if sys.byteorder == "big":
            values.byteswap()
        require(len(values) == 151936 and all(map(math.isfinite, values))
                and max(range(len(values)), key=values.__getitem__) == token, "Incomplete or invalid " + name)
    require(ids["kv.bin"]["bytes"] > 0, "Empty serialized KV")
    for field in ("gpu_ra_sha256", "llama_sha256", "ggml_cuda_sha256", "model_sha256", "prompt_sha256"):
        require(len(e[field]) == 64, "Incomplete P0 identity: " + field)
    return {"common_execution": {k: v for k, v in e.items() if k != "tf32_before_cuda"},
            "prompt_tokens": prompt, "tokens": tokens, "effective_before_cuda": expected_tf, "files": ids}


def compare_p0(folder, receipt, run_id):
    try:
        require(bool(run_id) and receipt["case_id"] == "PLAT-P0-IDENTITY", "P0 run association")
        legs, argv = {}, []
        for tag, expected in (("tf32-unset", None), ("tf32-zero", "0")):
            log = folder / (tag + ".stdout")
            command, = [c for c in receipt["commands"] if len(c["argv"]) >= 2 and c["argv"][-2] == "--verify-dir"
                        and Path(c["argv"][-1]).parts[-4:] == (run_id, "data", folder.name, tag)]
            require(command["exit_code"] == 0 and command["stdout_sha256"] == sha(log), "Unlinked execution " + tag)
            argv.append(command["argv"][:-1])
            legs[tag] = p0_leg(log, folder / tag, expected)
        a, b = legs.values()
        require(argv[0] == argv[1] and a["common_execution"] == b["common_execution"]
                and a["prompt_tokens"] == b["prompt_tokens"] and a["tokens"][0] == b["tokens"][0],
                "Different binary, input or decode workload")
        equal = a["files"] == b["files"]
        return {"verdict": "passed", "comparison": "IDENTICAL" if equal else "DIFFERENT", "full_witness_equality": equal,
                "run_id": run_id, "legs": legs}
    except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
        return {"verdict": "inconclusive", "comparison": "INCONCLUSIVE", "full_witness_equality": None, "run_id": run_id, "reason": str(exc)}


def calibrated(path):
    t = load(path)
    require(t["compatibility_result"] == "matched_native_identity" and str(t["identity"]["tf32"]) == "0"
            and t["identity"]["segmentation"] and t["identity"]["collector_sha256"] and t["identity"]["cupti_sha256"]
            and t["warmup"]["collector_enabled"] is False and len(t["samples"]) == 3
            and all(s["collector_enabled"] is True for s in t["samples"]) and t["rows"], "Native cost capture identity")
    return t


def model_live(folder, result):
    outputs = compare_outputs(folder, MODEL_FILES, ("native", "native-repeat", "controlled"))
    logs = [load(folder / name) for name in ("native.stdout", "native-repeat.stdout", "controlled/result.json")]
    base = logs[0]
    keys = ("model_sha256", "prompt_sha256", "profile", "device", "tf32_before_cuda", "max_new_tokens", "kv")
    for item in logs:
        require(item["effective"]["tf32_before_cuda"] == "0" and item["tokens"] == base["tokens"]
                and item["prompt_tokens"] == base["prompt_tokens"] and item["drained"]
                and all(item["effective"][k] == base["effective"][k] for k in keys), "Native/controlled execution identity")
    require(base["effective"]["model_sha256"] == result["inventory"]["model_sha256"]
            and list(map(int, result["page_counts"])) == [int(e["requests"]) for e in logs[-1]["epochs"]]
            and all(int(n) > 0 for n in result["page_counts"]), "Inventory or completed page counts")
    out = {"outputs": outputs, "model_sha256": base["effective"]["model_sha256"], "profile": base["effective"]["profile"],
           "tf32": "0", "native_cuda_sha256": base["effective"]["ggml_cuda_sha256"],
           "controlled_cuda_sha256": logs[-1]["effective"]["ggml_cuda_sha256"], "pages": result["page_counts"]}
    if folder.name == "PLAT-P3-PTX-RECORD":
        replay = result["replay"]
        require(replay["replay_complete"] and replay["drained"] and int(replay["requests"]) == sum(map(int, out["pages"])),
                "Live replay requests or drain")
        out["replayed_requests"] = replay["requests"]
    return out


def model_target(folder, result):
    plan = load(folder / "ready/plan.json")
    case = load(folder / "case.json")
    a_path = folder / "native/audit.json"
    a = load(a_path)
    path = folder / "profile/compute-profile.json"
    t = calibrated(path)
    i = t["identity"]
    digest = sha(path)
    require(plan["case"] == case and case["id"] == folder.name
            and case["model"]["sha256"] == a["data_identity"]["model_sha256"]
            and case["execution_profile"] == a["data_identity"]["execution_profile"]
            and sha(a_path) == plan["audit_sha256"] == sha(folder / "native-repeat/audit.json")
            and plan["identity"] == i and plan["compatibility_sha256"] == t["identity_sha256"] == result["plan"]["compatibility"]
            and digest == plan["table_sha256"] == result["calibration"]["table_sha256"]
            and plan["status"] == "READY" and all(i[k] == v for k, v in a["module_pair"].items())
            and i["input_schedule"] == a["input_schedule"] and i["native_dispatch_signatures"] == a["dispatch_signatures"]
            and a["witness"] == plan["numerical_reference"], "Native audit, workload, frozen table or READY plan identity")
    variants = result["variants"]
    stage = folder.name.split("-")[1]
    required_variants = {"P2": {"base", "held"}, "P3": {"base", "recorded", "replay"}, "P4": {"base"}}
    require(set(variants) == required_variants[stage], "Missing case-specific execution variant")
    base = variants["base"]["execution"]
    times = {}
    for name, variant in variants.items():
        if name == "replay":
            require(variant["status"] == "passed" and variant["target_valid"] and variant["replay_complete"]
                    and variant["hashes"] == base["hashes"], "Replay semantic identity")
            times[name] = int(variant["target_gpu_media_time_ps"])
            continue
        physical = load(folder / name / "result.json")
        e = physical["execution"]
        clock = e.get("target", e)
        # Original stdout omits these two per-event arrays; result.json preserves them.
        summary = variant["execution"]
        require(physical.keys() == variant.keys() and all(physical[k] == v for k, v in variant.items() if k != "execution")
                and e.keys() - summary.keys() <= {"budget_prefix", "consumers"} and all(e[k] == v for k, v in summary.items())
                and physical["table_sha256"] == digest and physical["witness"] == a["witness"]
                and physical["target_valid"] and physical["scope_status"] == "COMPLETE_FOR_EXECUTED_SCOPE"
                and physical["required_exercised"] == "ALL_REQUIRED" and int(physical["profile_cursor"]) == len(t["rows"])
                and clock["pending"] == "0" and int(clock["elapsed_ps"]) == int(clock["compute_ps"]) + int(clock["exposed_media_wait_ps"])
                and e["semantic_sha256"] == base["semantic_sha256"], "Target execution or clock " + name)
        times[name] = int(clock["elapsed_ps"])
        if name == "held":
            require(len(e["holds"]) == int(clock["parent_reads_completed"])
                    and all(int(h["observed_ns"]) >= 20000000 for h in e["holds"]), "Delayed READY evidence")
    require(len(set(times.values())) == 1, "Different target times for same frozen table")
    outputs = compare_outputs(folder, MODEL_FILES, ["native", "native-repeat", "profile", *[n for n in variants if n != "replay"]])
    require([outputs["files"][f]["sha256"] for f in MODEL_FILES[:2]] == a["witness"]["logits_sha256"]
            and outputs["files"]["kv.bin"]["sha256"] == a["witness"]["kv_sha256"], "Plan/full output identity")
    return {"outputs": outputs, "model_sha256": case["model"]["sha256"], "execution_profile": case["execution_profile"],
            "tf32": i["tf32"], "native_cuda_sha256": i["native_cuda_sha256"], "controlled_cuda_sha256": i["gated_cuda_sha256"],
            "table": {"path": "profile/compute-profile.json", "sha256": digest, "identity_sha256": t["identity_sha256"],
                      "segmentation": i["segmentation"], "rows": len(t["rows"]), "samples": len(t["samples"]),
                      "collector_sha256": i["collector_sha256"]}, "target_ps": times}


def torch_case(folder, result, group):
    work = folder / "torch"
    sample = load(work / "result.json")
    require(sample == result["torch"] and sample["status"] == "passed", "Framework receipt association")
    w = result["weight"]
    require(load(folder / "f1/metadata.json") == w and sha(folder / "f1/weight.f16") == w["sha256"], "Framework weight identity")
    info = {"weight_sha256": w["sha256"], "environment_sha256": result["environment_sha256"]}
    if group == "torch_guard":
        negatives = sample["negatives"]
        require(set(negatives) == {"direct_linear_without_ticket", "alias_view_without_ticket"}
                and all(n["error_code"] == "MISSING_REGION_TICKET" and n["unauthorized_read_native_forwards"] == "0"
                        for n in negatives.values()) and sample["weight_sha256"] == w["sha256"], "Unauthorized read forwarding")
        info["refused"] = list(negatives)
        return info
    path = work / "compute-profile.json"
    t = calibrated(path)
    plan, i, digest = load(work / "plan.json"), t["identity"], sha(path)
    require(sample["identity"] == plan["compute_identity"] == i and sample["table_sha256"] == digest == plan["profile_sha256"]
            and i["weight_sha256"] == w["sha256"] and i["shape"] == w["torch_weight_shape"]
            and i["batch"] == folder.name.rsplit("B", 1)[1] and i["wheel_manifest_sha256"] == result["environment_sha256"]
            and t["rows_sha256"] == plan["rows_sha256"], "PyTorch batch, shape, environment or cost identity")
    two_epochs = i["batch"] == "1"
    require(int(i["epochs"]) == int(plan["epochs"]) == (2 if two_epochs else 1), "Framework epoch count")
    names = TORCH_FILES[:int(i["epochs"])]
    legs = ["base", "held", "held-record"] if two_epochs else ["base"]
    outputs = compare_outputs(work, names, ["native-warmup", "native-repeat", "native-0", "native-1", "native-2", *legs])
    require([outputs["files"][f]["sha256"] for f in names] == sample["reference"], "Torch native reference")
    variants = sample["variants"]
    times = {n: int(v["target_gpu_media_time_ps"]) for n, v in variants.items()}
    require(set(times) == (set(legs) | ({"replay"} if two_epochs else set())) and len(set(times.values())) == 1
            and (not two_epochs or variants["replay"]["replay_complete"]) and all(v["hashes"] == variants["base"]["hashes"] for v in variants.values())
            and all(int(variants[n]["parent_reads_completed"]) == int(i["epochs"]) and int(variants[n]["pending"]) == 0
                    and times[n] == int(variants[n]["compute_ps"]) + int(variants[n]["exposed_media_wait_ps"]) for n in legs),
            "Framework hold/replay clock or semantic identity")
    info.update(outputs=outputs, tf32=i["tf32"], shape=i["shape"], batch=i["batch"], target_ps=times,
                table={"path": "torch/compute-profile.json", "sha256": digest, "identity_sha256": t["identity_sha256"],
                       "segmentation": i["segmentation"], "samples": len(t["samples"]), "collector_sha256": i["collector_sha256"]})
    return info


def case_evidence(folder, receipt, group):
    require(receipt["case_id"] == folder.name, "Case/receipt association")
    if group == "live_model":
        return model_live(folder, receipt["result"])
    if group == "target_model":
        return model_target(folder, receipt["result"])
    require(group in {"torch_linear", "torch_linear_b8", "torch_guard"}, "Unknown acceptance group")
    return torch_case(folder, receipt["result"], group)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("catalog", "p0", "case"))
    p.add_argument("--folder", type=Path)
    p.add_argument("--run-id")
    args = p.parse_args()
    if args.operation == "catalog":
        result = catalog()
    else:
        folder = args.folder.resolve()
        rec = load(folder / "receipt.json")
        if args.operation == "p0":
            result = compare_p0(folder, rec, args.run_id)
        else:
            case, = [c for c in catalog()["cases"] if c["id"] == folder.name]
            try:
                result = {"status": "passed", "evidence": case_evidence(folder, rec, case["requires"]["acceptance_group"])}
            except NumericalMismatch as exc:
                result = {"status": "failed", "reason": str(exc)}
            except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
                result = {"status": "inconclusive", "reason": str(exc)}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
