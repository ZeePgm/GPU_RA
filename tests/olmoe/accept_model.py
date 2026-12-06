"""Recompute the full-request arithmetic, routing, activity and clock checks from sealed-run inputs."""
import argparse
import filecmp
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/vllm"), str(ROOT / "ptx")]
from acceptance import activity_check, clock_events, module_proof
from olmoe_w2 import rewrite
from src.adapters.olmoe.range import CAP, ROOT_KEY, selected_expert
from src.adapters.vllm.common import PROMPT, canonical, paired_witness, product, read, sha, write


def array(req, row):
    dtype = np.dtype(row["dtype"].removeprefix("torch."))
    return np.fromfile(req / row["file"], dtype=dtype).reshape(tuple(map(int, row["shape"])))


def routes(req, phase, expert):
    ids = array(req, phase["tensors"]["routes"])
    coeff = array(req, phase["tensors"]["coefficients"])
    assert ids.shape == coeff.shape == (len(phase["inputs"]), 8)
    assert coeff.dtype == np.float32 and np.all(np.isfinite(coeff))
    assert np.all((ids >= 0) & (ids < 64)) and all(len(set(row)) == 8 for row in ids)
    slots = np.flatnonzero(ids.ravel() == expert).tolist()
    assert slots == phase["q"]
    return slots


def matched(reference, candidate):
    base = paired_witness(reference)["phases"]
    other = paired_witness(candidate)["phases"]
    assert len(base) == len(other) == 2
    for i, (a, b) in enumerate(zip(base, other)):
        assert a["inputs"] == b["inputs"] == (PROMPT if i == 0 else [base[0]["sample"]])
        assert a["sample"] == b["sample"]
        assert set(a["tensors"]) == set(b["tensors"]) == {"selected", "moe_sum", "selected_inputs", "routes", "coefficients", "logits", "kv"}
        assert list(map(int, a["tensors"]["logits"]["shape"])) == [1, 50304]
        assert list(map(int, a["tensors"]["kv"]["shape"])) == [16, 2, 32 + i, 16, 128]
        for k, item in a["tensors"].items():
            observed = b["tensors"][k]
            assert (item["dtype"], item["shape"], item["bytes"]) == (observed["dtype"], observed["shape"], observed["bytes"])
            assert filecmp.cmp(reference / item["file"], candidate / observed["file"], shallow=False), (candidate, i, k)
    return [p["sample"] for p in other]


def stock_relation(stock, native):
    comparison = []
    for a, b in zip(paired_witness(stock)["phases"], paired_witness(native)["phases"]):
        tensors = {}
        for name in ("selected", "moe_sum", "routes", "coefficients", "logits", "kv"):
            x, y = array(stock, a["tensors"][name]), array(native, b["tensors"][name])
            equal = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
            detail = {"bitwise_equal":equal, "stock":a["tensors"][name]["sha256"], "native":b["tensors"][name]["sha256"]}
            if x.shape == y.shape:
                delta = np.abs(x.astype(np.float64) - y.astype(np.float64))
                assert np.all(np.isfinite(delta))
                detail.update(differing_elements=int(np.count_nonzero(delta)), max_absolute=float(delta.max(initial=0)))
            tensors[name] = detail
        comparison.append({"epoch":a["epoch"], "same_inputs":a["inputs"] == b["inputs"],
                           "stock_token":a["sample"], "native_token":b["sample"], "tensors":tensors})
    return comparison


def evaluate(args):
    roles = read(args.run_map)
    paths = {k:args.runs / run / "data" for k, run in roles.items()}
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    def get(k, name):return read(paths[k] / name)
    cases = get("stock", "resolved-case.json")
    env = get("env", "environment-lock.json")
    plan, profile = get("ready", "plan.json"), get("calibration", "profile.json")
    native = paths["native"] / "request-0"
    stock = paths["stock"] / "request-0"
    stages = paired_witness(native)["phases"]
    original = paired_witness(stock)["phases"]
    expert = int(cases["selection"]["expert_id"])
    histogram = np.bincount(array(stock,original[0]["tensors"]["routes"]).ravel(), minlength=64)
    assert expert == selected_expert(array(stock, original[0]["tensors"]["routes"]))
    assert [len(p["inputs"]) for p in original] == [32, 1] and original[1]["inputs"] == [original[0]["sample"]]
    for p in original:routes(stock, p, expert)
    q = [routes(native, p, expert) for p in stages]
    assert len(q[0]) > 0 and len(q[1]) <= 1 and [list(map(int,p["q"])) for p in plan["tile_plan"]] == q
    n = sum(map(len,q)) * 256
    active = sum(bool(z) for z in q)
    cold = 4 * active
    assert plan["budget"] == dict(tiles=str(n), loads=str(32*n), cold=str(cold), active_epochs=str(active),
                                  reuse=str(n-cold), windows="10", events=str(6*n+4*cold+2*active+16))
    for i, phase in enumerate(plan["tile_plan"],1):
        ids = [f"{i}/{expert}/{slot//8}/{slot%8}/{row}/{chunk}" for slot in q[i-1] for row in range(8) for chunk in range(32)]
        assert [tile["id"] for tile in phase["tiles"]] == ids
    binding = get("native", "subrange.json")["binding"]
    sub = binding["range"]
    assert sub["root_key"] == ROOT_KEY and int(sub["root_valid_bytes"]) == 268435456
    assert binding["storage"] == canonical(sub) and int(binding["valid"]) == int(sub["range_bytes"]) == 16384
    assert int(binding["base"])-int(binding["root_base"]) == int(binding["logical"]) == int(sub["root_byte_offset"]) == expert*4194304
    assert int(binding["logical"]) % 4096 == 0 and sub["generation"] == binding["generation"]
    assert sha(paths["native"] / "selected-weight.f16") == sub["content_sha256"]
    assert get("native","inventory.json")["aliases"] == [ROOT_KEY]
    assert plan["status"] == "READY" and product(paths["proof"]/"native-exclusion-proof.json") == plan["exclusion_proof"]
    assert sha(paths["calibration"]/"profile.json") == plan["profile_sha256"] and plan["identity"] == profile["identity"]
    assert plan["identity"]["env"] == sha(paths["env"]/"environment-lock.json")
    assert plan["identity"]["checkpoint"] == env["checkpoint_identity"]
    samples = profile["samples"]
    rows = profile["rows"]
    assert len(samples) == 3 and not profile["warmup"]["collector_enabled"] and all(s["collector_enabled"] for s in samples)
    assert [r["boundary"] for r in rows] == plan["boundaries"] and len(rows) == n+10
    assert all(int(r["duration_ps"]) == statistics.median([int(s["rows"][i]["duration_ps"]) for s in samples]) for i,r in enumerate(rows))
    act = activity_check(get("calibration","worker-1.json")["device"], samples[0]["rows"], CAP,"olmoe_w2_f16",n)
    proofs = module_proof(env["pair"], rewrite)
    for k, variant in (("native","native"),("base","ptx"),("hold","ptx")):
        loaded = get(k,"worker-0.json")["device"]["module"]
        assert loaded["sha256"] == proofs[variant]["module"] and loaded["binary_sm"] == "89" and int(loaded["function"])
    paired = {k:matched(native,paths[k]/"request-0") for k in ("native","base","hold")}
    for i in range(4):
        paired["calibration-"+str(i)] = matched(native,paths["calibration"]/f"request-{i}")
    assert all(t == paired["native"] for t in paired.values())
    for p in stages:
        assert not p["q"] or (p["selected_math"]["elements"] == len(p["q"])*8 and p["selected_math"]["max_error_over_bound"] <= 1)
        assert p["merge_math"]["elements"] == len(p["inputs"])*2048 and p["merge_math"]["max_error_over_bound"] <= 1
    write(dest/"stock-relation.json",stock_relation(stock,native))
    totals = {}
    for k in ("base","hold"):
        worker = get(k,"worker-0.json")
        assert worker["identity"] == plan["identity"]
        dev = worker["device"]; execution = dev["execution"]; target = execution["target"]
        assert int(execution["tiles"]) == int(execution["events_complete"]) == n and int(execution["actual_source_loads"]) == 32*n
        assert int(target["parent_reads_completed"]) == cold and int(target["ready_reuses"]) == n-cold
        assert int(execution["initialization_writes"]) == 4 and target["pending"] == "0"
        budget=get(k,"request-0/initialization-budget.json")
        assert [budget[x] for x in ("valid_pages","reservation_pages","initialization_write_parents","padding_pages")] == ["4","4","4","0"]
        assert get(k,"request-0/trace/header.json")["initialization_layout"] == "selected_pages_v1"
        assert int(execution["hashes"]["event_count"]) == int(plan["budget"]["events"])
        assert int(target["compute_ps"]) == sum(int(r["duration_ps"]) for r in rows)
        assert int(target["elapsed_ps"]) == int(target["compute_ps"])+int(target["exposed_media_wait_ps"])
        assert int(target["elapsed_ps"]) == int(target["end_ps"])-int(execution["origin_ps"])
        events = clock_events(paths[k]/"request-0/trace")
        assert len(events["cold"]) == cold and len(events["consumers"]) == active and events["tiles"] == n
        holds = execution["holds"]
        if k == "hold":
            assert [int(x["ticket"]) for x in holds] == events["cold"] and int(execution["event_not_ready"]) == cold
            assert all(x["event_not_ready"] and int(x["observed_ns"]) >= int(x["requested_ns"]) == 20000000 for x in holds)
        else:assert not holds
        times = []
        for p, slots in zip(dev["phases"], q):
            nt = len(slots)*256; r = 4 if slots else 0
            assert [int(p[x]) for x in ("tiles","source_loads","cold_parents","ready_reuses")] == [nt,nt*32,r,nt-r]
            costs = [row for row in rows if row["boundary"].startswith(p["epoch"]+"/")]
            tile_ps = sum(int(row["duration_ps"]) for row in costs if row["path"] == CAP)
            assert int(p["compute_ps"]) == sum(int(row["duration_ps"]) for row in costs)
            assert int(p["elapsed_ps"]) == int(p["compute_ps"])+int(p["exposed_media_wait_ps"])
            times.append(dict(p, selected_tile_compute_ps=tile_ps,selected_target_ps=tile_ps+int(p["exposed_media_wait_ps"])))
        totals[k] = {"target":target,"phases":times,"hashes":execution["hashes"],"wall":get(k,"engine-result.json")["request_wall_ns"],
                     "holds":holds,"peak_allocated":worker["peak_allocated"],"peak_reserved":worker["peak_reserved"]}
    assert totals["base"]["target"] == totals["hold"]["target"] and totals["base"]["hashes"] == totals["hold"]["hashes"]
    positive=get("replay","replay-check.json");negative=get("replay","olmoe-replay.json")
    assert positive["positive"]["base"] == positive["positive"]["hold"] and positive["positive"]["base"]["target"] == totals["base"]["target"]
    assert positive["negative"]["artifact"]["error_code"] == "TRACE_ARTIFACT_MISMATCH" and positive["negative"]["semantic"]["error_code"] == "MISSING_COMPLETION"
    assert negative["range_negative"]["error_code"] == "SUBRANGE_IDENTITY_MISMATCH" and "PROFILE" in negative["profile_negative"]
    receipt={"runs":roles,"expert":expert,"stock_prefill_histogram":histogram.tolist(),"slots":q,"budget":plan["budget"],
             "tokens":paired,"selected_range":sub,"profile":product(paths["calibration"]/"profile.json"),"activity":act,
             "modules":proofs,"formal":totals,"stock_relation":product(dest/"stock-relation.json")}
    write(dest/"model-acceptance.json",receipt)
    print(json.dumps({"status":"passed","tokens":paired["native"],"expert":expert,"tiles":n,"cold":cold,"target":totals["base"]["target"]}))


if __name__ == "__main__":
    if not __debug__:raise RuntimeError("Evidence checks require Python assertions")
    parser=argparse.ArgumentParser()
    for name in ("runs","run-map","output"):parser.add_argument("--"+name,type=Path,required=True)
    evaluate(parser.parse_args())
