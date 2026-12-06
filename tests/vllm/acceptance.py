"""Offline r1 acceptance. Read the execution receipts in place, including full tensor bytes."""
import argparse
import collections
import filecmp
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"ptx")]
from src.adapters.vllm.common import CAP, MODEL_SHA, PROMPT, REV, WEIGHT, canonical, paired_witness, read, sha, write
from vllm_embedding import rewrite_embedding

ANCHOR = "1893f524117f30946624160ddb691db5f0d6fe61"


def module_proof(pair, rewriter=rewrite_embedding):
    original = Path(pair["input_ptx"]["path"]).read_text()
    rewritten, site = rewriter(original)
    assert rewritten == Path(pair["rewritten_ptx"]["path"]).read_text() and site == pair["site"]
    proof = {}
    for name, member in pair["modules"].items():
        binary = Path(member["module"]["path"])
        assert sha(binary) == member["module"]["sha256"]
        raw = binary.read_bytes()
        if raw.startswith(b"MZ"):
            pe=struct.unpack_from("<I",raw,0x3c)[0]
            machine,count=struct.unpack_from("<HH",raw,pe+4)
            assert raw[pe:pe+4]==b"PE\0\0" and machine==0x8664
            assert struct.unpack_from("<H",raw,pe+24)[0]==0x20b and pair["architecture"]=="sm_120a"
            sections=pe+24+struct.unpack_from("<H",raw,pe+20)[0]
            section,=[sections+40*i for i in range(count) if raw[sections+40*i:sections+40*i+8]==b".nv_fatb"]
            length,offset=struct.unpack_from("<II",raw,section+16)
            image=Path(member["fatbin"]["path"]).read_bytes()
            size=int(member["fatbin"]["bytes"])
            digest=hashlib.sha256(image).hexdigest()
            assert len(image)==size>0 and digest==member["fatbin"]["sha256"] and offset+length<=len(raw)
            block=raw[offset:offset+length]
            assert block.count(image)==1 and raw.count(image)==1
            proof[name]=dict(module=sha(binary),fatbin=digest,bytes=size,pe_offset=offset+block.index(image))
            continue
        header = struct.unpack_from("<16sHHIQQQIHHHHHH", raw)
        def section(index):
            return struct.unpack_from("<IIQQQQIIQQ",raw,header[6]+header[11]*index)
        strings = section(header[13])
        names = raw[strings[4]:strings[4]+strings[5]]
        fat, = [s for s in map(section,range(header[12])) if names[s[0]:].split(b"\x00",1)[0]==b".nv_fatbin"]
        size = int(member["fatbin"]["bytes"])
        digest = member["fatbin"]["sha256"]
        offsets = [i for i in range(fat[4],fat[4]+fat[5]-size+1) if hashlib.sha256(raw[i:i+size]).hexdigest()==digest]
        assert len(offsets)==1
        proof[name] = dict(module=sha(binary), fatbin=digest, bytes=size, elf_offset=offsets[0])
    return proof


def clock_events(folder):
    footer = read(folder/"footer.json")
    tiles = collections.defaultdict(list)
    admissions = []
    for chunk in footer["chunks"]:
        f = folder/chunk["file"]
        assert sha(f)==chunk["sha256"]
        for line in f.read_bytes().splitlines():
            e=json.loads(line)
            if e["event"]=="CONSUMER_ADMITTED": admissions.append(e)
            if "tile_occurrence" in e: tiles[e["tile_occurrence"]].append(e)
    cold=[]
    sequence=["TILE_ARMED","TILE_LAUNCHED","PTX_PAGE_TRIGGERED","READ_SUBMITTED","READ_COMPLETED",
              "READY_PUBLISHED","READY_DEPENDENCY","TILE_GPU_COMPLETED","COMPUTE_CONSUMED","TILE_COMPLETED"]
    reuse=[s for s in sequence if s not in ("PTX_PAGE_TRIGGERED","READ_SUBMITTED","READ_COMPLETED","READY_PUBLISHED")]
    for ordinal,(occ,events) in enumerate(tiles.items(),1):
        names=[e["event"] for e in events]
        if "READ_SUBMITTED" in names:
            assert names==sequence and len({e["parent_id"] for e in events if "parent_id" in e})==1
            cold.append(ordinal)
        else: assert names==reuse
    return dict(tiles=len(tiles),cold=cold,consumers=[a["consumer_occurrence"] for a in admissions])


def witnesses(folder,reference):
    a=paired_witness(folder)["phases"]
    b=paired_witness(reference)["phases"]
    assert len(a)==len(b)==2
    for epoch,(x,y) in enumerate(zip(a,b),1):
        assert x["inputs"]==y["inputs"]==(PROMPT if epoch==1 else [a[0]["sample"]])
        assert x["sample"]==y["sample"] and x["computed_before"]==str(0 if epoch==1 else 32)
        assert set(x["tensors"])=={"embedding","logits","kv"}
        for key,shape in {"embedding":[32 if epoch==1 else 1,2048],"logits":[1,32000],"kv":[22,2,31+epoch,4,64]}.items():
            t=x["tensors"][key]
            assert list(map(int,t["shape"]))==shape and t["dtype"]=="torch.float16"
            assert filecmp.cmp(folder/t["file"],reference/y["tensors"][key]["file"],shallow=False)
    return [r["sample"] for r in a]


def activity_check(raw, sample, capability=CAP, kernel="vllm_embedding_f16_i64", expected_tiles=2112):
    groups=collections.defaultdict(list)
    for activity in raw["activities"]: groups[activity["boundary"]].append(activity)
    assert set(groups)=={r["boundary"] for r in sample if int(r["records"])}
    last_stop=0
    streams=set()
    tiles=0
    for row in sample:
        items=groups[row["boundary"]]
        assert len(items)==int(row["records"])
        if not items:
            assert int(row["duration_ps"])==0
            continue
        intervals=sorted((int(a["start_ns"]),int(a["end_ns"])) for a in items)
        assert intervals[0][0]>=last_stop
        end=0; union=0
        for start,stop in intervals:
            assert stop>=start
            union+=max(0,stop-max(end,start))
            end=max(end,stop)
        last_stop=end
        assert union*1000==int(row["duration_ps"])
        if row["path"]==capability:
            a,=items
            assert a["kind"]=="kernel" and a["kernel"]==kernel and a["block"]==[32,1,1] and a["grid"]==[1,1,1]
            streams.add((a["device"],a["context"],a["stream"]))
            tiles+=1
    assert tiles==expected_tiles and len(streams)==1
    return dict(tiles=tiles,activities=len(raw["activities"]),stream=list(streams)[0],windows=len(sample))


def evaluate(args):
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    roots={k:args.runs/(k+"-"+args.endpoint+"-"+args.suffix) for k in ("short","stock","native","plan","calibration","ready","base","hold")}
    roots.update(replay=args.runs/args.replay,legacy=args.runs/args.legacy)
    if args.run_map:
        named=read(args.run_map)
        assert set(named)==set(roots) and all(Path(v).name==v and v.startswith(k+"-"+args.endpoint+"-") for k,v in named.items())
        roots={k:args.runs/v for k,v in named.items()}
    paths={k:v/"data" for k,v in roots.items()}
    data=args.runs.parents[1]
    rows={}
    def check(key,condition,detail,refs):
        rows[key]={"status":"passed" if condition else "failed","evidence":refs,"observation":detail}
    def j(k,part): return read(paths[k]/part)
    def run(k):return read(roots[k]/"run.json")
    def git(*argv):return subprocess.check_output(["git","-C",ROOT,*argv],text=True).strip()
    env=read(os.environ["GPU_RA_VLLM_ENV"])
    lock=sha(os.environ["GPU_RA_VLLM_ENV"])
    work=read(args.workflow)
    routing=read(args.routing)
    baseline=run("base")["base_commit"]
    science=run("base")["code_commit"]
    check("C01-baseline",git("rev-parse",str(ANCHOR)+"^{tree}")=="eb17c9ab70b18886837f1fa226de957eb4bb0cda" and
          subprocess.run(["git","-C",ROOT,"merge-base","--is-ancestor",baseline,science]).returncode==0,
          [ANCHOR,baseline,science],["base/run.json"])
    check("C01-governance",work["branches"]=={"v1":"main","v2":"codex/v2-readonly","v3":"codex/v3-joint","platform":"feat/Platform"} and
          work["verification"]["report_committed"] and run("base")["base_ref"]=="feat/Platform",work["branches"],[str(args.workflow)])
    check("C01-entry",routing["legacy"]=="legacy route" and routing["inferred_vllm"]["ggml"] is None and
          "Framework disagrees" in routing["wrong_framework"] and "changed" in routing["changed_product"],routing,[str(args.routing)])
    product_keys=("python","bridge","cupti","activity","host_cli","nvcc","ptxas","pair_manifest","driver","torch_build","vllm_build","toolkit_cudart")
    check("C01-lock",all(sha(env[k]["path"])==env[k]["sha256"] for k in product_keys) and all(run(k)["inputs"][0]["sha256"]==lock for k in roots)
          and env["runtime"]["tf32"]=="0" and env["runtime"]["eager"],{"gpu":env["gpu"],"torch":env["packages"]["torch"],"vllm":env["packages"]["vllm"],"lock_sha256":lock},[os.environ["GPU_RA_VLLM_ENV"]])
    inv=j("base","inventory.json")
    w={k:j(k,"worker-0.json") for k in ("stock","native","base","hold")}
    bh={k:w[k]["device"]["execution"] for k in ("base","hold")}
    b,h=bh.values()
    bind=j("base","worker-binding.json")
    view=next(v for v in inv["views"] if v["name"]==WEIGHT)
    sid=view["storage_id"]
    selected=next(v for v in inv["logical"]["storages"] if v["storage_id"]==sid)
    origin=selected["origin"]
    ib=next(v for v in inv["bindings"] if v["storage_id"]==sid)
    check("C02-origin",env["model_revision"]==REV and env["model_files"]["model.safetensors"]["sha256"]==MODEL_SHA and
          origin["checkpoint_identity"]==env["checkpoint_identity"] and origin["checkpoint_dtype"]=="bfloat16" and origin["runtime_dtype"]=="float16" and
          len(origin["runtime_content_sha256"])==64,origin,["base/inventory.json","environment-lock.json"])
    check("C02-storage",view["shape"]==["32000","2048"] and view["strides_bytes"]==["4096","2"] and view["extent"]==selected["valid_bytes"]=="131072000",
          {"bytes":view["extent"],"page_count":int(view["extent"])//4096,"reservation_bytes":selected["reservation_bytes"]},["base/inventory.json"])
    check("C02-binding",ib["device"]=="0" and ib["generation"]==bind["generation"] and ib["device_base"]==bind["binding"]["base"] and
          next(v["storage_id"] for v in inv["views"] if v["name"]=="lm_head.weight")!=sid,{"binding":ib,"alias_names":[v["name"] for v in inv["views"] if v["storage_id"]==sid]},["base/inventory.json","base/worker-binding.json"])
    reference=paths["native"]/"request-0"
    tokens=witnesses(reference,reference)
    pg={k:[int(x.rsplit("/",1)[1]) for x in v] for k,v in b["served_pages_by_epoch"].items()}
    check("C02-oracle",sorted(pg["1"])==sorted(set(PROMPT)) and pg["2"]==[tokens[0]] and b["initialization_writes"]=="32000",pg,["base/worker-0.json","native/request-0/witness.json"])
    pair=env["pair"]
    mod=module_proof(pair)
    site=pair["site"]
    check("C03-pair",mod["native"]["module"]!=mod["ptx"]["module"] and mod["native"]["fatbin"]!=mod["ptx"]["fatbin"],mod,["environment-lock.json","module-pair.json"])
    check("C03-types",site["index_bytes"]=="8" and site["element_bytes"]=="2" and site["entry"]=="vllm_embedding_f16_i64",site,["module-pair.json"])
    check("C03-source-role",[site[k] for k in ("source_argument","indices_argument","output_argument")]==["0","1","2"] and
          sha(pair["input_ptx"]["path"])==pair["input_ptx"]["sha256"] and sha(pair["rewritten_ptx"]["path"])==pair["rewritten_ptx"]["sha256"],
          site,["module-pair.json","native.ptx","rewritten.ptx"])
    live={k:w[k]["device"]["module"] for k in ("base","native")}
    expected_sm="120" if args.endpoint=="sm120a" else "89"
    check("C03-load-proof",all(v["binary_sm"]==expected_sm and v["kernel"]==site["entry"] and int(v["function"]) and
          v["sha256"]==mod["native" if k=="native" else "ptx"]["module"] for k,v in live.items()),live,["base/worker-0.json","native/worker-0.json"])
    short=j("short","fixture-verdict.json")["results"]
    s=short["base"];sh=short["hold"]
    check("C04-counts",(s["tiles"],s["actual_source_loads"],s["target"]["parent_reads_completed"],s["target"]["ready_reuses"])==("192","6144","2","190"),s,["short/fixture-verdict.json"])
    values=b"".join(struct.pack("<e",i%33-16) for i in range(4096))
    expected=values[:4096]*2+values[4096:]
    check("C04-output",all((paths["short"]/k/"output.f16").read_bytes()==expected for k in ("warmup","sample1","sample2","sample3","base","hold")),
          {"bytes":len(expected),"sha256":hashlib.sha256(expected).hexdigest()},["short/*/output.f16"])
    se=clock_events(paths["short"]/"hold/trace")
    check("C04-causal",se["cold"]==[int(x["ticket"]) for x in sh["holds"]] and all(t["event_not_ready"] for t in sh["holds"]) and
          sh["event_not_ready"]=="2" and sh["events_complete"]=="192",se,["short/hold/trace","short/hold/result.json"])
    fp=j("short","profile.json")
    check("C04-profile",fp["identity"]["fixture"]=="two_rows" and len(fp["rows"])==192 and len(fp["samples"])==3 and j("short","plan.json")["status"]=="READY",
          {"rows":len(fp["rows"]),"profile_sha256":sha(paths["short"]/"profile.json")},["short/profile.json","short/plan.json"])
    phase={k:j(k,"request-0/witness.json")["phases"] for k in w}
    check("C05-request",all(witnesses(paths[k]/"request-0",reference)==tokens for k in ("native","stock")),
          {"input_tokens":[len(i["inputs"]) for i in phase["stock"]],"output_tokens":tokens,"kv_positions":[32,33]},["stock/request-0","native/request-0"])
    check("C05-native-implementation",bind["model"]=="LlamaForCausalLM" and bind["runner"]=="GPUModelRunner" and bind["backend"].endswith(".FlashAttentionImpl") and
          bind["tf32_override"]=="0" and bind["worker"].endswith(".worker.Worker"),{"worker":bind["worker"],"runner":bind["runner"],"backend":bind["backend"],"torch":bind["torch"]},["stock/worker-binding.json","base/worker-binding.json"])
    plan=j("ready","plan.json")
    consumers=[p["consumer"]["consumer"] for p in phase["native"]]
    check("C05-consumers",consumers==plan["required_consumers"] and len(w["stock"]["dispatch"])==2 and all(x["operator"]=="aten.embedding.default" and x["consumer"] for x in w["stock"]["dispatch"])
          and [x["epoch"] for x in w["stock"]["dispatch"]]==["1","2"] and
          all(len(p["stock_gpu_kernels"])==1 and symbol in p["stock_gpu_kernels"][0]
              for p,symbol in zip(phase["stock"],("vectorized_gather_kernel","indexSelectSmallIndex"))),
          {"stock":w["stock"]["dispatch"],"gpu_kernels":[p["stock_gpu_kernels"] for p in phase["stock"]],"controlled":consumers},["stock/worker-0.json","stock/request-0/witness.json","ready/plan.json"])
    check("C05-semantic",witnesses(paths["stock"]/"request-0",reference)==tokens,{"tokens":tokens,"full_bytes":[{k:t["bytes"] for k,t in p["tensors"].items()} for p in phase["stock"]]},["stock/request-0","native/request-0"])
    arguments=[p["arguments"] for p in phase["native"]]
    check("C05-binding-conversion",all(x["upstream"]["dtype"]=="torch.int32" and x["dtype"]=="torch.int64" and x["i64_ptr"]!=x["upstream"]["ptr"] for x in arguments),arguments,["native/request-0/witness.json","native/worker-binding.json"])
    profile=j("calibration","profile.json")
    samples=profile["samples"]; table=profile["rows"]
    check("C06-budget",len(samples)==3 and not profile["warmup"]["collector_enabled"] and len(table)==2120 and
          all(len(s["rows"])==2120 and s["collector_enabled"] and sum(r["path"]==CAP for r in s["rows"])==2112 for s in samples),
          {"warmup":1,"measured_requests":len(samples),"tile_samples":sum(sum(r["path"]==CAP for r in s["rows"]) for s in samples),"rows_per_request":len(table)},["calibration/profile.json"])
    activities=activity_check(j("calibration","worker-1.json")["device"],samples[0]["rows"])
    check("C06-windows",activities["windows"]==2120 and all(int(t["duration_ps"])==statistics.median([int(s["rows"][i]["duration_ps"]) for s in samples]) for i,t in enumerate(table)),activities,["calibration/worker-1.json","calibration/profile.json"])
    check("C06-profile",profile["identity"]==plan["identity"]==w["base"]["identity"] and plan["profile_sha256"]==sha(paths["calibration"]/"profile.json") and
          [r["boundary"] for r in table]==plan["boundaries"] and plan["status"]=="READY" and profile["collector_schema"]=="cupti_activity_union_v1" and
          all(j("calibration",f"worker-{i}.json")["device"]["module"]["sha256"]==mod["native"]["module"] for i in range(4)),
          {"table_sha256":plan["profile_sha256"],"identity_sha256":profile["identity_sha256"]},["calibration/profile.json","ready/plan.json"])
    check("C06-repeat",all(witnesses(paths["calibration"]/f"request-{i}",reference)==tokens for i in range(4)),{"identical_requests":4,"tokens":tokens},["native/request-0","calibration/request-{0,1,2,3}"])
    t=b["target"]
    check("C07-counts",(b["tiles"],b["actual_source_loads"],t["parent_reads_completed"],t["ready_reuses"])==("2112","67584","17","2095"),
          {"tiles":b["tiles"],"source_loads":b["actual_source_loads"],"target":t},["base/worker-0.json"])
    epochs=w["base"]["device"]["phases"]
    check("C07-phase-counts",[[e[k] for k in ("tiles","source_loads","cold_parents","ready_reuses")] for e in epochs]==[["2048","65536","16","2032"],["64","2048","1","63"]],epochs,["base/worker-0.json"])
    evt={k:clock_events(paths[k]/"request-0/trace") for k in ("base","hold")}
    check("C07-scope",evt["base"]["tiles"]==2112 and evt["base"]["consumers"]==consumers and not w["base"]["dispatch"],evt["base"],["ready/plan.json","base/request-0/trace","base/worker-0.json"])
    check("C07-values",witnesses(paths["base"]/"request-0",reference)==tokens,tokens,["base/request-0","native/request-0"])
    check("C07-target",int(t["elapsed_ps"])==int(t["compute_ps"])+int(t["exposed_media_wait_ps"]) and int(t["compute_ps"])==sum(int(r["duration_ps"]) for r in table)
          and t["pending"]=="0" and int(t["end_ps"])-int(b["origin_ps"])==int(t["elapsed_ps"]),t,["base/worker-0.json","calibration/profile.json"])
    held=h["holds"]
    check("C08-hold-policy",len(held)==17 and [int(x["ticket"]) for x in held]==evt["hold"]["cold"] and all(int(x["requested_ns"])==20_000_000 and int(x["observed_ns"])>=20_000_000 for x in held),
          {"cold_tile_ordinals":evt["hold"]["cold"],"hold_total_ns":sum(int(x["observed_ns"]) for x in held)},["hold/worker-0.json","hold/request-0/trace"])
    check("C08-wait-proof",h["event_not_ready"]=="17" and h["events_complete"]=="2112" and all(x["event_not_ready"] for x in held),{"event_not_ready":h["event_not_ready"],"gpu_completions":h["events_complete"]},["hold/worker-0.json","hold/request-0/trace"])
    check("C08-invariance",all(b[k]==h[k] for k in ("target","hashes","semantic_sha256","tiles","actual_source_loads","served_pages_by_epoch")) and witnesses(paths["hold"]/"request-0",reference)==tokens,h["hashes"],["base/worker-0.json","hold/worker-0.json","hold/request-0"])
    wall={k:dict(load_s=j(k,"engine-result.json")["load_s"],request_s=j(k,"engine-result.json")["request_wall_s"][0],
                 initialize_s=w[k]["initialization_wall_s"],diagnostic_s=w[k]["diagnostic_wall_s"]) for k in ("base","hold")}
    check("C08-wall",all(v["request_s"]>0 and v["initialize_s"]>0 for v in wall.values()),wall,["base/engine-result.json","hold/engine-result.json","{base,hold}/worker-0.json"])
    neg={v["case"]:v for v in w["base"]["negative"]}
    faults={k:short[k] for k in ("wrong_index","wrong-storage","wrong-generation")}
    check("C09-admission",all(neg[k]["error"]=="MISSING_CONSUMER_TICKET" and not neg[k]["forwarded"] for k in ("direct","view")) and
          all(faults[k]["error"] in ("STORAGE_BINDING_MISMATCH","STALE_GENERATION") for k in ("wrong-storage","wrong-generation")),{"framework":neg,"binding":faults},["base/worker-0.json","short/fixture-verdict.json"])
    check("C09-alias",not neg["view"]["forwarded"] and neg["unselected_lm_head"]["forwarded"] and neg["unselected_lm_head"]["elements"]=="16",neg,["base/worker-0.json"])
    check("C09-launch",all(v["fault"]["actual_loads"]=="0" for v in faults.values()) and faults["wrong_index"]["error"]=="TILE_PLAN_MISMATCH" and
          faults["wrong_index"]["fault"]["kernel_launches"]=="1" and faults["wrong_index"]["fault"]["device_fault"]=="1" and
          all(faults[k]["fault"]["kernel_launches"]=="0" for k in ("wrong-storage","wrong-generation")),faults,["short/fixture-verdict.json"])
    check("C09-boundary",plan["required_consumers"]==consumers,{"verified_domain":"selected-storage ATen dispatch and registered bridge admission","outside_domain":"unregistered external C++/CUDA raw-pointer reads"},["ready/plan.json","base/worker-binding.json"])
    rr=j("replay","replay-check.json");pos=rr["positive"];bad=rr["negative"]
    check("C10-positive",pos["base"]==pos["hold"] and pos["base"]["target"]==t and pos["base"]["hashes"]==b["hashes"],pos["base"],["replay/replay-check.json"])
    for key,tag,code in (("artifact-negative","artifact","TRACE_ARTIFACT_MISMATCH"),("semantic-negative","semantic","MISSING_COMPLETION")):
        check("C10-"+key,bad[tag]["error_code"]==code and not bad[tag]["target_valid"],bad[tag],["replay/replay-check.json"])
    check("C10-reuse",Path(rr["public_entry"]).resolve()==ROOT/"scripts/gpu-ra.ps1" and rr["host_cli"]==env["host_cli"] and
          git("diff",ANCHOR,science,"--","src/core/replay.cpp","src/core/target_clock.cpp","src/core/evidence.cpp")=="",rr["host_cli"],["replay/replay-check.json"])
    reg=j("legacy","regression-check.json")
    if args.endpoint=="sm120a":
        refs=["legacy/regression-check.json"]
        hist=reg["f1_history"]
        history=reg["windows_history"]
        host=reg["host"]
        smoke=reg["legacy"]
        check("C11-impact",reg["baseline"]==baseline and git("diff",baseline,science,"--",*reg["unchanged"])==""
              and len(reg["inherited"])==6,{"baseline":baseline,"unchanged":reg["unchanged"],"routes":sorted(reg["inherited"]),
              "rebuilt":["host CLI and host libraries","vLLM bridge and module pair"]},refs)
        check("C11-abi",host["candidate"]["semantic"]==host["installed"]["semantic"] and host["candidate"]["exports"]==host["installed"]["exports"]
              and host["candidate"]["bad_version"]==2 and host["candidate"]["result"]["parent_reads_completed"]=="1",
              {"host_versions":{k:v["library"] for k,v in host.items()},"prior_F1":hist},refs)
        check("C11-reuse",len(history)==2 and all(sha(h["report"]["path"])==h["report"]["sha256"] and
              sha(ROOT/read(h["report"]["path"])["manifest"])==h["manifest"] for h in history) and hist["endpoint"]=="Linux SM89"
              and sha(hist["matrix"]["path"])==hist["matrix"]["sha256"],{"windows":history,"prior_F1":hist},refs)
        check("C11-regression",reg["status"]=="passed" and smoke["base"]["target"]==smoke["hold"]["target"] and
              smoke["base"]["witness_sha256"]==smoke["hold"]["witness_sha256"] and smoke["hold"]["event_not_ready"]=="2"
              and smoke["wrong_index"]["actual_loads"]=="0",{"target":smoke["base"]["target"],"wrong_index":smoke["wrong_index"]},refs)
    else:
        changed=git("diff","--name-only",ANCHOR,science).splitlines()
        impact={"workflow":["reproduction/experiment.py","scripts/gpu-ra.ps1"],"storage":["src/core/storage.cpp","src/core/storage.hpp"],
                "device_page_service":["src/ptx/tile_owner.cpp","src/ptx/tile_owner.hpp"],"collector":["src/profiling/activity.cpp","src/profiling/activity.hpp"]}
        check("C11-impact",all(any(f in changed for f in group) for group in impact.values()),impact,["legacy/regression-check.json","workflow-cpu-check.json","base/inventory.json"])
        check("C11-abi",git("diff",ANCHOR,science,"--","include/gpu_ra/platform_c.h","src/ffi/platform_c.cpp","src/adapters/torch/linear.py")==""
              and reg["f1"]["status"]=="passed",{"public_header_blob":git("rev-parse",science+":include/gpu_ra/platform_c.h"),"torch":reg["f1"]["identity"]["torch"]},["legacy/regression-check.json"])
        historical=reg["historical_replay"]
        check("C11-reuse",historical["REGION"]["target_valid"] and historical["PTX"]["replay_complete"] and not historical["PTX"]["target_valid"] and
              git("diff",ANCHOR,science,"--","tests/platform/cases-v2.json","tests/platform/cases-v2-erratum-1.json","reports/v1-platform-v2-linux-001")=="",
              {"region":historical["REGION"].get("clock","serialized_target_v1"),"ptx":historical["PTX"]["clock"],"evidence_run":"p3-release-003"},["legacy/regression-check.json"])
        check("C11-regression",reg["legacy"]["base"]["status"]==reg["legacy"]["hold"]["status"]=="passed" and reg["legacy"]["wrong_index"]["actual_loads"]=="0"
              and reg["f1"]["status"]=="passed",{"legacy_target":reg["legacy"]["base"]["target"],"f1_variants":list(reg["f1"]["variants"])},["legacy/regression-check.json"])
    cases=read(ROOT/"tests/vllm/cases-r1.json")["cases"]
    assert set(rows)=={c["id"] for case in cases[:-1] for c in case["checks"]}
    matrix={case["id"]:{"title":case["title"],"status":"passed" if all(rows[c["id"]]["status"]=="passed" for c in case["checks"]) else "failed",
                         "checks":{c["id"]:rows[c["id"]] for c in case["checks"]}} for case in cases[:-1]}
    summary={"experiment":run("base")["experiment_id"],"scientific_commit":science,"baseline":baseline,"audit_anchor":ANCHOR,
             "runs":{k:{"id":v.name,"commit":run(k)["code_commit"],"path":str(v)} for k,v in roots.items()},
             "scope":{"model_revision":REV,"weight":WEIGHT,"runtime":env["runtime"],"clock":"ptx_serial_tile_target_v1","domain":rows["C09-boundary"]["observation"]},
             "target":t,"tokens":tokens,"wall":wall,"phase_counts":epochs,"budget":{k:j(k,"request-0/initialization-budget.json") for k in bh},
             "matrix":matrix,"C12":"pending post-commit governance verification"}
    write(dest/"case-matrix.json",summary)
    failed=[k for k,r in rows.items() if r["status"]!="passed"]
    print(json.dumps({"verified_checks":len(rows),"failed":failed,"tokens":tokens,"target":t,"output":str(dest)}))
    return int(bool(failed))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run without Python optimization to enable evidence checks")
    if sys.argv[1:2]==["module-pair"]:
        p=argparse.ArgumentParser(description="Verify embedded images and independently reconstruct the indexed PTX change.")
        p.add_argument("--pair",required=True,type=Path)
        p.add_argument("--output",required=True,type=Path)
        opts=p.parse_args(sys.argv[2:])
        pair=read(opts.pair)
        proof=module_proof(pair)
        assert proof["native"]["module"]!=proof["ptx"]["module"] and proof["native"]["fatbin"]!=proof["ptx"]["fatbin"]
        opts.output.mkdir(parents=True,exist_ok=False)
        write(opts.output/"module-proof.json",{"pair_sha256":sha(opts.pair),"architecture":pair["architecture"],
                                               "site":pair["site"],"modules":proof})
        sys.exit(0)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint",choices=("sm89","sm120a"),default="sm89")
    parser.add_argument("--run-map",type=Path)
    for k in ("runs","workflow","routing","output"): parser.add_argument("--"+k,type=Path,required=True)
    for k in ("suffix","legacy","replay"): parser.add_argument("--"+k,required=True)
    sys.exit(evaluate(parser.parse_args()))
