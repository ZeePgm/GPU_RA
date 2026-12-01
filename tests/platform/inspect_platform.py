"""Inspect stage evidence outside the model process. Uses only the Python standard library."""
import argparse
import array
import configparser
import hashlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "tests/platform/cases-v2.json"
ACTIONS = ("new", "start", "finish", "verify")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(*args, cwd=ROOT, env=None):
    return subprocess.check_output([str(a) for a in args], cwd=cwd, env=env)


def git(*args, cwd=ROOT):
    return run("git", *args, cwd=cwd).decode().strip()


def cli_binding():
    mgr = ROOT / "reproduction/experiment.py"
    return {"script":"reproduction/experiment.py", "sha256":sha(mgr), "python":sys.executable,
            "python_sha256":sha(sys.executable), "version":sys.version,
            "argv_help":{a: [sys.executable,str(mgr),a,"--help"] for a in ACTIONS},
            "help":{a: run(sys.executable,mgr,a,"--help").decode() for a in ACTIONS},
            "new_scope":"experiment", "start_scope":"run", "finish_scope":"run", "verify_scope":"sealed run",
            "state_sequence":["preparing","prepared","running","completed|failed|interrupted|identity_drift"], "preparation_failure":"launch_failed",
            "external_record":"runs/ID/RUN/run.json","report":"reports/ID/RUN.json","seal":"seals/ID/RUN/seal.json"}


def source_baseline(man, mapped_commit=None):
    record = load(os.environ["GPU_RA_RUN_RECORD"])
    eid = record["experiment_id"]
    meta = load(ROOT / "experiments" / eid / "experiment.json")
    base = ROOT / "experiments" / eid / "baseline"
    spec = load(base / "integration-manifest.json")
    mapped = load(base / "source-map.json")
    calib = load(base / "calibration-adoption.json")
    public, merge = spec["public"], spec["integration"]
    lineage = (ROOT/ man["governance_git"]).resolve()
    branch = git("branch","--show-current")
    check(branch == meta["branch"] == "codex/exp-"+eid and meta["base_commit"]==spec["version_commits"]["v1"], "unregistered branch or base")
    check(record["status"]=="running" and record["code_commit"]==git("rev-parse","HEAD"), "run is not bound to this HEAD")
    check(spec["parents"]==git("show","-s","--format=%P",merge).split()==[meta["base_commit"],public], "wrong integration parents")
    check(spec["tree"]==git("rev-parse",merge+"^{tree}"), "integration tree mismatch")
    check(git("merge-base",meta["base_commit"],public)==spec["common_ancestor_v1_public"], "unexpected merge-base")
    for parent in spec["parents"]:
        git("merge-base","--is-ancestor",parent,record["code_commit"])
    for k, ref in spec["version_refs"].items():
        tree = lineage if k=="v3" else ROOT
        check(git("rev-parse",ref,cwd=tree)==spec["version_commits"][k], "version ref changed "+ref)
        rc = subprocess.run(["git","merge-base","--is-ancestor",public,ref],cwd=tree).returncode
        check(rc in (0,1) and rc==spec["public_is_ancestor_exit_codes_before_integration"][k], "ancestry mismatch "+ref)
    check(set(spec["conflicts"])=={"DATASETS.json","src/matrix/gate.hpp"} and
          git("rev-parse",merge+":DATASETS.json")==git("rev-parse",meta["base_commit"]+":DATASETS.json") and
          git("rev-parse",merge+":src/matrix/gate.hpp")==git("rev-parse",public+":src/matrix/gate.hpp"), "conflict resolution identity")
    for path in ["AGENTS.md","VERSION_MAP.md","reproduction","evidence","provenance"]:
        check(git("rev-parse",merge+":"+path)==git("rev-parse",meta["base_commit"]+":"+path), "governance changed in merge: "+path)
    for row in mapped:
        for k,item in [("public",row["public"]),*row["versions"].items()]:
            if item is not None:
                ref=public if k=="public" else spec["version_commits"][k]
                db=lineage if k=="v3" else ROOT
                raw=run("git","show",ref+":"+item["path"],cwd=db)
                check(hashlib.sha256(raw).hexdigest()==item["sha256"] and len(raw)==item["bytes"], "source blob differs: "+item["path"])
        path=row["candidate"]["path"]
        mapped_hash=hashlib.sha256(run("git","show",mapped_commit+":"+path)).hexdigest() if mapped_commit else sha(ROOT/path)
        check(mapped_hash==row["candidate"]["sha256"], "candidate map differs: "+row["feature"])
    check({r["feature"] for r in mapped}==set(load(CATALOG)["baseline_contract"]["source_map"]["required_rows"]), "incomplete source map")
    for label,path in [("workspace_agents_sha256","docs/platform-v2/workspace-agents.md"),("ledger_sha256","docs/platform-v2/roadmap-at-registration.md")]:
        check(sha(ROOT/path)==spec[label],label)
    ledger=(ROOT/"docs/platform-v2/roadmap-at-registration.md").read_text(encoding="utf-8")
    check(all(s in ledger for s in [eid,merge,"v2-exp1-qwen-hostram-001","GPU_RA_Dual_Platform_Plan_v2","GPU_RA_Platform_V2_Cases"]), "ledger continuity")
    check(calib["engine_origin_commit"]==meta["base_commit"] and calib["historical_run"]["verdict"]=="passed", "calibration origin")
    for key,ref in [("source_evidence",meta["base_commit"]),("candidate_evidence",merge)]:
        row=calib[key]
        raw=run("git","show",ref+":"+row["path"])
        check(hashlib.sha256(raw).hexdigest()==row["sha256"],"calibration blob differs")
        for item in calib["items"]:
            check(all(s.encode() in raw for s in item["symbols"]),"calibration call missing "+item["capability"])
    binding=load(ROOT/man["cli_binding"])
    check(binding==cli_binding(), "prepared manager binding does not match current interpreter/script/help")
    return {"management":meta["base_commit"],"public":public,"integration":merge,"integration_tree":spec["tree"],
            "candidate":record["code_commit"],"versions":spec["version_commits"],"cli_binding_sha256":sha(ROOT/man["cli_binding"]),
            "source_map_sha256":sha(base/"source-map.json"),"calibration_adoption_sha256":sha(base/"calibration-adoption.json"),
            "mapped_code_commit":mapped_commit or record["code_commit"],
            "native_reference_policy":spec["comparison_baselines"]["numerical"]}


def resolve_checks(out, cat):
    profiles={"ptx":"PTX_PLATFORM_V1","region":"REGION_PLATFORM_V1"}
    evidence={}
    for k,key in profiles.items():
        result=load(out/(k+"-resolve.stdout"))
        profile=cat["backend_configs"][key]
        check(sha(ROOT/profile["source_repository_path"])==profile["source_sha256"],"backend source lock changed")
        effective=result.pop("effective_ini").encode()
        check(hashlib.sha256(effective).hexdigest()==result["effective_sha256"],"resolver fingerprint")
        (out/(k+"-effective.ini")).write_bytes(effective)
        check(all(str(result.get(dim))==str(value) for dim,value in profile["required_effective"].items() if dim!="max_events_per_batch"),"resolver geometry "+key)
        if k=="ptx":
            source=load(ROOT/profile["source_repository_path"])
            expected=dict(source,blocks_per_bank=262144)
            check(load(ROOT/"configs/platform-v1/ptx.json")==expected and expected["max_events_per_batch"]==2000000000,"PTX fixture parameters")
        else:
            def ini(path):
                cfg=configparser.ConfigParser(strict=False)
                cfg.read(path,encoding="utf-8")
                return {(k,n):v for k in cfg.sections() for n,v in cfg[k].items()}
            expected=ini(ROOT/profile["source_repository_path"])
            for n,v in profile["copy_then_overrides"].items():
                group,field=n.rsplit(".",1)
                expected[(group,field)]=v
            check(ini(ROOT/"configs/platform-v1/region.ini")==expected, "region fixture parameters")
        evidence[k]=result
    return evidence


def environment(man,out,platform_hooks=False):
    cat=load(CATALOG)
    build=(ROOT/man["build_root"]).resolve()
    registry=load(build/"install/adapters.local.json")
    caps=load(out/"capabilities.stdout")
    check(platform.system()=="Linux" and platform.machine()=="x86_64" and caps["platform"]=="Linux x86_64", "endpoint OS")
    gpu=run("nvidia-smi","--query-gpu=index,name,uuid,compute_cap,driver_version,memory.total","--format=csv,noheader,nounits").decode().strip()
    check("RTX 6000 Ada" in gpu and "8.9" in gpu,"endpoint GPU identity")
    check(caps["default_method"]=="ptx" and caps["default_mode"]=="result","wrong default entry")
    products={}
    for slot,entry in registry["adapters"].items():
        binary=Path(entry["binary"])
        check(binary.is_relative_to(build) and binary.is_file(),"adapter from outside candidate build")
        declared={str(Path(p["path"]).resolve()):p["sha256"] for p in entry["products"]}
        check(all(sha(p)==value for p,value in declared.items()),"installed product drift")
        env=dict(os.environ,GGML_BACKEND_PATH=str(binary.parent),LD_LIBRARY_PATH=os.pathsep.join([str(binary.parent),*registry["runtime_path"]]),LD_DEBUG="libs")
        process=subprocess.run([binary,"capabilities"],env=env,capture_output=True,check=True)
        (out/(slot+"-loader.stderr")).write_bytes(process.stderr)
        (out/(slot+"-capabilities.stdout")).write_bytes(process.stdout)
        actual=json.loads(process.stdout)
        check(actual["method"]==entry["capabilities"]["method"],"adapter capabilities drift")
        loaded=[Path(p.strip()).resolve() for p in re.findall(r"calling init:\s*([^\n]+)",process.stderr.decode(errors="replace"))
                if Path(p.strip()).name.startswith(("libggml","libllama"))]
        if slot=="host":
            check(not loaded,"host-only adapter loaded a framework")
            for item in declared:
                deps=run("ldd",item).decode()
                check(not any(dep in deps for dep in ("libtorch","libllama","libggml","libcudart","libcuda.so")),"host adapter linked a GPU runtime or framework")
        else:
            check(loaded and all(str(p) in declared for p in loaded),"dependency loaded from another build")
        products[slot]={"binary":str(binary),"sha256":sha(binary),"loaded":{str(p):declared[str(p)] for p in loaded}}
    check(set(products)>={"ptx","matrix","publish"},"missing required adapters")
    llama=build/"dependencies/llama.cpp"
    tiles = platform_hooks and man.get("platform_tiles", False)
    run(sys.executable,ROOT/"scripts/prepare.py",llama,*(["--platform-tiles" if tiles else "--platform-v2"] if platform_hooks else []))
    check(git("rev-parse","HEAD",cwd=llama)=="b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9","llama upstream")
    required_tree=load(ROOT/"patches/platform-v2.identity.json")["tree"] if platform_hooks else "9f8c77f2096bc1a6fcddf23fde521faadd6025c9"
    if tiles:
        required_tree=load(ROOT/"patches/platform-kernel-names.identity.json")["tree"]
    check(git("write-tree",cwd=llama)==required_tree,"compiled llama tree")
    models={}
    for k in ["M0","M1"]:
        path=Path(man[k.lower()])
        present=path.is_file()
        check(k=="M1" or present,"M0 unavailable")
        identity=sha(path) if present else None
        check(not present or identity==cat["models"][k]["sha256"],"model mismatch "+k)
        models[k]={"available":present,"bytes":path.stat().st_size if present else None,"actual_sha256":identity,"required_sha256":cat["models"][k]["sha256"]}
    check(sha(ROOT/"examples/prompt.txt")==cat["workloads"]["LLAMA_TWO_STEP"]["prompt_sha256"],"prompt lock")
    cmakes={}
    for variant in (["result","native","ptx-native"] if platform_hooks else ["result","native"]):
        cache=build/variant/"CMakeCache.txt"
        content=cache.read_text()
        check(re.search(r"^CMAKE_CUDA_ARCHITECTURES:[^=]+=89-real$",content,re.M) and re.search("^GPU_RA_VARIANT:[^=]+="+variant+"$",content,re.M),"wrong SM or variant")
        cmakes[variant]=sha(cache)
    return {"gpu":gpu,"os_release":platform.freedesktop_os_release(),"python":sys.version,"powershell":man["powershell_version"],
            "nvcc":run(Path(man["cuda_root"])/"bin/nvcc","--version").decode().strip(),"compiler":run("c++","--version").decode().splitlines()[0],
            "cuda_root":man["cuda_root"],"entry_sha256":sha(build/"install/gpu-ra.ps1"),"cmake_cache_sha256":cmakes,"products":products,
            "models":models,"prompt_sha256":sha(ROOT/"examples/prompt.txt"),"fixtures":resolve_checks(out,cat),
            "llama_upstream":git("rev-parse","HEAD",cwd=llama),"llama_tree":git("write-tree",cwd=llama),
            "patch_sha256":sha(ROOT/"patches/llama-cuda.patch"),"eventlab_subtree":git("rev-parse","HEAD:third_party/hbf-eventlab"),
            "pdl_policy":"P1 whole-build policy independently validated by hook review" if platform_hooks else "P0 release guard on SM89; whole-build disable is a P1 build identity",
            "historical_reference":{"json":"docs/linux-sm89-verification.json","sha256":sha(ROOT/"docs/linux-sm89-verification.json"),"status":"historical_reference"}}


def numeric(out):
    a,b=[load(out/(stem+".stdout")) for stem in ("tf32-unset","tf32-zero")]
    result={}
    for name,data,tf in [("tf32-unset",a,None),("tf32-zero",b,"0")]:
        e=data["effective"]
        check(data["status"]=="passed" and e["profile"]=="p0_ptx_numeric_reference_v1" and e["tf32_before_cuda"]==tf and e["reference"] and not e["eventlab_enabled"],"wrong reference execution")
        check(data["drained"] and [p["input_count"] for p in data["epochs"]]==[len(data["prompt_tokens"]),1] and len(data["tokens"])==2,"did not complete two forward calls")
        check(all(p["requests"]==0 for p in data["epochs"]) and e["cublas_compute_type"]=="f32","reference activated media or incorrect precision")
        files={}
        for i,t in enumerate(data["tokens"]):
            p=out/name/("logits-"+str(i)+".f32")
            values=array.array("f"); values.frombytes(p.read_bytes())
            check(len(values)==151936 and all(math.isfinite(x) for x in values),"incomplete or nonfinite M0 logits")
            check(max(range(len(values)),key=values.__getitem__)==t,"argmax witness mismatch")
            files[p.name]={"sha256":sha(p),"bytes":p.stat().st_size}
        kv=out/name/"kv.bin"; check(kv.stat().st_size>0,"empty KV")
        files[kv.name]={"sha256":sha(kv),"bytes":kv.stat().st_size}
        result[name]={"tokens":data["tokens"],"prefill_input_count":len(data["prompt_tokens"]),"tf32":tf,"witness":files,
                      "decode_input_sha256":hashlib.sha256(struct.pack("<i",data["tokens"][0])).hexdigest(),"generation_ms":data["generation_ms"]}
    (out/"witness-comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    for k in ("model_sha256","prompt_sha256","gpu_ra_sha256","llama_sha256","ggml_cuda_sha256","cublas_compute_type"):
        check(a["effective"][k]==b["effective"][k],"different native identity: "+k)
    check(a["prompt_tokens"]==b["prompt_tokens"] and a["tokens"]==b["tokens"],"NUMERICAL_IDENTITY_MISMATCH: token schedule")
    check(result["tf32-unset"]["witness"]==result["tf32-zero"]["witness"],"NUMERICAL_IDENTITY_MISMATCH: logits or KV")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=["bind","baseline","env","numeric"])
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.operation=="bind": value=cli_binding()
    elif args.operation=="numeric": value=numeric(args.output)
    else:
        manifest=load(args.manifest)
        value=source_baseline(manifest) if args.operation=="baseline" else environment(manifest,args.output)
    print(json.dumps(value,ensure_ascii=False,indent=2))
