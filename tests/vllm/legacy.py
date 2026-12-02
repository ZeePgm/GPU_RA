"""Relink the existing short llama fixture with the candidate owner and collector."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.adapters.vllm.common import ROOT,environment,expect,product,read,write


def historical_replay(root):
    from replay import replay
    results={}
    for name in ("REGION","PTX"):
        prior=root/("PLAT-P3-"+name+"-RECORD")
        expected=json.loads((prior/"replay.stdout").read_text().strip().splitlines()[-1])
        result=replay(prior/"trace",expected_target=expected["target_valid"])
        expect(result==expected,"HISTORICAL_REPLAY_RESULT_MISMATCH_"+name)
        results[name]=result
    return results


def recover(args):
    prior=args.reuse.resolve()
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    base=read(prior/"base/result.json")
    hold=read(prior/"hold/result.json")
    fault=read(prior/"wrong-index/fault.json")
    f1=read(prior/"f1/result.json")
    expect(base["status"]==hold["status"]==f1["status"]=="passed" and base["target"]==hold["target"]
           and base["semantic_sha256"]==hold["semantic_sha256"] and base["witness_sha256"]==hold["witness_sha256"]
           and int(hold["event_not_ready"])==2 and fault["actual_loads"]=="0" and fault["device_fault"]=="1","LEGACY_REGRESSION_FAILED")
    results={"prior_run":product(prior.parent/"run.json"),"historical_replay":historical_replay(args.historical),
             "legacy":{"variants":{v:product(args.build_output/v/"bin/gpu-ra-tile-regression") for v in ("ptx-native","result")},
                       "base":{k:v for k,v in base.items() if k not in ("events","budget_prefix")},
                       "hold":{k:v for k,v in hold.items() if k not in ("events","budget_prefix")},"wrong_index":fault},
             "f1":f1}
    write(dest/"regression-check.json",results)
    print(json.dumps({"status":"passed","source":str(prior),"historical":list(results["historical_replay"])}))


def execute(args):
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    build=args.build_output.resolve()
    build.mkdir(parents=True,exist_ok=False)
    env=environment()
    current=Path(env["bridge"]["path"]).parents[1]
    release=args.release.resolve()
    vendor=release/"dependencies/llama.cpp/vendor"
    cuda=Path(env["nvcc"]["path"]).parents[1]
    candidate=Path(env["activity"]["path"]).parent
    manifest,=list((release/"result").rglob("platform-ptx/getrows/manifest.json"))
    artifacts=build/"result/artifacts/platform-ptx/getrows"
    artifacts.mkdir(parents=True)
    shutil.copyfile(manifest,artifacts/"manifest.json")
    history=[]
    bins={}
    for variant in ("ptx-native","result"):
        d=build/variant/"bin";d.mkdir(parents=True,exist_ok=False)
        old=release/variant/"bin"
        for name in ("libggml-cuda.so","libggml-base.so","libggml.so"):
            (d/name).symlink_to((old/name).resolve(strict=True))
        (d/"libgpu-ra-activity.so").symlink_to(candidate/"libgpu-ra-activity.so")
        exe=d/"gpu-ra-tile-regression"
        flags=["-std=c++17","-O2","-pthread",f'-DGPU_RA_VARIANT="{variant}"']
        for macro,library in (("LLAMA","libllama.so"),("CUDA","libggml-cuda.so")):
            dynamic=subprocess.check_output(["readelf","-d",old/library],text=True)
            soname=re.search(r"\(SONAME\).*\[([^\]]+)\]",dynamic).group(1)
            flags.append(f'-DGPU_RA_{macro}_SONAME="{soname}"')
        for sub in ("src/ptx","src/ptx/include","src/core","src/common","src/profiling","include",
                    "third_party/hbf-eventlab/include"):
            flags+=["-I",str(ROOT/sub)]
        flags+=["-I",str(vendor),"-I",str(cuda/"include")]
        sources=[ROOT/"tests/vllm/legacy_probe.cpp",ROOT/"src/ptx/tile_probe.cpp",ROOT/"src/ptx/tile_consumer.cpp"]
        if variant=="result":
            flags+=["-DGPU_RA_TILES_GATED"]
            sources += [ROOT/"src/ptx/tile_owner.cpp",ROOT/"src/ptx/budget_log.cpp"]
        libs=[]
        for name in ("libhost-core.a","libhost-sha.a","libhbf_eventlab_tensor_bridge.a","libhbf_eventlab.a"):
            lib,=current.rglob(name);libs.append(str(lib))
        cmd=["g++",*flags,*map(str,sources),"-Wl,--start-group",*libs,"-Wl,--end-group",str(old/"libggml-cuda.so"),
            str(candidate/"libgpu-ra-activity.so"),"-L"+str(cuda/"lib64"),"-lcuda","-lcudart","-ldl",
            "-Wl,-rpath,"+str(old)+":"+str(candidate)+":"+str(cuda/"lib64"),"-o",str(exe)]
        subprocess.run(cmd,check=True);history.append(cmd)
        bins[variant]=exe
    def call(tag,variant,action,*extra,rc=0):
        exe=bins[variant];lib=release/variant/"bin"
        proc=subprocess.run([str(exe),"contract-test",action,str(ROOT/"tests/platform/cases-v2.json"),
            str(ROOT/"configs/platform-v1/ptx.json"),env["cupti"]["path"],str(dest/tag),*map(str,extra)],
            env=dict(os.environ,LD_LIBRARY_PATH=str(lib)+":"+str(candidate)+":"+str(cuda/"lib64")),
            capture_output=True,text=True)
        (dest/(tag+".log")).write_text(proc.stdout+proc.stderr)
        expect(proc.returncode==rc,f"LEGACY_{tag}_FAILED: "+proc.stderr[-700:])
        if not rc:return json.loads(proc.stdout)
    call("pending","result","tile-plan")
    call("profile","ptx-native","tile-calibrate",dest/"pending/plan.json")
    table=dest/"profile/compute-profile.json"
    call("ready","result","tile-plan",table)
    plan=dest/"ready/plan.json"
    base=call("base","result","tile-run",plan,table,"0")
    hold=call("hold","result","tile-run",plan,table,"20000000")
    call("wrong-index","result","tile-fault",plan,table,"changed_index_escapes_selected_range",rc=8)
    fault=read(dest/"wrong-index/fault.json")
    expect(base["semantic_sha256"]==hold["semantic_sha256"] and base["target"]==hold["target"] and
           base["witness_sha256"]==hold["witness_sha256"] and int(hold["event_not_ready"])>=1 and
           fault["actual_loads"]=="0" and fault["device_fault"]=="1","LEGACY_REGRESSION_FAILED")
    host=build/"f1-products/host/bin"
    host.mkdir(parents=True)
    for name in ("libgpu-ra-activity.so","libgpu-ra-host.so","gpu-ra-host-cli"):
        (host/name).symlink_to(candidate/name)
    cmd=[str(args.f1_python),str(ROOT/"src/adapters/torch/linear.py"),"--batch","8","--weight",str(args.f1_weight),
         "--config",str(ROOT/"configs/platform-v1/region.ini"),"--build",str(build/"f1-products"),"--cupti",env["cupti"]["path"],
         "--environment",str(args.f1_environment),"--output",str(dest/"f1")]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    (dest/"f1.log").write_text(proc.stdout+proc.stderr)
    expect(proc.returncode==0,"F1_SMOKE_FAILED: "+proc.stderr[-700:])
    previous=historical_replay(args.historical)
    results={"historical_replay":previous,"legacy":{"variants":{k:product(v) for k,v in bins.items()},"base":base,"hold":hold,"wrong_index":fault},
             "f1":read(dest/"f1/result.json"),"build_commands":history,"f1_command":cmd}
    write(dest/"regression-check.json",results)
    print(json.dumps({"status":"passed","legacy_target":base["target"],"f1":"batch 8"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("output","build-output","historical"):p.add_argument("--"+opt,type=Path,required=True)
    for opt in ("reuse","release","f1-python","f1-weight","f1-environment"):p.add_argument("--"+opt,type=Path)
    options=p.parse_args()
    (recover if options.reuse else execute)(options)
