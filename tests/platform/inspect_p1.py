"""Verify the real SM89 compile pair, source hooks, and archived native outputs."""
import argparse
import array
import hashlib
import json
import math
import os
import re
import shlex
import struct
import subprocess
from pathlib import Path
from inspect_platform import CATALOG, ROOT, check, environment, git, load, run, sha, source_baseline


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def dependencies(man,out):
    if man["endpoint"]=="windows-sm120a":
        from windows_evidence import dependencies as windows_dependencies
        return windows_dependencies(man,out)
    eid=load(os.environ["GPU_RA_RUN_RECORD"])["experiment_id"]
    decision_path=ROOT/"experiments"/eid/"baseline/fixed-tf32-decision.json"
    decision=load(decision_path)
    check(decision["endpoint"]==man["endpoint"]=="linux-sm89" and decision["future_reference"]["NVIDIA_TF32_OVERRIDE"]=="0",
          "endpoint or TF32 override decision differs")
    source_report=json.loads(run("git","show",f"{decision['report_commit']}:reports/{eid}/p0-sm89-002.json"))
    check(os.environ.get("NVIDIA_TF32_OVERRIDE")=="0","fixed TF32 setting missing at process startup")
    return {"governance":source_baseline(man,source_report["code_commit"]),"environment":environment(man,out,True),
            "reference_decision":{"endpoint":decision["endpoint"],"future_reference":decision["future_reference"],
                                  "source_sha256":sha(decision_path)},"effective_tf32":"0"}


CUDA="ggml/src/ggml-cuda/"
# Anchors are required both before and after the change. Keep every source hunk,
# including the call sites that return failure to llama, alongside the excerpts.
SITES={
    "HK-ROUTE":("ggml/src/ggml-backend.cpp","ggml_backend_sched_compute_splits","// copy the input tensors","const gpu_ra_dispatch event{\"route\"","ggml_backend_sched_graph_compute_async"),
    "HK-MATMUL-SELECT":(CUDA+"ggml-cuda.cu","ggml_cuda_mul_mat","if (ggml_cuda_op_mul_mat_use_fwht","gpu_ra_before(\"select\",\"ggml_cuda_mul_mat_cublas\"","ggml_cuda_compute_forward"),
    "HK-CONVERT":(CUDA+"convert.cu","launch_contiguous_conversion","const int k4","gpu_ra_before(\"launch\",supported?","convert_unary_cont_cuda"),
    "HK-MMVF":(CUDA+"mmvf.cu","mul_mat_vec_f_switch_fusion","const bool has_fusion = fusion.gate","gpu_ra_before(\"launch\",std::is_same_v<T,half>","mul_mat_vec_f_cuda"),
    "HK-CUBLAS":(CUDA+"ggml-cuda.cu","ggml_cuda_mul_mat_cublas_impl","cublasSgemm(cublas_h","gpu_ra_before(\"library\",\"cublasSgemm\"","ggml_cuda_mul_mat_cublas"),
    "HK-GETROWS":(CUDA+"getrows.cu","get_rows_cuda_float","ggml_cuda_kernel_launch(k_get_rows_float<src0_t","gpu_ra_before(\"launch\",std::is_same_v<src0_t,half>","ggml_cuda_op_get_rows"),
    "HK-BINBCAST":(CUDA+"binbcast.cu","bin_bcast_cuda::operator()","launch_bin_bcast_pack<bin_op","gpu_ra_before(\"launch\",\"unknown.binbcast_first_operand\"","ggml_cuda_op_mul"),
    "HK-COPY":(CUDA+"ggml-cuda.cu","ggml_cuda_compute_forward","ggml_cuda_cpy(ctx, dst->src[0]","gpu_ra_before(\"copy\",\"cuda.copy\"","ggml_cuda_graph_evaluate_and_capture"),
    "HK-RETURN":(CUDA+"ggml-cuda.cu","ggml_cuda_graph_evaluate_and_capture","bool ok = ggml_cuda_compute_forward","catch(const gpu_ra_rejected&)","ggml_backend_cuda_graph_compute"),
}


def excerpt(raw,token,path):
    lines=raw.decode("utf-8").splitlines()
    idx=next((i for i,line in enumerate(lines) if token in line),None)
    check(idx is not None,"missing actual source anchor "+token)
    first=max(0,idx-6);last=min(len(lines),idx+11)
    path.write_text("\n".join(lines[first:last])+"\n",encoding="utf-8")
    return {"path":path.name,"start_line":first+1,"end_line":last,"sha256":sha(path)}


def compiler_args(line,response=False):
    if os.name=="nt":
        import sys
        if str(ROOT/"ptx") not in sys.path:
            sys.path.insert(0,str(ROOT/"ptx"))
        from compile_cuda import win_argv
        return win_argv("nvcc "+line)[1:] if response else win_argv(line)
    return shlex.split(line)


def effective_args(args,directory,ancestors=()):
    full=[]
    argv=iter(args)
    for a in argv:
        if a in ("--options-file","-optf"):
            refs=next(argv)
        elif a.startswith(("--options-file=","-optf=")):
            refs=a.split("=",1)[1]
        elif a.startswith("@"):
            refs=a[1:]
        else:
            full.append(a);continue
        for ref in refs.split(","):
            file=(directory/ref).resolve()
            check(file not in ancestors,"recursive NVCC option file")
            full.extend(effective_args(compiler_args(file.read_text(encoding="utf-8-sig").replace("\n"," "),True),directory,(*ancestors,file)))
    return full


def reviewed_commands(build,variant):
    db=build/variant/"compile_commands.json"
    rows={}
    raw_args={}
    for row in load(db):
        name=Path(row["file"])
        if name.suffix!=".cu" or "ggml-cuda.dir" not in row.get("command",str(row.get("arguments",""))):
            continue
        command=row.get("arguments") or compiler_args(row["command"])
        args=effective_args(command,Path(row["directory"]))
        check(any(a in ("-DGPU_RA_DISABLE_PDL","-DGPU_RA_DISABLE_PDL=1") for a in args),"PDL provenance missing for "+str(name))
        if variant in ("result","ptx-native"):
            check(any(a in ("-DGPU_RA_PROJECTION_PARTITION","-DGPU_RA_PROJECTION_PARTITION=1") for a in args),"missing partition")
        raw_args[str(name)]=args
        canonical=[]
        it=iter(args)
        for arg in it:
            if arg=="--keep-dir":
                next(it)
                continue
            if arg in ("--keep","-DGPU_RA_PASSTHROUGH","-DGPU_RA_PASSTHROUGH=1"):
                continue
            canonical.append(arg.replace("\\","/").replace((build/variant).as_posix(),"<variant>"))
        rows[str(name)]=canonical
    check(len(rows)>20,"incomplete ggml-cuda compilation database")
    return rows,raw_args


def review(man,out):
    build=(ROOT/man["build_root"]).resolve();llama=build/"dependencies/llama.cpp"
    ids=load(ROOT/"patches/platform-v2.identity.json");cat=load(CATALOG)["hook_review_contract"]
    candidate_tree=ids["tree"]
    if man.get("platform_tiles",False):
        for name in (["platform-tile","platform-kernel-names"]+(["platform-sm120a-getrows"] if os.name=="nt" else [])):
            overlay=load(ROOT/"patches"/(name+".identity.json"))
            check(overlay["base_tree"]==candidate_tree and sha(ROOT/"patches"/(name+".patch"))==overlay["patch_sha256"],"overlay drift "+name)
            candidate_tree=overlay["tree"]
    check(git("write-tree",cwd=llama)==candidate_tree and sha(ROOT/"patches/platform-v2.patch")==ids["patch_sha256"],"patch drift")
    definitions={r["hook_id"]:r for r in cat["hooks"]}
    check(set(definitions)==set(SITES),"reviewed hook set differs")
    artifacts=[]
    for key,(src,fn,old,new,caller) in SITES.items():
        actual=run("git","show",ids["legacy_tree"]+":"+src,cwd=llama)
        changed=(llama/src).read_bytes()
        if key=="HK-CONVERT": old="const int64_t k4 = k/4"
        delta=run("git","diff","--binary",ids["legacy_tree"],candidate_tree,"--",src,cwd=llama)
        patch=out/(key+".diff");patch.write_bytes(delta)
        upstream=run("git","show",ids["upstream"]+":"+src,cwd=llama)
        row={"hook_id":key,"base_tree":ids["legacy_tree"],"upstream":ids["upstream"],"candidate_tree":candidate_tree,
          "actual_source_path":src,"actual_function":fn,"caller":caller,
          "upstream_source_sha256":hashlib.sha256(upstream).hexdigest(),"candidate_source_sha256":sha(llama/src),
          "before_snippet_path_and_sha":excerpt(actual,old,out/(key+".before.txt")),
          "after_snippet_path_and_sha":excerpt(changed,new,out/(key+".after.txt")),
          "patch_sha":sha(patch),"patch_path":patch.name,"insertion_condition":definitions[key]["required_condition"],
          "read_write_alias_scope":"actual data address and extent checked against current selected runtime bindings",
          "error_return_chain":"dispatch callback -> typed host rejection or scheduler status -> graph compute failure -> llama_process -> structured entry status",
          "native_audit_behavior":"shared host callback logs selected paths in native_passthrough without opening page service",
          "positive_negative_probe_or_inherited_claim":["PLAT-P1-ADMISSION","PLAT-P1-M0-W" if os.name=="nt" else "PLAT-P1-M0-L"]}
        artifacts.append(row)
    cuda_src=(llama/(CUDA+"ggml-cuda.cu")).read_text()
    for marker in ['catch(const gpu_ra_rejected&) { return false; }','if(!ok) return false;',
                   'if(!ggml_cuda_graph_evaluate_and_capture','return GGML_STATUS_FAILED;',
                   'gpu_ra_before("producer"','gpu_ra_before("library","cublasSgemm"']:
        check(marker in cuda_src,"broken dispatch error or conversion chain: "+marker)
    registry=load(build/"install/adapters.local.json")["adapters"]
    common=llama/(CUDA+"common.cuh")
    check("#if !defined(GPU_RA_DISABLE_PDL)" in common.read_text(),"PDL guard missing")
    compiled={};args_by={};products={};preprocessed={}
    for variant,slot in [("result","ptx"),("ptx-native","ptx-native"),("native","matrix")]:
        rows,args=reviewed_commands(build,variant);compiled[variant]=rows;args_by[variant]=args
        file=out/(variant+".commands.json");save(file,args)
        product=Path(registry[slot]["binary"]).parent/("ggml-cuda.dll" if os.name=="nt" else "libggml-cuda.so")
        products[variant]={"path":str(product.resolve()),"sha256":sha(product),"cuda_units":len(rows),"commands_sha256":sha(file)}
        # Re-run the compiler preprocessor on a real TU with its actual response files and defines.
        cu=next(k for k in args if Path(k).name=="getrows.cu")
        argv=args[cu]; pp=[];i=0
        while i<len(argv):
            if argv[i] in ("-o","-MF","-MT","-MQ","--keep-dir"):i+=2;continue
            if argv[i] in ("-MD","-MMD","-c","--keep","-forward-unknown-to-host-compiler"):i+=1;continue
            pp.append(argv[i]);i+=1
        nv=next(i for i,x in enumerate(pp) if Path(x).stem.lower()=="nvcc")
        output=run(*pp[nv:],"-E",cwd=build/variant)
        check(len(output)>1000 and b"common.cuh" in output,"preprocessing failed to include common.cuh")
        preprocessed[variant]={"source":cu,"bytes":len(output),"sha256":hashlib.sha256(output).hexdigest(),"common_cuh_sha256":sha(common)}
    check(compiled["result"]==compiled["ptx-native"],"effective native and controlled compile commands differ outside permitted options")
    symbol_cmd=("dumpbin","/NOLOGO","/EXPORTS") if os.name=="nt" else ("nm","-D")
    controlled=run(*symbol_cmd,products["result"]["path"]);native=run(*symbol_cmd,products["ptx-native"]["path"])
    receipts={}
    for p in (build/"result").rglob("platform-ptx/*/manifest.json"):
        m=load(p); unit=m["unit"];symbol=("gpu_ra_page_bind_"+unit).encode()
        check(symbol in controlled and symbol not in native,"gate binding export mismatch "+unit)
        check(all(sha(v["path"])==v["sha256"] for v in m["artifacts"].values()),"PTX artifact drift "+unit)
        receipts[unit]={"manifest_sha256":sha(p),"native_ptx_sha256":m["artifacts"]["native_ptx"]["sha256"],
                        "rewritten_ptx_sha256":m["artifacts"]["rewritten_ptx"]["sha256"],"sites":len(m["sites"])}
    check(set(receipts)=={"convert","mmvf","binbcast","getrows"},"missing compiler receipts")
    manifest={"schema":"gpu_ra.hook_review.v1","hooks":artifacts,"products":products,"preprocessed":preprocessed,"ptx_units":receipts,
       "host_hook_sources":{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/"src/adapters/llama").glob("*")) if p.is_file()},
       "whole_build_pdl":True,"matched_partition":True,"native_device_pass":False,"short_gpu_probe_case":"PLAT-P1-ADMISSION"}
    if man.get("platform_tiles",False):
        tile=load(next(p for p in (build/"result").rglob("platform-ptx/getrows/manifest.json")))
        marked=[s for s in tile["sites"] if "tile_gate" in s]
        check(len(marked)==1 and marked[0]["width"]==2 and marked[0]["tile_gate"]["address_check"]=="before_range_lookup_and_ready",
              "missing unique F16 source-site proof")
        check(b"gpu_ra_set_target_tile" in controlled and b"gpu_ra_set_target_tile" not in native and
              all(b"gpu_ra_probe_getrows" in d and b"gpu_ra_bind_tiles" in d for d in (controlled,native)),"tile module or device gate export mismatch")
        manifest["serial_getrows"]={"before_tree":ids["tree"],"after_tree":candidate_tree,"source_sha256":sha(llama/(CUDA+"getrows.cu")),
             "dispatch_source_sha256":sha(ROOT/"src/ptx/serial_getrows.cuh"),"source_site":marked[0],"matching_native_and_timed":True}
    if os.name=="nt":
        from windows_evidence import device_evidence
        manifest["sm120a_device_evidence"]=device_evidence(man,build,products,out)
    save(out/"hook-manifest.json",manifest)
    lines=["# "+man["endpoint"]+" dispatch 源码审查","","| Hook | 固定源码位置 | 调用者 | 修改前 | 修改后 |","|---|---|---|---|---|"]
    for h in artifacts:
        key=h["hook_id"];lines.append(f'| {key} | {h["actual_source_path"]} / {h["actual_function"]} | {h["caller"]} | [{key}.before.txt]({key}.before.txt) | [{key}.after.txt]({key}.after.txt) |')
    lines+=["","各处的补丁、片段 SHA-256、原生与受控模块、预处理输入及输出身份保存在 hook-manifest.json。拒绝返回链在框架层转成失败状态，数值与实际发射另由 GPU 用例检验。"]
    (out/"hook-review.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"hooks":len(artifacts),"products":products,"receipts":receipts,"hook_manifest_sha256":sha(out/"hook-manifest.json")}


def compare_native(out):
    a,b=[out/name for name in ("native","native-repeat")]
    results=[load(p/"result.json") for p in (a,b)]
    for r in results:
        e=r["effective"]
        check(e["variant"]=="ptx-native" and e["tf32_before_cuda"]=="0" and not e["eventlab_enabled"] and
              r["drained"] and len(r["epochs"])==2 and all(s["requests"]==0 for s in r["epochs"]),"not a fixed native reference")
    check(results[0]["effective"]==results[1]["effective"] and results[0]["tokens"]==results[1]["tokens"],"native identity or argmax drift")
    files={}
    for name in ("logits-0.f32","logits-1.f32","kv.bin"):
        p=a/name;q=b/name
        check(p.stat().st_size and p.stat().st_size==q.stat().st_size and sha(p)==sha(q),"NATIVE_BASELINE_UNSTABLE "+name)
        files[name]={"bytes":p.stat().st_size,"sha256":sha(p)}
        if name.endswith(".f32"):
            values=array.array("f");values.frombytes(p.read_bytes());step=int(name[7])
            check(all(map(math.isfinite,values)) and max(range(len(values)),key=values.__getitem__)==results[0]["tokens"][step],"nonfinite logits or wrong argmax")
    check([e["dispatch"]["signature"] for e in results[0]["epochs"]]==[e["dispatch"]["signature"] for e in results[1]["epochs"]],"native dispatch drift")
    return {"tf32":"0","native_cuda_sha256":results[0]["effective"]["ggml_cuda_sha256"],"witness":files,
            "tokens":results[0]["tokens"],"prefill_input_count":len(results[0]["prompt_tokens"]),
            "decode_input_sha256":hashlib.sha256(struct.pack("<i",results[0]["tokens"][0])).hexdigest()}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["dependencies","dependencies-current","review","compare-native"])
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();m=load(args.manifest)
    if args.action.startswith("dependencies"):
        value=dependencies(m,args.output)
    else:
        value=compare_native(args.output) if args.action=="compare-native" else review(m,args.output)
    print(json.dumps(value,ensure_ascii=False,indent=2))
