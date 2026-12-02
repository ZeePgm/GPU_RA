"""Windows SM120a loader, compiler and final-device-image evidence."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from inspect_platform import ROOT, CATALOG, check, git, load, resolve_checks, run, sha


def dependencies(man, out):
    record = load(os.environ["GPU_RA_RUN_RECORD"])
    experiment = ROOT / "experiments" / record["experiment_id"]
    meta = load(experiment / "experiment.json")
    spec = load(experiment / "config.json")["parameters"]
    check(record["status"] == "running" and record["code_commit"] == git("rev-parse", "HEAD")
          and git("branch", "--show-current") == meta["branch"], "Unbound Windows candidate")
    run("git", "merge-base", "--is-ancestor", spec["source_commit"], record["code_commit"])
    check(os.environ.get("NVIDIA_TF32_OVERRIDE") == spec["tf32_override"] == "0", "Unexpected Windows arithmetic baseline")
    cat = load(CATALOG)
    build = Path(man["build_root"]).resolve()
    cuda = Path(man["cuda_root"]).resolve()
    cupti = Path(man["cupti_library"]).resolve()
    check(cupti.is_relative_to(cuda) and cupti.name.lower().startswith("cupti64_") and cupti.suffix.lower()==".dll", "Unexpected CUPTI DLL")
    check(platform.system() == "Windows" and platform.machine().lower() in ("amd64","x86_64")
          and load(out/"capabilities.stdout")["platform"]=="Windows x64", "Endpoint OS")
    gpu = run("nvidia-smi","--query-gpu=index,name,uuid,compute_cap,driver_version,memory.total","--format=csv,noheader,nounits").decode().strip()
    device = gpu.splitlines()[0].split(", ")
    check(device[0]=="0" and "RTX 5070" in device[1] and device[3]=="12.0","Endpoint GPU")
    model = Path(man["m0"])
    check(sha(model)==cat["models"]["M0"]["sha256"] and sha(ROOT/"examples/prompt.txt")==cat["workloads"]["LLAMA_TWO_STEP"]["prompt_sha256"],"Model or prompt identity")
    registry = load(build/"install/adapters.local.json")
    products = {}
    for slot in ("ptx","ptx-native","scoped-native","scoped-target"):
        adapter = registry["adapters"][slot]
        binary = Path(adapter["binary"]).resolve()
        declared = {Path(item["path"]).resolve():item["sha256"] for item in adapter["products"]}
        check(binary in declared and binary.is_relative_to(build) and all(path.parent==binary.parent and sha(path)==digest for path,digest in declared.items()), "Changed Windows build product "+slot)
        env = dict(os.environ, GGML_BACKEND_PATH=str(binary.parent))
        env["PATH"]=os.pathsep.join([str(binary.parent),*registry["runtime_path"],env["PATH"]])
        raw = run(binary,"capabilities", env=env)
        (out/(slot+"-capabilities.stdout")).write_bytes(raw)
        caps = json.loads(raw)
        loaded = {name:Path(path).resolve() for name,path in caps["loaded_modules"].items()}
        check(caps["method"]==adapter["capabilities"]["method"] and {"ggml-cuda.dll","llama.dll"}<=loaded.keys()
              and all(path in declared and path.name.lower()==name.lower() for name,path in loaded.items()),"Wrong runtime DLLs "+slot)
        products[slot] = {"exe_sha256":declared[binary],"loaded":{name:{"path":str(path),"sha256":declared[path]} for name,path in loaded.items()}}
    cache = {}
    for variant in ("result","ptx-native","native"):
        path = build/variant/"CMakeCache.txt"
        data = path.read_text(encoding="utf-8")
        check(re.search(r"^CMAKE_CUDA_ARCHITECTURES:\w+=120a-real$",data,re.M)
              and re.search(r"^GPU_RA_VARIANT:\w+="+variant+"$",data,re.M),"Wrong CUDA variant "+variant)
        cache[variant]=sha(path)
    llama=build/"dependencies/llama.cpp"
    run(sys.executable,ROOT/"scripts/prepare.py",llama,"--platform-tiles")
    return {"governance":{"version_base":meta["base_commit"],"source":spec["source_commit"],"candidate":record["code_commit"]},
            "reference_decision":{"endpoint":man["endpoint"],"future_reference":{"NVIDIA_TF32_OVERRIDE":"0"},"config_sha256":sha(experiment/"config.json")},
            "effective_tf32":"0","environment":{"gpu":gpu,"os":platform.platform(),"products":products,"model_sha256":cat["models"]["M0"]["sha256"],
            "nvcc":run(cuda/"bin/nvcc.exe","--version").decode().strip(),"cupti":{"path":str(cupti),"sha256":sha(cupti),"kernel":"Kernel10"},
            "cache_sha256":cache,"llama_tree":git("write-tree",cwd=llama),"fixtures":resolve_checks(out,cat)}}


def disassemble(dump, env, product, errors):
    # Scan the entire cuobjdump output in bounded memory. Preserve the content and extraction coverage identities.
    h = hashlib.sha256()
    counts = {"images":0,"kernels":0,"instructions":0,"ACQBULK":0,"PREEXIT":0,"bytes":0}
    instruction = re.compile(rb"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9]*)\b")
    with errors.open("wb") as err, subprocess.Popen([dump,"--dump-sass",product],stdout=subprocess.PIPE,stderr=err,env=env) as proc:
        tail=b""
        while chunk:=proc.stdout.read(1024*1024):
            h.update(chunk)
            counts["bytes"]+=len(chunk)
            lines, _, tail=(tail+chunk).rpartition(b"\n")
            counts["images"]+=lines.count(b"code for sm_120a")
            counts["kernels"]+=lines.count(b"Function :")
            counts["instructions"]+=len(re.findall(rb"(?m)^[ \t]*/\*[0-9a-fA-F]+\*/[ \t]+(?:@!?[A-Z0-9_.]+[ \t]+)?[A-Z]",lines))
            for mnemonic in (b"ACQBULK",b"PREEXIT"):
                for line in re.findall(rb"[^\r\n]*\b"+mnemonic+rb"\b[^\r\n]*",lines) if mnemonic in lines else ():
                    match=instruction.search(line)
                    if match and match[1]==mnemonic:
                        counts[mnemonic.decode()]+=1
        check(proc.wait()==0 and not tail.strip() and min(counts[k] for k in ("images","kernels","instructions","bytes"))>0,"Empty or incomplete SM120a disassembly: "+str(product))
    return dict(counts,sass_sha256=h.hexdigest(),product_sha256=sha(product))


def device_evidence(man, build, products, out):
    dump,dis = (Path(man[k]).resolve() for k in ("cuobjdump","nvdisasm"))
    env=dict(os.environ)
    env["PATH"]=str(dis.parent)+os.pathsep+env["PATH"]
    probe=out/"pdl-positive.ptx"
    probe.write_text(".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry pdl_positive() {\n griddepcontrol.wait;\n griddepcontrol.launch_dependents;\n ret;\n}\n",encoding="ascii")
    cubin=probe.with_suffix(".cubin")
    run(Path(man["cuda_root"])/"bin/ptxas.exe","-arch=sm_120a","-o",cubin,probe)
    positive=disassemble(dump,env,cubin,out/"pdl-positive.stderr")
    check(positive["ACQBULK"] and positive["PREEXIT"],"SM120a disassembler did not recognize the PDL positive control")
    evidence={}
    for variant, product in products.items():
        ptx = {}
        for unit in ("convert","mmvf","binbcast","getrows"):
            if variant=="result":
                files=[build/variant/"platform-ptx"/unit/tag for tag in ("native.ptx","rewritten.ptx")]
            else:
                files=list((build/variant/"retained-ptx"/unit).glob("*.ptx"))
                check(len(files)==1,"Missing retained compiled PTX "+variant+"/"+unit)
            for path in files:
                data=path.read_bytes()
                kernels=len(re.findall(rb"\.entry\s+",data))
                check(kernels and b".target sm_120a" in data and not re.search(rb"\bgriddepcontrol\.",data),"PDL or missing compiled SM120a PTX "+str(path))
                ptx[unit+"/"+path.name]={"sha256":sha(path),"bytes":len(data),"kernels":kernels}
        dll=Path(product["path"])
        listing=run(dump,"--list-elf",dll,env=env)
        (out/(variant+"-images.txt")).write_bytes(listing)
        check(b"sm_120a" in listing,"Missing loaded SM120a image inventory "+variant)
        sass=disassemble(dump,env,dll,out/(variant+"-sass.stderr"))
        check(sass["ACQBULK"]==0 and sass["PREEXIT"]==0 and sass["product_sha256"]==product["sha256"],"Unexpected PDL in final loaded "+variant+" device image")
        evidence[variant]={"ptx":ptx,"sass":sass,"image_inventory_sha256":hashlib.sha256(listing).hexdigest()}
    return {"positive_control":positive,"cuobjdump_sha256":sha(dump),"nvdisasm_sha256":sha(dis),"variants":evidence}
