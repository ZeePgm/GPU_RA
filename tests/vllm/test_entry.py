"""Check framework selection and product identity with two CPU-only launchers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.adapters.vllm.common import ROOT,expect,product,write


def check(dest):
    dest.mkdir(parents=True,exist_ok=False)
    cli=dest/"probe.py"
    cli.write_text("import json,os,sys\nprint(json.dumps({'argv':sys.argv[1:],'ggml':os.getenv('GGML_BACKEND_PATH')}))\n")
    if os.name == "nt":
        llama=dest/"llama.ps1"
        llama.write_text("Write-Output 'legacy route'\nexit 0\n")
    else:
        llama=dest/"llama"
        llama.write_text("#!/bin/sh\nprintf 'legacy route\\n'\n")
        llama.chmod(0o755)
    manifest={"schema":1,"adapters":{"ptx-native":{"binary":str(llama),"products":[product(llama)]},
        "vllm":{"framework":"vllm","commands":["inventory"],"launcher":{"executable":sys.executable,"argv_prefix":["-B",str(cli)]},
                "products":[product(sys.executable),product(cli)]}},"runtime_path":[]}
    reg=dest/"registry.json"
    write(reg,manifest)
    c=dest/"case.json"
    write(c,{"framework":"vllm"})
    env=dict(os.environ,GPU_RA_ADAPTERS=str(reg))
    env.pop("GGML_BACKEND_PATH",None)
    def invoke(*args):
        return subprocess.run(["pwsh","-NoProfile","-File",str(ROOT/"scripts/gpu-ra.ps1"),*args],env=env,
                              capture_output=True,text=True)
    inferred=invoke("inventory","--case",str(c))
    expect(inferred.returncode==0 and json.loads(inferred.stdout)["ggml"] is None,"ROUTE_VLLM_FAILED "+inferred.stderr)
    legacy=invoke("inventory")
    expect(legacy.returncode==0 and "legacy route" in legacy.stdout,"LEGACY_ROUTE_FAILED "+legacy.stderr)
    conflict=invoke("inventory","--framework","llama","--case",str(c))
    expect(conflict.returncode!=0 and "disagrees" in conflict.stderr,"CONFLICT_NOT_REJECTED")
    with cli.open("a") as f:f.write("# changed\n")
    changed=invoke("inventory","--case",str(c))
    expect(changed.returncode!=0 and "Installed product changed" in changed.stderr,"CHANGED_PRODUCT_ACCEPTED")
    write(dest/"entry-routing-check.json",{"inferred_vllm":json.loads(inferred.stdout),"legacy":legacy.stdout.strip(),
           "wrong_framework":conflict.stderr.strip(),"changed_product":changed.stderr.strip()})
    print("CPU framework routing passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    check(parser.parse_args().output.resolve())
