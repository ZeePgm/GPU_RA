"""Rerun the registered Host replay and exercise a valid envelope with an illegal root mapping."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
root=Path(__file__).resolve().parents[2];sys.path[:0]=[str(root),str(root/"tests/vllm")]
from replay import replay,suite
from src.adapters.vllm.bridge import Bridge
from src.adapters.vllm.common import canonical,expect,read,write

def run(a):
    suite(a)
    source=a.base/"request-0/trace";dest=a.output/"bad-range"
    shutil.copytree(source,dest)
    header=read(dest/"header.json")
    header["range"]["root_byte_offset"]=str(int(header["range"]["root_byte_offset"])+4096)
    header["execution_identity"]["range"]=header["range"]
    header["storage"]=canonical(header["range"])
    footer=read(dest/"footer.json");footer["header_sha256"]=canonical(header)
    (dest/"header.json").write_text(json.dumps(header)+"\n")
    (dest/"footer.json").write_text(json.dumps(footer)+"\n")
    rejection=replay(dest,"SUBRANGE_IDENTITY_MISMATCH")
    plan=read(a.plan);wrong=dict(plan["identity"],case="0"*64)
    try:Bridge(read(os.environ["GPU_RA_MOE_ENV"])).offline("check_profile",identity=wrong,input=plan["profile_file"])
    except ValueError as err:expect("PROFILE" in str(err),"WRONG_REJECTION");mismatch=str(err)
    else:raise ValueError("MISMATCHED_PROFILE_ACCEPTED")
    write(a.output/"olmoe-replay.json",{"status":"passed","range_negative":rejection,"profile_negative":mismatch,
            "original_header":canonical(read(source/"header.json")),"derived_header":canonical(header)})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for opt in ("base","hold","plan","output"):p.add_argument("--"+opt,required=True,type=Path)
    run(p.parse_args())
