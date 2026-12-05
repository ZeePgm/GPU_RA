"""Exercise the previous embedding fixture using the new bridge and its original module pair."""
import argparse
import os
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2];sys.path[:0]=[str(root),str(root/"tests/vllm")]
from short_fixture import run_fixture
from src.adapters.vllm.common import read,write

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    a.output.mkdir(parents=True)
    prior=read(os.environ["GPU_RA_VLLM_ENV"]);candidate=read(os.environ["GPU_RA_MOE_ENV"])
    for component in ("bridge","activity","host_cli"):prior[component]=candidate[component]
    lock=a.output/"embedding-environment.json";write(lock,prior);os.environ["GPU_RA_VLLM_ENV"]=str(lock)
    run_fixture(a.output/"fixture")
