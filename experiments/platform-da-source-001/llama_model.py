import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from cases import ROOT,case
from gpu_region import gpu_free
from source_session import identity,put,sha
sys.path.insert(0,str(ROOT/"experiments/platform-hbf-integration-001"))
from run import tensor_info

def main():
    p=argparse.ArgumentParser()
    for key in ("bin","model","preset","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    preset=json.loads(a.preset.read_text());name=preset["tensor"]
    with a.model.open("rb") as f:
        meta=tensor_info(f,name);width,height=meta["shape"]
        first,n=preset["first_row"],preset["rows"]
        if not 0<=first<first+n<=height:raise ValueError("invalid GGUF row range")
        offset=2*width*first;size=2*width*n
        f.seek(meta["file_offset"]+offset);image=f.read(size)
    assert len(image)==size
    weights=a.out/"selected.fp16";weights.write_bytes(image)
    rows={}
    for mode in ("native","poison","ram_store","ssd_store"):
        gpu_free(a.out)
        d=a.out/mode;d.mkdir()
        cfg=case(image,d/"bytes",mode=mode if mode.endswith("_store") else "timing_only",name=name)
        cfg.update(condition=mode,selected_offset=offset,prompt=preset["prompt"],tokens=preset["tokens"])
        put(d/"session.json",cfg)
        env={**os.environ,"GGML_CUDA_DISABLE_FUSION":"1","GGML_CUDA_DISABLE_GRAPHS":"1","NVIDIA_TF32_OVERRIDE":"0"}
        with (d/"model.log").open("x") as log:
            subprocess.run([a.bin,a.model,d/"session.json",weights,d],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        result=json.loads((d/"model.json").read_text())
        rows[mode]={"tokens":result["tokens"],"kv_positions":result["kv_positions"],"vocab_size":result["vocab_size"],
                    "consumer_calls":result["consumer_calls"],"logits":[identity(f) for f in sorted(d.glob("logits-*.f32"))],
                    "consumer":[identity(f) for f in sorted(d.glob("consumer-*.bin"))]}
        if mode.endswith("_store"):
            assert result["source"]["failed"]==0 and result["source"]["data"]["nand_selections"]>0
            assert sum(r["h2d_bytes"] for r in result["model_reads"])==size*result["consumer_calls"]
            assert rows[mode]==rows["native"]
    assert rows["poison"]["consumer"]!=rows["native"]["consumer"] and rows["poison"]["logits"]!=rows["native"]["logits"]
    put(a.out/"summary.json",{"status":"passed","tensor":meta,"offset":offset,"selected_bytes":size,
        "image_sha256":sha(image),"adapter_sha256":identity(a.bin),"conditions":rows})

if __name__=="__main__":main()
