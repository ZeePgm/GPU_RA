"""Run the stock worker's real request with four backing conditions and compare full results."""
import argparse
import json
import os
from pathlib import Path
import sys
import importlib.metadata
from cases import ROOT,case
from gpu_region import gpu_free
from source_session import identity,put

def main():
    p=argparse.ArgumentParser()
    for key in ("lib","model","preset","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--reference-image",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    gpu_free(a.out)
    preset=json.loads(a.preset.read_text())
    sys.path.insert(0,str(ROOT))
    # Preserve established offline execution settings; capability and tensor checks happen in the worker.
    from src.adapters.vllm.engine import configure_worker
    configure_worker()
    os.environ["VLLM_HOST_IP"]="127.0.0.1"
    os.environ["GPU_RA_SELECTED_JOB"]=str(a.out/"job.json")
    os.environ["PYTHONPATH"]=os.pathsep.join([str(ROOT),str(ROOT/"src/runtime"),os.environ.get("PYTHONPATH","")])
    put(a.out/"job.json",{"output":str(a.out),"library":str(a.lib),"tokens":preset["tokens"],
        "selection":preset["selection"],"image_sha256":identity(a.reference_image) if a.reference_image else None})
    from vllm import LLM,SamplingParams
    llm=LLM(model=str(a.model),tokenizer=str(a.model),model_impl="vllm",dtype="float16",tensor_parallel_size=1,
        pipeline_parallel_size=1,enforce_eager=True,enable_prefix_caching=False,enable_chunked_prefill=False,
        async_scheduling=False,max_num_seqs=1,max_num_batched_tokens=64,max_model_len=64,
        kv_cache_memory_bytes=preset["kv_bytes"],block_size=16,enable_lora=False,cpu_offload_gb=0,
        trust_remote_code=False,generation_config="vllm",seed=0,disable_log_stats=True,
        distributed_executor_backend="uni",worker_cls="src.runtime.framework_worker.Worker")
    binding=json.loads((a.out/"binding.json").read_text())
    samples=SamplingParams(temperature=0,max_tokens=preset["tokens"],min_tokens=preset["tokens"],ignore_eos=True,detokenize=False)
    rows={}
    for mode in ("native","poison","ram_store","ssd_store"):
        gpu_free(a.out,own=True)
        d=a.out/mode;d.mkdir()
        cfg=case(bytes(binding["selected_bytes"]),d/"bytes",mode=mode if mode.endswith("_store") else "timing_only",
                 name=preset["selection"]["module"]+"."+preset["selection"]["parameter"])
        put(a.out/"trial.json",{"mode":mode,"config":cfg})
        generated=llm.generate([{"prompt_token_ids":preset["prompt"]}],samples,use_tqdm=False)
        phases=[json.loads(x.read_text()) for x in sorted(d.glob("phase-*.json"))]
        assert len(phases)==preset["tokens"] and sum(ph["hits"] for ph in phases)>0
        tensors={x.name:identity(x) for x in sorted(d.glob("*.bin"))}
        assert len(tensors)==2*preset["tokens"]
        rows[mode]={"tokens":list(generated[0].outputs[0].token_ids),"tensors":tensors,
            "consumer":[ph.get("selected_output_sha256") for ph in phases],"hits":[ph["hits"] for ph in phases]}
        if mode.endswith("_store"):
            stats=json.loads((d/"source.json").read_text())
            assert stats["data"]["nand_selections"] and not stats["pending_parents"] and not stats["failed"]
            assert all(r["copy_complete"] for ph in phases for r in ph["reads"])
            assert rows[mode]==rows["native"]
    assert rows["poison"]["consumer"]!=rows["native"]["consumer"] and rows["poison"]["tensors"]!=rows["native"]["tensors"]
    put(a.out/"summary.json",{"status":"passed","packages":{k:importlib.metadata.version(k) for k in ("vllm","torch","triton")},
        "binding":binding,"modes":rows,"scope":"selected consumer, complete logits, valid KV and tokens; no whole-model timing claim"})

if __name__=="__main__":
    main()
