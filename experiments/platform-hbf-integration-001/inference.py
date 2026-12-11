"""Compare complete output logits after one real Qwen3 inference per data mode."""
import argparse
import time
import json
import os
from pathlib import Path
import subprocess

from run import configuration, digest, put


def gpu_sample():
    def query(*args):
        return subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True).strip()
    return {"compute_pids":query("--query-compute-apps=pid").splitlines(),
            "gpu_util_percent":int(query("--query-gpu=utilization.gpu"))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bin",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    reference=None
    for mode in ("native","timing_only","ram_store","ssd_store"):
        sample=gpu_sample()
        if not sample["compute_pids"] and sample["gpu_util_percent"]>=50:
            # NVML samples a trailing utilization window after our previous process exits.
            time.sleep(2)
            sample=gpu_sample()
        if sample["compute_pids"] or sample["gpu_util_percent"]>=50:
            put(out/"resource-deferred.json",{"mode":mode,"observed":sample,"completed":[r["mode"] for r in rows]})
            raise SystemExit(75)
        trial=out/mode
        trial.mkdir()
        config=configuration(trial)
        config.update(data_mode="timing_only" if mode=="native" else mode,store_path=str(trial/"image"))
        put(trial/"session.json",config)
        cmd=[str(a.bin.resolve()),"run","--model",str(a.model.resolve()),"--media-config",str(trial/"session.json"),
             "--prompt","HBF","--max-new-tokens","1","--output",str(trial/"output"),"--verify-dir",str(trial/"verify")]
        if mode=="native":cmd.append("--native-reference")
        with (trial/"stdout.json").open("x") as stdout,(trial/"stderr.log").open("x") as stderr:
            subprocess.run(cmd,stdout=stdout,stderr=stderr,check=True,env={**os.environ,"NVIDIA_TF32_OVERRIDE":"0"})
        result=json.loads((trial/"output/result.json").read_text())
        logits=sorted((trial/"verify").glob("logits-*.f32"))
        identity=[(f.name,f.stat().st_size,digest(f)) for f in logits]
        if not logits or not result["tokens"] or result["status"]!="passed": raise ValueError("missing model output")
        key=(identity,result["tokens"])
        if reference is None:reference=key
        if key!=reference:raise ValueError(f"model logits or tokens differ for {mode}")
        row={"mode":mode,"resources_before":sample,"logits":identity,"tokens":result["tokens"],"bitwise_equal":True}
        if mode!="native":
            timing=result["media"]
            if not timing["completed"] or timing["failed"] or sum(timing["per_channel_reads"])==0:
                raise ValueError("timing bridge did not complete")
            row.update(requested_bytes=timing["requested_read_bytes"],completed_ps=timing["completed_ps"],
                       origin_ps=timing["origin_ps"],elapsed_ps=timing["elapsed_ps"],per_channel_reads=timing["per_channel_reads"])
        if mode in ("ram_store","ssd_store"):
            d=result["data_delivery"]
            if not (d["external_read_bytes"]==d["delivered_h2d_bytes"]==result["verified_published_bytes"]>0 and
                    d["external_write_bytes"]==d["captured_d2h_bytes"]>0):
                raise ValueError("external transfer accounting mismatch")
            row.update(d)
        rows.append(row)
        print(mode,identity,result["tokens"],flush=True)
    put(out/"summary.json",{"status":"passed","model_sha256":digest(a.model),"binary_sha256":digest(a.bin),
                           "prompt":"HBF","max_new_tokens":1,"rows":rows})


if __name__=="__main__":
    main()
