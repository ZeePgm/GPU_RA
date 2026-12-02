"""Execute the vLLM module pair on the 2-row device fixture with a fixture-specific profile."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.adapters.vllm.bridge import Bridge, make_plan
from src.adapters.vllm.common import CAP,ROOT,canonical,environment,expect,read,sha,write


def run_fixture(root):
    import torch
    root.mkdir(parents=True,exist_ok=False)
    env=environment()
    torch.cuda.set_device(0)
    values=((torch.arange(4096,dtype=torch.int32)%33)-16).to(torch.float16).reshape(2,2048)
    ids_cpu=torch.tensor([0,0,1],dtype=torch.int64)
    expected=values.index_select(0,ids_cpu).contiguous().numpy().tobytes()
    expected_sha=__import__("hashlib").sha256(expected).hexdigest()
    weight=values.cuda()
    ids=ids_cpu.cuda()
    stream=torch.cuda.Stream()
    torch.cuda.synchronize()
    binding={"storage":canonical({"fixture":"two_rows_f16_i64","weight":__import__("hashlib").sha256(values.numpy().tobytes()).hexdigest()}),
             "valid":"8192","columns":"2048","generation":"1","logical":"0","base":str(weight.data_ptr())}
    bridge=Bridge(env)
    identity={"capability":CAP,"fixture":"two_rows","pair":env["pair_manifest"]["sha256"],"gpu":env["gpu"],
              "bridge":env["bridge"]["sha256"],"indices":["0","0","1"],"weights":binding["storage"],"collector":env["cupti"]["sha256"]}
    media={k:str(v) for k,v in read(ROOT/"configs/platform-v1/ptx.json").items()}
    plan=make_plan(bridge,identity,binding,[[0,0,1]],media,False)
    def execute(tag,mode,hold=0,wrong=False,storage=None,generation=1):
        dest=root/tag
        dest.mkdir()
        cfg={"mode":mode,"pair":env["pair"],"cupti":env["cupti"],"keep_activities":tag=="sample1",
             "hold_ns":str(hold),"run_id":tag,"trace":str(dest/"trace"),"evidence":str(dest),
             "plan":plan,"profile":str(root/"profile.json")}
        bridge.open(cfg)
        output=weight.new_empty((3,2048))
        actual_ids=torch.tensor([1,0,1],device=weight.device,dtype=torch.int64) if wrong else ids
        torch.cuda.synchronize()
        try:
            bridge.call("bind",**binding)
            bridge.call("begin",epoch="1",tokens=["0","0","1"])
            with torch.cuda.stream(stream): bridge.embedding(weight,actual_ids,output,stream,storage or binding["storage"],generation)
            bridge.call("end")
            result=bridge.call("finish")
            raw=output.cpu().contiguous().numpy().tobytes()
            expect(raw==expected,"FIXTURE_NUMERIC_MISMATCH")
            (dest/"output.f16").write_bytes(raw)
            result["witness"]={"embedding":expected_sha}
            write(dest/"result.json",result)
            return result
        finally:
            bridge.close()
    warm=execute("warmup","native")
    samples=[execute("sample"+str(i),"calibrate") for i in range(1,4)]
    def measured(r):
        return {k:r[k] for k in ("rows","collector_enabled","witness")}
    profile=bridge.offline("profile",identity=identity,output=str(root/"profile.json"),warmup=measured(warm),samples=[measured(r) for r in samples])
    expect(len(profile["rows"])==192,"FIXTURE_PROFILE_ROWS")
    plan.update(status="READY",profile_sha256=sha(root/"profile.json"))
    write(root/"plan.json",plan)
    results={}
    for tag,hold in (("base",0),("hold",20000000)):
        out=execute(tag,"ptx",hold)["execution"]
        expect((out["tiles"],out["actual_source_loads"],out["target"]["parent_reads_completed"],out["target"]["ready_reuses"])==
               ("192","6144","2","190"),"FIXTURE_COUNTS")
        expect(out["events_complete"]=="192","FIXTURE_EVENT_COMPLETION")
        if hold:expect(len(out["holds"])==2 and int(out["event_not_ready"])>0,"FIXTURE_HOLD")
        results[tag]={k:out[k] for k in ("target","hashes","actual_source_loads","tiles","event_not_ready","events_complete","holds")}
    expect(results["base"]["target"]==results["hold"]["target"] and results["base"]["hashes"]==results["hold"]["hashes"],"FIXTURE_HOLD_MISMATCH")
    try:
        execute("wrong-index","ptx",wrong=True)
    except ValueError as err:
        fault=read(root/"wrong-index/device-fault.json")
        expect(str(err)=="TILE_PLAN_MISMATCH" and fault["actual_loads"]=="0" and fault["ticket"]=="1"
               and fault["kernel_launches"]=="1","WRONG_FAULT")
        results["wrong_index"]={"error":str(err),"fault":fault}
    else: raise ValueError("WRONG_INDEX_ACCEPTED")
    for label,kwargs in (("wrong-storage",{"storage":"different-storage"}),("wrong-generation",{"generation":2})):
        try:execute(label,"ptx",**kwargs)
        except ValueError as err:
            fault=read(root/label/"device-fault.json")
            expect(str(err)=="STORAGE_BINDING_MISMATCH" and fault["kernel_launches"]=="0"
                   and fault["actual_loads"]=="0","BAD_BINDING_REACHED_GPU")
            results[label]={"error":str(err),"fault":fault}
        else:raise ValueError("BAD_BINDING_ACCEPTED")
    write(root/"fixture-verdict.json",{"status":"passed","profile_sha256":plan["profile_sha256"],"results":results})
    print(json.dumps({"status":"passed","results":results}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    run_fixture(p.parse_args().output.resolve())
