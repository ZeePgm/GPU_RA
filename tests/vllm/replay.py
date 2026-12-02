"""Exercise the installed common replay and preserve positive and negative receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.adapters.vllm.common import ROOT,expect,read,write


def replay(path,code=None,expected_target=True):
    args=["pwsh","-NoProfile","-File",str(ROOT/"scripts/gpu-ra.ps1"),"replay","--trace",str(path)]
    proc=subprocess.run(args,capture_output=True,text=True)
    output=json.loads((proc.stderr if proc.returncode else proc.stdout).strip().splitlines()[-1])
    if code:expect(proc.returncode and output.get("error_code")==code,"WRONG_REPLAY_REFUSAL "+str(output))
    else:expect(proc.returncode==0 and output["replay_complete"] and output["target_valid"] is expected_target,"REPLAY_FAILED "+str(output))
    return output


def suite(args):
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    positive={}
    for label,root in (("base",args.base),("hold",args.hold)):
        trace=root/"request-0/trace"
        observed=replay(trace)
        original=read(root/"worker-0.json")["device"]["execution"]
        expect(observed["target"]==original["target"] and observed["hashes"]==original["hashes"] and
               observed["terminal_tick_ps"]==original["terminal_tick_ps"],"REPLAY_RESULT_MISMATCH")
        positive[label]=observed
    expect(positive["base"]==positive["hold"],"BASE_HOLD_SEMANTIC_MISMATCH")
    original=args.base/"request-0/trace"
    art=dest/"bad-header"
    shutil.copytree(original,art)
    header=read(art/"header.json")
    header["profile_sha256"]="0"*64
    (art/"header.json").write_text(json.dumps(header)+"\n")
    negative={"artifact":replay(art,"TRACE_ARTIFACT_MISMATCH")}
    semantic=dest/"missing-completion"
    semantic.mkdir()
    shutil.copyfile(original/"header.json",semantic/"header.json")
    footer=read(original/"footer.json")
    events=[]
    for chunk in footer["chunks"]:
        events.extend(json.loads(s) for s in (original/chunk["file"]).read_bytes().splitlines())
    idx=next(i for i,e in enumerate(events) if e["event"]=="READ_COMPLETED")
    removed=events.pop(idx)
    chunks=[];size=0
    for i,e in enumerate(events): e["event_seq"]=str(i)
    for start in range(0,len(events),1024):
        group=events[start:start+1024]
        file=f"events-{len(chunks)}.jsonl"
        raw=b"".join((json.dumps(e,separators=(",",":"),ensure_ascii=False)+"\n").encode() for e in group)
        (semantic/file).write_bytes(raw);size+=len(raw)
        chunks.append({"file":file,"first_seq":str(start),"last_seq":str(start+len(group)-1),"count":str(len(group)),
                       "sha256":hashlib.sha256(raw).hexdigest()})
    footer.update(chunks=chunks,payload_bytes=str(size))
    write(semantic/"footer.json",footer)
    negative["semantic"]=replay(semantic,"MISSING_COMPLETION")
    result={"positive":positive,"negative":negative,"removed_parent":removed["parent_id"],"public_entry":str(ROOT/"scripts/gpu-ra.ps1"),
            "host_cli":read(os.environ["GPU_RA_VLLM_ENV"])["host_cli"]}
    write(dest/"replay-check.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for op in ("output","base","hold"):p.add_argument("--"+op,type=Path,required=True)
    suite(p.parse_args())
