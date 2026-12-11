"""Run native and poisoned, source-selected CUDA consumers on a real expert range."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time
from cases import case
from source_session import Session, identity, put, sha
from source_replay import record, replay
from cuda_gate import Gate


def gpu_free(path, own=False):
    import os
    def query(query):
        return subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader,nounits"],text=True).strip()
    pids=[int(i) for i in query("--query-compute-apps=pid").splitlines() if i]
    util=int(query("--query-gpu=utilization.gpu"))
    foreign=set(pids)-({os.getpid()} if own else set())
    if foreign or (not pids and util>=50):
        put(path/"resource-deferred.json",{"compute_pids":pids,"gpu_util_percent":util})
        raise SystemExit(75)


def main():
    p=argparse.ArgumentParser()
    for key in ("lib","gate","image","manifest","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    gpu_free(a.out)
    image=a.image.read_bytes();manifest=json.loads(a.manifest.read_text())
    assert manifest["image_sha256"]==sha(image)
    width=manifest["shape"][1];size=4096;pages=len(image)//size
    assert pages>=2 and size%(width*2)==0
    reference={};costs={};samples={}
    # Profile the same device consumer after independent population of resident backing.
    with Gate(a.gate,size,width) as g:
        tid=0
        for page in range(pages):
            data=image[page*size:(page+1)*size]
            durations=[]
            for repeat in range(10):
                tid+=1;g.act("begin",tid,data)
                observed,projection,start,end,next_value=g.take(tid)
                assert observed==data and end>=start
                if repeat: durations.append((end-start)*1000)
            reference[page]=(projection,next_value);costs[page]=int(statistics.median(durations));samples[page]=durations
            (a.out/f"native-{page}.f32").write_bytes(projection)
        tid+=1;g.act("begin",tid,b"\xa5"*size)
        poisoned=g.take(tid)[1]
        assert all(poisoned!=value[0] for value in reference.values())
    plan=[]
    page=0
    for i in range(pages+2):
        plan.append(page)
        page=(page+1+reference[page][1]%(pages-1))%pages
    # After the value-dependent chain, touch any remaining rows to prove complete coverage.
    plan+=sorted(set(range(pages))-set(plan))
    profile={"consumer_sha256":identity(a.gate),"input_sha256":sha(image),"width":width,
             "compute_ps":costs,"device_globaltimer_ps_samples":samples,"method":"median of nine after one warmup per page"}
    put(a.out/"native-profile.json",profile)
    rows=[];records={}
    for label,mode,channels,stripe,slots,hold,sense in [
        ("ram","ram_store",2,4096,1,0,15000000),("ssd","ssd_store",2,4096,1,0,15000000),
        ("host-hold","ram_store",2,4096,1,15000000,15000000),("payload-hold","ram_store",2,4096,1,15000000,15000000),
        ("slow-sense","ram_store",2,4096,1,0,17000000),("stripe64","ram_store",16,64,2,0,15000000),
        ("stripe4k","ssd_store",16,4096,4,0,15000000)]:
        gpu_free(a.out,own=True)
        out=a.out/label;out.mkdir()
        cfg=case(image,out/"bytes",channels=channels,stripe=stripe,slots=slots,sense=sense,mode=mode,
                 name=manifest["object"],remap="c10" if stripe==64 else "identity")
        put(out/"session.json",cfg)
        events=[];parents=[];steps=[];projections=[];start_wall=time.perf_counter_ns()
        previous=None;last_next=None;ui_begin=None
        with Session(a.lib,out/"session.json",image) as session, Gate(a.gate,size,width) as gate:
            origin=session.now
            for index,expected_page in enumerate(plan):
                if index and index<pages+2:
                    page=(previous+1+last_next%(pages-1))%pages
                    assert page==expected_page
                else: page=expected_page
                addr=page*size;compute=costs[previous] if previous is not None else 0
                arrival=session.now+compute;session.advance(arrival)
                steps.append({"compute_ps":compute,"reads":[[addr,size]]})
                t=session.submit(addr,size);assert t
                if ui_begin is None: ui_begin=time.perf_counter_ns()
                gate.act("begin",t,None)
                assert gate.query("waiting",t) and not gate.query("publish",t)
                completion,ok,payload=session.resolve(t,size)
                assert ok and len(payload)==size
                payload_at=time.perf_counter_ns()
                if label=="host-hold":
                    gate.act("copy",t,payload,size);gate.act("copy_done",t)
                    dma_at=time.perf_counter_ns()
                    assert not gate.query("publish",t)
                    time.sleep(hold/1e9)
                    assert gate.query("waiting",t) and not gate.query("publish",t)
                    gate.act("model",t,1)
                    assert not gate.query("publish",t)
                    gate.act("target",t)
                else:
                    gate.act("model",t,1);gate.act("target",t)
                    assert not gate.query("publish",t)
                    if hold:
                        time.sleep(hold/1e9)
                        assert gate.query("waiting",t) and not gate.query("publish",t)
                    gate.act("copy",t,payload,size);gate.act("copy_done",t)
                    dma_at=time.perf_counter_ns()
                assert gate.query("publish",t)
                observed,projection,begin,end,last_next=gate.take(t)
                assert observed==image[addr:addr+size] and (projection,last_next)==reference[page]
                parents.append([t,addr,size,arrival,completion,completion])
                events.append({"ticket":t,"page":page,"model_complete_ps":completion,"target_data_ready_ps":completion,
                    "payload_ready_wall_ns":payload_at,"h2d_done_wall_ns":dma_at,"consumer_start_globaltimer_ns":begin,
                    "consumer_end_globaltimer_ns":end,"device_next":last_next})
                projections.append(projection);previous=page
            stats=session.stats()
            logical={"origin_ps":origin,"target_elapsed_ps":session.now-origin,"parents":parents,
                **{k:stats[k] for k in ("selections","per_channel_reads","backend_read_bytes","unique_sensed_page_versions",
                                        "cache_hits","pending_parents","pending_dlus")}}
        wall=time.perf_counter_ns()-ui_begin
        put(out/"events.json",events);put(out/"stats.json",stats)
        (out/"projections.f32").write_bytes(b"".join(projections))
        rec=record(a.lib,cfg,image,steps,logical,profile);put(out/"record.json",rec)
        replay("verify",rec,a.lib,image,out/"verify")
        records[label]=logical
        rows.append({"case":label,"pages":plan,"target_elapsed_ps":logical["target_elapsed_ps"],
            "consumer_window_wall_ns":wall,"whole_wall_ns":time.perf_counter_ns()-start_wall,"issued":len(plan),
            "h2d_bytes":len(plan)*size,"ready_blocked":len(plan),"projection_sha256":sha(b"".join(projections)),
            "senses":stats["senses"],"cache_hits":stats["cache_hits"],"per_channel_reads":stats["per_channel_reads"]})
    baseline=records["ram"]
    for i,label in enumerate(("ssd","host-hold","payload-hold"),1):
        assert records[label]==baseline
        if i>=2:assert rows[i]["consumer_window_wall_ns"]>=len(plan)*15000000
    assert records["slow-sense"]["parents"][1][3]>baseline["parents"][1][3]
    assert records["slow-sense"]["target_elapsed_ps"]>baseline["target_elapsed_ps"]
    assert len(set(r["projection_sha256"] for r in rows))==1 and all(records["stripe64"]["per_channel_reads"])
    put(a.out/"summary.json",{"status":"passed","scope":manifest,"gate_sha256":identity(a.gate),"cases":rows,
        "device":subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"],text=True).strip(),
        "physical_clock":"host perf_counter_ns, separate CUDA %globaltimer ns","target_window":"through final data-ready; native compute between dependent reads",
        "calibration":"native-profile.json","poison_projection_distinct":True})


if __name__=="__main__":
    main()
