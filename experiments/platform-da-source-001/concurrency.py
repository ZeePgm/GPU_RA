"""Construct sector cohorts from the upstream serial/parallel workload and verify its CUDA oracle."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from cases import case
from gpu_region import gpu_free
from source_session import Session, identity, put


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--lib",type=Path,required=True)
    p.add_argument("--bench",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=16)
    a=p.parse_args()
    if a.steps<4 or a.steps%4:raise ValueError("four independent reads per parallel cohort")
    a.out.mkdir(parents=True,exist_ok=False)
    image=bytearray(a.steps*4096)
    for page in range(a.steps):
        struct.pack_into("<32I",image,page*4096,*[(page+1)%a.steps]*32)
    image=bytes(image);rows=[]
    for mode in ("serial","parallel"):
        gpu_free(a.out)
        native=a.out/(mode+"-cuda.json")
        subprocess.run([a.bench,"--mode",mode,"--metadata",native,"--steps",str(a.steps),"--compute-iters","8192"],check=True)
        reference=json.loads(native.read_text())
        assert reference["correct"] and reference["binary_version"]==80
        for mshrs,mocs in [(2,256),(16,256),(16,1)]:
            dest=a.out/f"{mode}-mshr{mshrs}-mocs{mocs}";dest.mkdir()
            cfg=case(image,dest/"bytes",channels=2,name="upstream-latency-nodes",record=False)
            cfg.update(gpu_mshrs=mshrs,gpu_max_outstanding=32,ticket_limit=32)
            cfg["effective_ini"]=cfg["effective_ini"].replace("mocs_selected=256",f"mocs_selected={mocs}")
            put(dest/"session.json",cfg)
            sums=[0]*32;page=0;cohorts=[]
            with Session(a.lib,dest/"session.json",image) as session:
                origin=session.now
                for index in range(0,a.steps,1 if mode=="serial" else 4):
                    pages=[page] if mode=="serial" else list(range(index,index+4))
                    arrival=session.now
                    pending=[]
                    for selected in pages:
                        for sector in range(4):
                            address=selected*4096+32*sector
                            ticket=session.submit(address,32,arrival)
                            assert ticket
                            pending.append((ticket,selected,sector))
                    completed=[]
                    for ticket,selected,sector in pending:
                        tick,ok,raw=session.resolve(ticket,32);assert ok
                        values=struct.unpack("<8I",raw);assert all(v==(selected+1)%a.steps for v in values)
                        for lane,val in enumerate(values):
                            sums[8*sector+lane]+=val
                        if mode=="serial":page=values[0]
                        completed.append([ticket,selected,sector,tick])
                    cohorts.append({"arrival_ps":arrival,"reads":completed})
                stats=session.stats()
                assert sums==reference["results"][:32] and stats["pending_parents"]==0 and not stats["failed"]
                row={"frontend":mode,"mshrs":mshrs,"mocs":mocs,"max_mshrs":stats["max_mshrs"],
                    "peak_outstanding":stats["max_outstanding"],"elapsed_ps":session.now-origin,
                    "requested_read_bytes":stats["requested_read_bytes"],"backend_read_bytes":stats["backend_read_bytes"],
                    "per_channel_reads":stats["per_channel_reads"]}
            assert row["requested_read_bytes"]==a.steps*128
            put(dest/"cohorts.json",cohorts);put(dest/"stats.json",stats);rows.append(row)
    assert rows[4]["max_mshrs"]>rows[3]["max_mshrs"] and rows[4]["peak_outstanding"]>rows[1]["peak_outstanding"]
    put(a.out/"summary.json",{"status":"passed","workload":"upstream hbf_latency_serial and hbf_latency_parallel",
        "cuda_binary_sha256":identity(a.bench),"logical_workload":"constructed 32 B sector cohorts; serial uses returned next page; parallel uses four independent pages",
        "metric_scope":"modeled HBF memory interval; upstream CUDA verifies all 128 lane outputs","settings":rows})


if __name__=="__main__":
    main()
