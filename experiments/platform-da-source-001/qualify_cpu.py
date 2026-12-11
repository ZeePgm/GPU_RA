"""Exercise actual source pinning, fanout, finite admission and both replay contracts."""
import argparse
import copy
import json
from pathlib import Path
from cases import case
from source_session import Session, identity, put, run_schedule
from source_replay import record, replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-check", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    image = bytes(((i*37)^(i>>4)^(i>>9)^(i>>13)) & 255 for i in range(80*4096))
    (a.out/"ramp.bin").write_bytes(image)
    rows = []
    def run(label, settings, steps):
        dest = a.out/label
        dest.mkdir()
        settings = {**settings, "store_path": str(dest/"bytes")}
        put(dest/"session.json", settings)
        def check(ticket, address, size, payload, at):
            if settings["data_mode"] != "timing_only" and payload != image[address:address+size]:
                raise ValueError(f"selected bytes differ at {address}, ticket {ticket}")
        with Session(a.lib, dest/"session.json", image) as s:
            logical = run_schedule(s, steps, check)
            stats = s.stats()
        put(dest/"result.json", stats)
        if settings.get("observe_sources",True):
            d=stats["data"]
            assert d["outstanding_tickets"]==d["outstanding_attempts"]==stats["pending_dlus"]==0
            assert d["cache_slots_per_bank"]==stats["pages_per_bank"]
            assert d["model_cache_budget_bytes"]==stats["total_cache_bytes"]
        rows.append({"case": label, "senses": stats["senses"], "hits": stats["cache_hits"],
                     "unique": stats["unique_sensed_page_versions"], "target_ps": logical["target_elapsed_ps"]})
        return logical, stats, settings
    baseline = case(image, a.out/"unused")
    steps = [{"compute_ps": 0, "reads": [[7,19],[32,17],[4090,94],[8192,64]]},
             {"compute_ps": 7000, "reads": [[0,32],[4096,128],[8200,24]]}]
    logical, stats, config = run("ram", baseline, steps)
    assert stats["data"]["merged_consumers"] > 0 and stats["cache_hits"] > 0
    assert stats["senses"] > 0 and stats["data"]["nand_selections"] == stats["senses"]
    assert stats["data"]["cache_selections"] == stats["cache_hits"]
    ssd, _, _ = run("ssd", {**baseline, "data_mode":"ssd_store"}, steps)
    assert ssd == logical
    quiet, _, _ = run("no-event-output", {**baseline, "record_selections": False}, steps)
    off, _, _ = run("no-sink", {**baseline, "observe_sources": False, "data_mode":"timing_only"}, steps)
    assert {**logical, "selections":[]} == quiet == off
    for channels, stripe, remap in [(2,64,"identity"),(16,64,"c10"),(16,4096,"identity")]:
        # Cover all channels and verify each byte including unaligned cross-page reads.
        reads = [{"compute_ps": 0, "reads":[[i*4096+7,4081]]} for i in range(channels)]
        _, sample, _ = run(f"ramp-{channels}-{stripe}",case(image,a.out,channels=channels,stripe=stripe,remap=remap),reads)
        assert all(sample["per_channel_reads"])
    for slots in (1,2,4):
        # Three local pages in the same bank; a repeat evicts at 1/2, then hits at 4.
        pages=[0,2,4,0]
        _, sample, _=run(f"slots-{slots}",case(image,a.out,slots=slots),[
            {"compute_ps":0,"reads":[[p*4096+64,64]]} for p in pages])
        assert sample["senses"]==(3 if slots==4 else 4) and sample["unique_sensed_page_versions"]==3
    negative=a.out/"negative";negative.mkdir()
    put(negative/"session.json",{**baseline,"store_path":str(negative/"bytes")})
    with Session(a.lib,negative/"session.json",image) as s:
        refused=[s.submit(0,64) for _ in range(8)]
        assert all(refused) and s.submit(8192,64)==0
        s.cancel(refused[0])
        for i,t in enumerate(refused):
            _,ok,data=s.resolve(t,64)
            assert ok==(i!=0) and data==(image[:64] if ok else b"")
        try: s.resolve(refused[0],64)
        except RuntimeError: pass
        else: raise ValueError("stale ticket published")
        bad=s.submit(0,64,mismatch=True)
        at,ok,data=s.resolve(bad,64)
        assert at>0 and not ok and not data
        # Retain the first ticket's pinned extent while two later pages replace its model slot.
        old=s.submit(0,64)
        for offset in (8192,16384,24576):
            t=s.submit(offset,64)
            assert s.resolve(t,64)[2]==image[offset:offset+64]
        assert s.resolve(old,64)[2]==image[:64]
        state=s.stats()
        assert state["failed"]==1 and state["data"]["host_failures"]==1 and state["cancelled"]==1
        assert state["admission_refusals"]==1 and state["pending_parents"]==0
        put(negative/"result.json",state)
    rec=record(a.lib,config,image,steps,logical,{"kind":"constructed","cost_ps":[0,7000]})
    put(a.out/"record.json",rec)
    verified=replay("verify",rec,a.lib,image,a.out/"verify")
    override={"effective_ini":case(image,a.out,sense=17000000)["effective_ini"]}
    simulation=replay("simulate",rec,a.lib,image,a.out/"simulate",override)
    assert verified["logical"]==logical and simulation["logical"]["parents"][-1][3]>logical["parents"][-1][3]
    mutated=copy.deepcopy(rec);mutated["logical"]["parents"][-1][-1]+=1
    try: replay("verify",mutated,a.lib,image,a.out/"one-ps-mutation")
    except ValueError as e: assert "semantic replay mismatch" in str(e)
    else: raise ValueError("modified target endpoint verified")
    edge={}
    if a.reuse_check:
        import json
        import subprocess
        for mode in ("ram_store","ssd_store"):
            d=a.out/("reuse-"+mode);d.mkdir()
            put(d/"session.json",case(image,d/"bytes",slots=1,mode=mode))
            run=subprocess.run([a.reuse_check,d/"session.json"],check=True,capture_output=True,text=True)
            value=json.loads(run.stdout);put(d/"result.json",value);edge[mode]=value["status"]
        d=a.out/"full-sectors";d.mkdir()
        cfg={**baseline,"sector_requests":False};put(d/"session.json",cfg)
        with Session(a.lib,d/"session.json",image) as session:
            try: session.submit(63,65)
            except RuntimeError as error: assert "partial demand" in str(error)
            else: raise AssertionError("unsupported partial parent acquired by controller")
            ticket=session.submit(64,64)
            assert session.resolve(ticket,64)[2]==image[64:128] and session.stats()["pending_parents"]==0
        edge["invalid_parent_rolled_back"]=True
    put(a.out/"summary.json",{"status":"passed","library_sha256":identity(a.lib),"cases":rows,"additional_boundaries":edge,
        "host_failure_held":True,"cancelled_and_late_held":True,"bounded_admission":True,
        "one_ps_mutation_rejected":True,"counterfactual_target_ps":simulation["logical"]["target_elapsed_ps"]})


if __name__=="__main__":
    main()
