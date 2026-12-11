"""Run the configuration matrix on a repeatable sample of one GGUF weight tensor."""
import argparse
import configparser
import hashlib
import itertools
import json
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_INI = ROOT / "third_party/hbf-eventlab/experiments/simulated_gpu/gpt2/config/gpt2-eventlab-device.ini"
REMAPS = ["identity", "c10", "c11", "c12", "c10_b11", "channel_xor22"]
STRIPES = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 262144,
           524288, 1048576, 2097152, 32 * 1024**2]


def put(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_info(stream, wanted):
    def scalar(code):
        return struct.unpack("<" + code, stream.read(struct.calcsize("<" + code)))[0]

    def string():
        return stream.read(scalar("Q")).decode()

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(kind, count=1):
        if kind in sizes:
            stream.seek(sizes[kind] * count, 1)
        elif kind == 8:
            for _ in range(count):
                length = scalar("Q")
                stream.seek(length, 1)
        elif kind == 9:
            for _ in range(count):
                skip(scalar("I"), scalar("Q"))
        else:
            raise ValueError("unknown GGUF metadata type")

    if stream.read(4) != b"GGUF" or scalar("I") != 3:
        raise ValueError("expected GGUF v3")
    tensors, keys, alignment = scalar("Q"), scalar("Q"), 32
    for _ in range(keys):
        key, kind = string(), scalar("I")
        if key == "general.alignment" and kind == 4:
            alignment = scalar("I")
        else:
            skip(kind)
    found = None
    for _ in range(tensors):
        name = string()
        shape = [scalar("Q") for _ in range(scalar("I"))]
        kind, offset = scalar("I"), scalar("Q")
        if name == wanted:
            if kind != 1 or len(shape) != 2:
                raise ValueError("expected a two-dimensional F16 projection")
            found = dict(tensor=name, shape=shape, dtype="F16", offset=offset, bytes=2*shape[0]*shape[1])
    if found is None:
        raise ValueError(wanted)
    found["file_offset"] = (stream.tell()+alignment-1)//alignment*alignment+found.pop("offset")
    return found


def configuration(path, stripe=4096, banks=1024, slots=2, remap="identity", mshrs=128,
                  issue=128, mocs=256, buffers=16, wait=10000, threshold=32, merge=True, window=0):
    cfg = configparser.ConfigParser()
    cfg.read(BASE_INI)
    geometry = cfg["device.geometry"]
    geometry["banks_per_die"] = str(banks//64)
    geometry["blocks_per_bank"] = str(16384//banks)
    cfg["address"]["interleave_bytes"] = str(stripe)
    cfg["host"]["write_mode"] = "fragment64" if stripe < 4096 else "burst4096"
    cfg["device.selected"]["mocs_selected"] = str(mocs)
    cfg["execution.bank_cache"] = {"pages_per_bank": str(slots)}
    cfg["execution.nand_scheduler"] = {"sense_order": "ready_round"}
    cfg["execution.read_dispatch"] = {"wait_ps": str(wait), "threshold": str(threshold)}
    cfg["execution.buffers"] = {"ingress_entries": str(buffers), "egress_entries": str(buffers),
                                "ingress_payload_bytes": str(max(4096,buffers*1024)), "egress_payload_bytes": str(buffers*64)}
    with (path/"device.ini").open("w") as ini:
        cfg.write(ini, space_around_delimiters=False)
    session = dict(eventlab_ini="device.ini", gpu_remap=remap, gpu_mshrs=mshrs, gpu_max_outstanding=issue,
                   gpu_merge_reads=merge, gpu_read_window_ps=window, data_mode="timing_only")
    put(path/"session.json",session)
    return session


def workload(model, out):
    name = "blk.10.ffn_down.weight"
    with model.open("rb") as stream:
        meta = tensor_info(stream, name)
        # 4 MiB-separated rows contend for the same Bank under global interleaving.
        # The second window exercises the bit used by c12 at 16 MiB.
        windows = [0,1024,2048,3072,4160,5184]
        batches = []
        pages = []
        for group in windows:
            locs = [group+lane for lane in range(0,16,2)]
            pages.extend(locs)
            batches.append([[page*4096+offset,32] for page in locs for offset in (0,32,128,160)])
        if (max(pages)+1)*4096 > meta["bytes"]:
            raise ValueError("tensor does not contain the selected 20 MiB offset")
        with (out/"weights.bin").open("xb") as data:
            for page in pages:
                stream.seek(meta["file_offset"]+page*4096)
                buf=stream.read(4096)
                if len(buf)!=4096:
                    raise ValueError("truncated tensor")
                data.write(buf)
    meta.update(model=model.name, model_sha256=digest(model), sampled_pages=pages,
                sample_sha256=digest(out/"weights.bin"), address_base="tensor-relative byte 0")
    put(out/"tensor.json",meta)
    put(out/"sample.json", {"tensor":meta["tensor"], "model_sha256":meta["model_sha256"], "batches":batches*3})
    # One open cohort gives MSHR and issue limits independent opportunities to bind.
    pressure = [[p*4096+unit*64+half,32] for unit in range(16) for p in pages for half in (0,32)]
    put(out/"pressure.json", {"tensor":meta["tensor"], "model_sha256":meta["model_sha256"], "batches":[pressure]})
    return meta


def run_json(args, path):
    with path.open("x") as out:
        subprocess.run([str(x) for x in args], stdout=out, check=True)
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    meta=workload(args.model,out)
    cli=args.bin.resolve()/"gpu-ra-host-cli"
    summary=[]
    seen={}
    def case(label, dataset="sample", **settings):
        identity=(dataset,tuple(sorted(settings.items())))
        if identity in seen:
            return seen[identity]
        folder=out/label
        folder.mkdir()
        configuration(folder,**settings)
        record=run_json([cli,"bridge-run",folder/"session.json",out/(dataset+".json")], folder/"record.json")
        replay=run_json([cli,"bridge-replay",folder/"record.json"],folder/"replay.json")
        result=record["result"]
        if not replay["exact_replay"] or replay["result"]!=result or result["failed"] or not result["completed"] or sum(result["per_channel_reads"])==0:
            raise ValueError(f"failed completion or replay: {label}")
        counters={k:v for k,v in result.items() if k not in ("effective_ini","parent_completion_ps")}
        row=dict(case=label,workload=dataset,settings=settings,exact_replay=True,**counters)
        summary.append(row)
        seen[identity]=row
        print(label,result["elapsed_ps"],result["senses"],flush=True)
        return row
    for stripe in STRIPES:
        case(f"stripe-{stripe}",stripe=stripe)
    rows={}
    for banks, slots in [(512,4),(1024,2),(2048,1),(1024,4),(2048,2)]:
        for remap in REMAPS:
            rows[banks,slots,remap]=case(f"cache-{banks}x{slots}-{remap}",banks=banks,slots=slots,remap=remap)
    for mshrs,issue,mocs in itertools.product([128,512,2048,4096],[64,256],[1,256]):
        case(f"credit-{mshrs}-{issue}-{mocs}","pressure",mshrs=mshrs,issue=issue,mocs=mocs)
    for buffers,wait,threshold in itertools.product([4,32],[0,10000],[4,32]):
        case(f"buffers-{buffers}-{wait}-{threshold}","pressure",buffers=buffers,wait=wait,threshold=threshold)
    for merge,window in itertools.product([False,True],[0,5000]):
        case(f"merge-{int(merge)}-{window}","pressure",merge=merge,window=window)
    baseline=rows[1024,2,"identity"]
    active=lambda row:sum(n>0 for n in row["per_channel_reads"])
    if active(baseline)!=8 or any(active(rows[1024,2,m])!=16 for m in ("c10","c11","c12")):
        raise AssertionError("unexpected XOR channel coverage")
    if not rows[1024,4,"identity"]["senses"]<baseline["senses"] or rows[2048,2,"identity"]["senses"]>baseline["senses"]:
        raise AssertionError("unexpected cache-capacity response")
    base=out/"cache-1024x2-identity/record.json"
    put(out/"override.json",{"gpu_remap":"c10","gpu_mshrs":512})
    override=run_json([cli,"bridge-replay",base,out/"override.json"],out/"exploration.json")
    if override["exact_replay"] or override["result"]["gpu_mshrs"]!=512 or active(override["result"])!=16:
        raise AssertionError("replay override not applied")
    stores=[]
    for mode in ["ram_store","ssd_store"]:
        stores.append(run_json([args.bin/"gpu-ra-byte-store-check",mode,out/"weights.bin",out/(mode+".payload")],out/(mode+".json")))
    for mode in ("tile","region"):
        folder=out/("cache-1024x2-c10")
        session=json.loads((folder/"session.json").read_text())
        session["eventlab_ini_text"]=(folder/session.pop("eventlab_ini")).read_text()
        put(out/(mode+"-session.json"),session)
        run_json([cli,mode+"-evidence-fixture",out/(mode+"-session.json"),out/(mode+"-trace")],out/(mode+"-record.json"))
        replay=run_json([cli,"replay","--trace",out/(mode+"-trace")],out/(mode+"-replay.json"))
        if not replay["replay_complete"]: raise AssertionError(mode+" replay")
    put(out/"summary.json",{"status":"passed","binary_sha256":digest(cli),"tensor":meta,"case_count":len(summary),"rows":summary,"byte_stores":stores})


if __name__=="__main__":
    main()
