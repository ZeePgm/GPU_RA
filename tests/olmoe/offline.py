"""CPU acceptance for the real compiled layout and backward-compatible public replay."""
import argparse
import os
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2];sys.path[:0]=[str(root),str(root/"tests/vllm")]
from replay import replay
from src.adapters.olmoe.range import CAP,ROOT_KEY
from src.adapters.vllm.bridge import Bridge
from src.adapters.vllm.common import canonical,expect,product,read,sha,write

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    env=read(os.environ["GPU_RA_MOE_ENV"]);bridge=Bridge(env)
    pair=env["pair"]
    def payloads(obj):
        if isinstance(obj,dict):
            if "path" in obj and "sha256" in obj:
                expect(sha(obj["path"])==obj["sha256"],"MODULE_PRODUCT_MISMATCH")
            for v in obj.values():payloads(v)
        if isinstance(obj,list):
            for v in obj:payloads(v)
    payloads(pair)
    expect(pair["architecture"]=="sm_89" and pair["site"]["source_argument"]=="0" and pair["site"]["element_bytes"]=="2","WRONG_PTX_SITE")
    def tiles(r,q,**delta):
        args=dict(range=r,storage=canonical(r),valid=r["range_bytes"],logical=r["root_byte_offset"],epoch="1",q=list(map(str,q)))
        return bridge.offline("olmoe_tiles",**dict(args,**delta))
    root_id=canonical({"static":"range geometry"})
    counts=[]
    for e in range(64):
        r={"schema":"storage_subrange_v1","root_key":ROOT_KEY,"root_storage_id":root_id,"root_valid_bytes":"268435456",
           "root_logical_base":"0","root_byte_offset":str(e*4194304),"expert":str(e),"range_bytes":"16384","generation":"1","content_sha256":"1"*64}
        t=tiles(r,[1,10])
        expect(len(t)==512 and len({x["id"] for x in t})==512 and not tiles(r,[]),"RANGE_TILE_COUNT")
        for j,v in enumerate(t):
            q=[1,10][j//256];row=(j%256)//32;chunk=j%32
            expect(v["id"]==f"1/{e}/{q//8}/{q%8}/{row}/{chunk}" and int(v["offset"])==2*(row*1024+chunk*32) and
                   int(v["page"])==int(v["offset"])//4096 and v["t"]==str(q) and v["n"]=="32","RANGE_TILE_COORDINATE")
        counts.append(len(t))
    neg={}
    for key,r_,q,delta,expected in [
        ("offset",dict(r,root_byte_offset="1"),[1],{},"SUBRANGE_IDENTITY_MISMATCH"),
        ("root",dict(r,root_valid_bytes="134217728"),[1],{},"SUBRANGE_IDENTITY_MISMATCH"),
        ("logical",r,[1],{"logical":"0"},"SUBRANGE_IDENTITY_MISMATCH"),
        ("generation",dict(r,generation="0"),[1],{},"SUBRANGE_IDENTITY_MISMATCH"),
        ("storage",r,[1],{"storage":"0"*64},"SUBRANGE_IDENTITY_MISMATCH"),
        ("duplicate",r,[1,1],{},"ROUTE_PLAN_MISMATCH"),
        ("unsorted",r,[10,1],{},"ROUTE_PLAN_MISMATCH")]:
        try:tiles(r_,q,**delta)
        except ValueError as err:expect(str(err)==expected,"WRONG_REJECTION");neg[key]=str(err)
        else:raise ValueError("INVALID_LAYOUT_ACCEPTED")
    origin={"layout":"loaded_allocation_metadata_v1","logical_key":"w","checkpoint_identity":root_id,"valid_bytes":"16384"}
    invrows=[{"name":key,"root_key":"w","base":"65536","valid":"16384","origin":origin,
             "dtype":"f16","offset":str(offset),"extent":str(n),"generation":"1","contiguous":True,"shape":[str(n//2)],
             "strides":["2"]} for key,offset,n in (("w",0,16384),("alias",4096,8192))]
    alias=bridge.offline("inventory",model=root_id,selected="alias",views=invrows)
    expect([s["valid_bytes"] for s in alias["logical"]["storages"]]==["16384"],"LEGACY_ALIAS_ROOT_CLOSURE_LOST")
    old=replay(a.previous/"request-0/trace")
    ref=read(a.previous/"worker-0.json")["device"]["execution"]
    expect(old["target"]==ref["target"] and old["hashes"]==ref["hashes"],"LEGACY_REPLAY_MISMATCH")
    history=read(a.f1/"result.json");expect(history["status"]=="passed","PRIOR_F1_RECEIPT")
    write(a.output/"cpu-receipt.json",{"status":"passed","range_geometry":{"experts":len(counts),"tiles_checked":sum(counts),"negatives":neg},
        "module_pair":env["pair_manifest"],"site":pair["site"],"legacy_alias":alias,"legacy_replay":{"input":product(a.previous/"request-0/trace/footer.json"),"result":old},
        "F1":{"disposition":"REUSED_EVIDENCE","receipt":product(a.f1/"result.json")},"entry":product(root/"scripts/gpu-ra.ps1")})
    print("64 expert offsets, 32768 independent tile coordinates, negative range checks and previous replay passed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("output","previous","f1"):p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
