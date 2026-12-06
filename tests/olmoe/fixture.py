"""Short real W2 GPU fixture with its own recurring routes, oracle and CUPTI calibration."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import triton.language as tl
from src.adapters.vllm.bridge import Bridge
from src.adapters.vllm.common import canonical,expect,read,sha,write
from src.adapters.olmoe.partition import Partition
from src.adapters.olmoe.range import CAP,SHAPE,bind,check_fp64,complement
from src.adapters.olmoe.session import Windows,plan_for,protect,module_ids

class Fixture(Windows):
    fixture=True
    def __init__(self,dest):
        self.env=read(os.environ["GPU_RA_MOE_ENV"]);self.root=dest;self.fm=importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
        self.root.mkdir(parents=True,exist_ok=False);self.bridge=Bridge(self.env);self.epoch=1;self.expert=7
        g=torch.Generator().manual_seed(6481)
        self.w=torch.randint(-31,32,SHAPE,dtype=torch.int8,generator=g).to(torch.float16).mul_(1/512)
        self.root_weight=self.w.cuda();self.cpu_weight=self.w[self.expert,:8].numpy().copy()
        digest=hashlib.sha256(self.cpu_weight.tobytes()).hexdigest()
        self.bound=bind(self.root_weight,self.expert,digest,canonical({"fixture":"real_w2","seed":"6481","shape":list(map(str,SHAPE))}))
        self.x=(torch.randn((24,1024),generator=g)*0.17).half().cuda()
        self.weights=torch.softmax(torch.randn((3,8),generator=g),-1).cuda()
        self.active_ids=torch.tensor([[3,7,4,9,15,2,63,60],[12,14,7,33,45,19,21,5],[0,1,2,3,4,5,6,8]],dtype=torch.int32,device="cuda")
        self.ids=self.active_ids;self.out=torch.empty((3,8,2048),dtype=torch.float16,device="cuda");self.merged=torch.empty_like(self.out[:,0,:])
        self.config={"BLOCK_SIZE_M":16,"BLOCK_SIZE_N":32,"BLOCK_SIZE_K":32,"GROUP_SIZE_M":1,"num_warps":4,"num_stages":2}
        self.inputs=[101,103,111];self.hook=Partition(self,self.fm)
        cfg=read(Path(self.env["model_dir"])/"config.json")
        expect((cfg["num_experts"],cfg["num_experts_per_tok"],cfg["intermediate_size"],cfg["hidden_size"])==(64,8,1024,2048),"FIXTURE_SHAPE_MISMATCH")
        write(self.root/"inputs.json",{"seed":6481,"expert":self.expert,"source":digest,"routes":self.ids.cpu().tolist(),
              "activation":self.x.cpu().numpy().tolist(),"coefficient":self.weights.cpu().tolist(),"range":self.bound,"config":self.config})
    def set_routes(self,inactive=False):
        self.ids=torch.where(self.active_ids==self.expert,22,self.active_ids) if inactive else self.active_ids
        self.q=torch.nonzero(self.ids.flatten()==self.expert).flatten().cpu().tolist()
        self.identity={"capability":CAP,"fixture":"olmoe_three_token_w2","range":self.bound["range"],
            "route":canonical(self.ids.cpu().tolist()),"pair":self.env["pair_manifest"]["sha256"],"bridge":self.env["bridge"]["sha256"],
            "triton":self.env["moe_hooks"]["model_executor/layers/fused_moe/fused_moe.py"]["sha256"],"gpu":self.env["gpu"],
            "environment":sha(os.environ["GPU_RA_MOE_ENV"]),"seed":"6481"}
        self.plan=plan_for(self.bridge,self.identity,self.bound,[{"q":self.q,"inputs":self.inputs}])
    def full_math(self):
        x=self.x.cpu().numpy().astype(np.float64);coeff=self.weights.cpu().numpy().ravel().astype(np.float64)
        ids=self.ids.cpu().numpy().ravel();result=self.out.cpu().numpy().reshape(24,2048)
        ratios=[];maxerr=0.;maxulp=0
        for e in np.unique(ids):
            q=np.flatnonzero(ids==e);w=self.w[int(e)].numpy().astype(np.float64)
            ref=(x[q]@w.T)*coeff[q,None];s=(np.abs(x[q])@np.abs(w).T)*np.abs(coeff[q,None])
            checks=check_fp64(result[q],ref,s,2048)
            ratios.append(checks["max_error_over_bound"]);maxerr=max(maxerr,checks["max_error"])
            def ordered(t):
                i=t.astype(np.float16).view(np.int16).astype(np.int32)
                return np.where(i<0,-32768-i,i)
            maxulp=max(maxulp,int(np.abs(ordered(result[q])-ordered(ref)).max(initial=0)))
        return {"elements":result.size,"max_error":maxerr,"max_error_over_bound":max(ratios),"max_ULP_to_rounded_reference":maxulp}
    def native_w2(self):
        sorted_ids,desc,padded=self.fm.moe_align_block_size(self.ids,self.config["BLOCK_SIZE_M"],64,None)
        def body():
            self.hook.invoke(self.x,self.root_weight,self.out,None,None,None,self.weights,sorted_ids,desc,padded,True,1,self.config,
                             tl.float16,False,False,False,False,False)
            self.hook.moe_sum(self.out,self.merged)
        before=self.ids.cpu().numpy().tobytes(),self.weights.cpu().numpy().tobytes()
        self.start_window("prefix")
        self.hook.apply(self.ids,self.weights,body)
        self.end_window("suffix_model")
        for name in ("sampling","tail"):self.start_window(name);self.end_window(name)
        after=self.ids.cpu().numpy().tobytes(),self.weights.cpu().numpy().tobytes()
        expect(before==after,"ROUTE_MUTATED")
    def execute(self,tag,mode,hold=0,negative=None):
        self.kind=mode;self.reqdir=self.root/tag;self.reqdir.mkdir();self.phase={"inputs":self.inputs,"tensors":{}}
        self.serial=self.bridge;self.bridge.open({"mode":mode,"pair":self.env["pair"],"cupti":self.env["cupti"],
            "keep_activities":tag=="sample1","hold_ns":str(hold),"run_id":tag,"trace":str(self.reqdir/"trace"),
            "evidence":str(self.reqdir),"plan":self.plan,"profile":self.plan.get("profile_file","")})
        begin=time.monotonic_ns()
        try:
            self.serial.call("bind",**self.bound);self.serial.call("begin",epoch="1",tokens=list(map(str,self.inputs)))
            if negative:
                parent=self.serial
                wrong=self.ids.clone()
                if negative=="wrong-q":wrong.view(-1)[self.q[0]]=23
                torch.cuda.synchronize()
                class Fault:
                    def call(proxy,op,**args):
                        if op=="project":
                            if negative=="wrong-q":args["ids"]=str(wrong.data_ptr())
                            if negative=="wrong-storage":args["storage"]="bad-storage"
                            if negative=="wrong-generation":args["generation"]="2"
                        return parent.call(op,**args)
                self.serial=Fault()
            self.native_w2();self.serial.call("end");out=self.serial.call("finish")
            hashset={k:v["sha256"] for k,v in self.phase["tensors"].items()}
            out["witness"]=canonical(hashset);out["window_wall_ns"]=str(time.monotonic_ns()-begin)
            out["phase"]=self.phase
            if tag=="warmup":out["full_math"]=self.full_math()
            write(self.reqdir/"result.json",out)
            return out
        finally:self.bridge.close();self.serial=None
    def profile(self,prefix):
        warm=self.execute(prefix+"warmup","native")
        samples=[self.execute(prefix+"sample"+str(i),"calibrate") for i in range(1,4)]
        hashes=module_ids([warm["phase"]])
        expect(all(module_ids([r["phase"]])==hashes and r["witness"]==warm["witness"] for r in samples),"NATIVE_FIXTURE_UNSTABLE")
        path=self.root/(prefix+"profile.json")
        def sample(r):return {k:r[k] for k in ("rows","collector_enabled","witness")}
        self.bridge.offline("profile",identity=self.identity,output=str(path),warmup=sample(warm),samples=list(map(sample,samples)))
        self.plan.update(status="READY",profile_sha256=sha(path),profile_file=str(path))
        write(self.root/(prefix+"plan.json"),self.plan)
        return warm
    def test(self):
        self.set_routes();expect(self.q==[1,10],"FIXTURE_ROUTES")
        warm=self.profile("");observed={}
        for tag,hold in (("base",0),("hold",20000000)):
            r=self.execute(tag,"ptx",hold);out=r["execution"]
            budget=read(self.reqdir/"initialization-budget.json")
            expect(out["initialization_writes"]==budget["initialization_write_parents"]==budget["valid_pages"]==budget["reservation_pages"]=="4"
                   and budget["padding_pages"]=="0","INITIALIZATION_WRITE_COUNT_MISMATCH")
            intervals=[json.loads(line) for line in (self.reqdir/"budget-intervals.jsonl").read_bytes().splitlines()]
            expect([i["refresh_reason"] for i in intervals[:5]]==["initialization_write"]*4+["post_initialization"]
                   and intervals[3]["absolute_limit"]==intervals[4]["absolute_limit"]
                   and all(a["interval_end_executed"]==b["interval_start_executed"] for a,b in zip(intervals,intervals[1:])),
                   "INITIALIZATION_BUDGET_GAP")
            expect(r["witness"]==warm["witness"] and module_ids([r["phase"]])==module_ids([warm["phase"]]),"FIXTURE_PTX_NUMERIC_MISMATCH")
            expect([out["tiles"],out["actual_source_loads"],out["target"]["parent_reads_completed"],out["target"]["ready_reuses"],out["events_complete"]]
                   ==["512","16384","4","508","512"],"FIXTURE_ACCOUNTING_MISMATCH")
            if hold:expect(len(out["holds"])==4 and int(out["event_not_ready"])>=4,"FIXTURE_HOLD_EVIDENCE")
            observed[tag]={k:out[k] for k in ("target","hashes","holds","tiles","events_complete","event_not_ready","actual_source_loads")}
        expect(observed["base"]["target"]==observed["hold"]["target"] and observed["base"]["hashes"]==observed["hold"]["hashes"],"HOLD_CHANGED_TARGET")
        negative={}
        for tag in ("wrong-q","wrong-storage","wrong-generation"):
            try:self.execute(tag,"ptx",negative=tag)
            except ValueError as error:
                fault=read(self.root/tag/"device-fault.json")
                expect(fault["actual_loads"]=="0" and fault["kernel_launches"]==("1" if tag=="wrong-q" else "0") and
                      str(error)==("TILE_PLAN_MISMATCH" if tag=="wrong-q" else "STORAGE_BINDING_MISMATCH"),"WRONG_REJECTION "+str(error))
                negative[tag]={"error":str(error),"fault":fault}
            else:raise ValueError("INVALID_TICKET_ACCEPTED")
        with protect(self):
            for name,view in (("alias",self.root_weight[self.expert,:8,:].view(-1)),("selected",self.root_weight[self.expert,:1,:])):
                try:view.clone()
                except ValueError as e:expect(str(e)=="MISSING_CONSUMER_TICKET","WRONG_REJECTION");negative[name]=str(e)
                else:raise ValueError("UNPERMITTED_ALIAS_READ")
            row=self.root_weight[self.expert,8,:].clone()
        expect(torch.equal(row.cpu(),self.w[self.expert,8,:]),"DISJOINT_READ_REJECTED");negative["row8"]="forwarded"
        d=np.array([self.expert,4]);masked=np.array([-1,4]);w=self.root_weight
        for name,body,head,m,code in (("bad-body",w[:,:2040,:],w[:,:8,:],masked,"BODY_RANGE_OVERLAP"),
                ("bad-head",w[:,8:,:],w[:,:8,:],d,"NATIVE_HEAD_INCLUDES_SELECTED")):
            try:complement(w,body,head,self.out,d,m,self.expert)
            except ValueError as e:expect(str(e)==code,"WRONG_REJECTION");negative[name]=str(e)
            else:raise ValueError("INTERSECTING_COMPLEMENT_ACCEPTED")
        self.set_routes(True);self.profile("inactive-")
        inactive=self.execute("inactive","ptx")
        expect(not self.q and inactive["phase"]["projection"]["consumer"] is None and
               inactive["execution"]["target"]["parent_reads_completed"]==inactive["execution"]["tiles"]=="0","INACTIVE_CONSUMPTION")
        negative["inactive"]={"consumer":None,"cold":"0","tiles":"0"}
        write(self.root/"fixture-verdict.json",{"status":"passed","results":observed,"negatives":negative,"math":warm["full_math"]})
        print("OLMoE short fixture passed")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--native-only",action="store_true")
    args=p.parse_args();fixture=Fixture(args.output.resolve())
    if args.native_only:
        fixture.set_routes();r=fixture.execute("warmup","native")
        write(fixture.root/"math-receipt.json",{"status":"passed","phase":r["phase"],"math":r["full_math"],
            "peak_allocated":torch.cuda.max_memory_allocated(),"peak_reserved":torch.cuda.max_memory_reserved()})
    else:fixture.test()
