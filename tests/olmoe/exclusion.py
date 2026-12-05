"""Classify the actual Triton global loads and the expert==-1 return branch on SM89."""
import argparse
import ast
import re
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from src.adapters.vllm.common import expect,read,sha,write

REG=re.compile(r"%[A-Za-z]+\d+")
LABEL=r"[$A-Za-z_][\w$]*"
def ptx_exclusion(path,upstream):
    source=upstream.read_text().splitlines()
    roles={};patterns={"a":0,"b":1,"moe_weight":3,"offs_token":4,"off_experts":5,"num_tokens_post_padded":6}
    start=next(i for i,s in enumerate(source) if s.startswith("def fused_moe_kernel("))
    stop=next(i for i in range(start+1,len(source)) if source[i].startswith("def "))
    for node in ast.walk(ast.parse("\n".join(source))):
        if isinstance(node,ast.Assign) and start<node.lineno<=stop and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in patterns and any(isinstance(c,ast.Call) and ast.unparse(c.func)=="tl.load" for c in ast.walk(node.value)):
                for i in range(node.lineno,node.end_lineno+1):roles[i]=patterns[name]
    expect(set(roles.values())==set(patterns.values()),"TRITON_SOURCE_UNCLASSIFIED")
    kernel="\n".join(source[start:stop])
    expect("if off_experts == -1:" in kernel and " % N" in kernel and "off_experts * stride_be" in kernel and
           "offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn" in kernel,"TRITON_ADDRESS_FORM_GAP")
    raw=path.read_text().splitlines();where=0;lineinfo=[];labels={};ops=[];origins={};loads=[];branch_pred=None;branch_at=None;eq_comparison=False
    def roots(text):
        return set().union(*(origins.get(x,set()) for x in REG.findall(text)))
    for n,rawline in enumerate(raw,1):
        line=rawline.split("//",1)[0].strip()
        loc=re.match(r"\.loc\s+(\d+)\s+(\d+)",line)
        if loc:where=int(loc[2]) if loc[1]=="1" else 0;continue
        if line.endswith(":") and re.fullmatch(LABEL,line[:-1]):labels[line[:-1]]=len(ops);continue
        if not line.endswith(";") or line.startswith((".","//")):continue
        ins=re.fullmatch(r"(?:(@!?%p\d+)\s+)?([\w.]+)\s*(.*);",line)
        if not ins:continue
        predicate,op,args=ins.groups();ops.append((predicate,op,args));lineinfo.append(n)
        argregs=REG.findall(args)
        if op.startswith("ld.param") and argregs:
            spec=re.search(r"_param_(\d+)",args)
            origins[argregs[0]]={int(spec[1])} if spec and int(spec[1])<7 else set()
            continue
        is_read=op.startswith("ld.") and "global" in op or op.startswith("cp.async") and "global" in op
        if is_read:
            addresses=re.findall(r"\[([^\]]+)\]",args)
            addressed=roots(addresses[-1])
            expect(where in roles and addressed=={roles[where]},"UNCLASSIFIED_GLOBAL_READ "+str((n,op,where,sorted(addressed))))
            width=None
            if op.startswith("cp.async"):
                width=int(args[args.rfind("]")+1:].strip().strip(",").split(",")[0],0)
            else:
                typ=re.search(r"\.(?:v(\d+)\.)?[busf](\d+)$",op)
                expect(typ,"UNSUPPORTED_GLOBAL_READ_WIDTH "+op)
                width=int(typ[1] or 1)*int(typ[2])//8
            loads.append({"ptx_line":n,"instruction":len(ops)-1,"source_line":where,"parameter":roles[where],"width":width,"op":op})
            if op.startswith("ld."):
                for dest in REG.findall(args.split("[",1)[0]):origins[dest]=set()
            continue
        if "global" in op and op.startswith(("atom.","red.","prefetch","st.")):
            adr=re.search(r"\[([^\]]+)\]",args)
            expect(adr and 1 not in roots(adr[1]),"UNAUTHORIZED_WEIGHT_ACCESS")
        cmp=re.match(r"(%p\d+),\s*%r\d+,\s*-1$",args)
        if cmp and op in ("setp.eq.b32","setp.ne.b32","setp.eq.s32","setp.ne.s32") and where and "off_experts == -1" in source[where-1]:
            branch_pred=cmp[1];eq_comparison=".eq." in op
        if op.startswith("bra") and predicate and predicate.lstrip("@!")==branch_pred and branch_at is None:branch_at=len(ops)-1
        if argregs and not op.startswith(("st.","bra","bar.","ret","cp.","atom.","red.")) and "," in args:
            first,rest=args.split(",",1)
            if REG.fullmatch(first.strip()):origins[first.strip()]=roots(rest)
        if op=="ret" and n+1<len(raw) and raw[n].strip()=="}":break
    bl={r["instruction"] for r in loads if r["parameter"]==1}
    expect(bl and branch_at is not None and all(1024 % (r["width"]//2)==0 and r["width"]<=16 for r in loads if r["parameter"]==1),"B_LOAD_OR_EARLY_RETURN_GAP")
    pred,_,label=ops[branch_at];taken_if_minus_one=eq_comparison!=("!" in pred)
    begin=labels[label.strip()] if taken_if_minus_one else branch_at+1
    def visit(i):
        visited=set();todo=[i]
        while todo:
            j=todo.pop()
            if j in visited:continue
            expect(j<len(ops),"PTX_CONTROL_FLOW_GAP");visited.add(j);cond,op,args=ops[j]
            if op=="ret":continue
            if op.startswith("bra"):
                expect(args.strip() in labels,"UNKNOWN_PTX_BRANCH")
                todo.append(labels[args.strip()])
                if not cond:continue
            todo.append(j+1)
        return visited
    skipped=visit(begin)
    expect(not skipped.intersection(bl) and any(ops[i][1]=="ret" for i in skipped),"MASKED_EXPERT_REACHES_B")
    other=branch_at+1 if taken_if_minus_one else labels[label.strip()]
    expect(bl.issubset(visit(other)),"UNACCOUNTED_B_LOAD_BRANCH")
    return {"ptx_sha256":sha(path),"source_sha256":sha(upstream),"classified_global_reads":loads,"masked_branch_ptx_line":lineinfo[branch_at],
            "masked_expert_b_loads":0,"B_vector_bytes":sorted({r["width"] for r in loads if r["parameter"]==1})}

def review(req,phases,source):
    result=[]
    for ph in phases:
        d=ph["dispatch"];root=int(d["root"]);e=d["expert"]
        expect(int(d["body"])==root+16384 and int(d["head"])==root and d["body_shape"]==[64,2040,1024] and
               d["head_shape"]==[64,8,1024] and d["weight_stride"]==[2097152,1024,1] and d["cache_stride"]==[16384,2048,1],
               "NATIVE_W2_ADDRESS_MISMATCH")
        expect(d["head_descriptor"]==[-1 if v==e else v for v in d["descriptor"]] and e not in d["head_descriptor"],"HEAD_INCLUDES_EXPERT")
        mods={}
        for name in ("body","head"):
            obj=d["modules"][name]
            for ext,digest in obj["products"].items():
                expect(sha(req/"triton"/(digest+"."+ext))==digest,"TRITON_PRODUCT_MISMATCH")
            ptx=req/"triton"/(obj["products"]["ptx"]+".ptx");ir=(req/"triton"/(obj["products"]["ttir"]+".ttir")).read_text()
            expect("tt.dot" in ir and "xf32>" in ir and "tt.load %b_ptrs" in ir and "arith.remsi" in ir and
                   "tt.return" in ir and "arith.cmpi eq" in ir and "mma.sync" in ptx.read_text(),"TRITON_LOWERING_GAP")
            mods[name]=ptx_exclusion(ptx,source)|{"loaded_function":obj["cuda_function"],"cubin":obj["products"]["cubin"]}
        result.append({"epoch":ph.get("epoch","1"),"expert":e,"q":ph["q"],"modules":mods})
    return result

if __name__=="__main__":
    import os
    p=argparse.ArgumentParser();p.add_argument("--request",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    source=Path(read(os.environ["GPU_RA_MOE_ENV"])["moe_hooks"]["model_executor/layers/fused_moe/fused_moe.py"]["path"])
    phases=read(a.request/"witness.json")["phases"] if (a.request/"witness.json").exists() else [read(a.request/"result.json")["phase"]]
    write(a.output/"native-exclusion-proof.json",{"status":"passed","phases":review(a.request,phases,source)})
