"""Check the Windows installation's inherited adapters and rebuilt host interface."""
import argparse
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src/adapters/torch")]
from host import Binding, Session, U, digest, payload
from src.adapters.vllm.common import environment, expect, product, read, sha, write


def host_region(dll):
    expect((C.sizeof(Binding), Binding.storage_id_utf8.offset, Binding.device_base.offset) == (80, 24, 56), "ABI_LAYOUT_MISMATCH")
    cfg = dict(schema="gpu_ra.session_config.v1", abi_version="1", clock="serialized_target_v1",
               access_semantics="region_ready_per_epoch_v1", media_config=str(ROOT/"configs/platform-v1/region.ini"))
    s = Session(dll)
    invalid = dict(cfg, abi_version="9")
    rc = s.api["open"](*payload(invalid), C.byref(s.h))
    expect(rc == 2 and s.snapshot()["error_code"] == "ABI_VERSION_MISMATCH", "ABI_NEGATIVE_MISMATCH")
    s.open(cfg)
    plan = dict(schema="gpu_ra.host_plan.v1", clock=cfg["clock"], epochs="1", rows=[],
                selected=[dict(storage_id="fixture", logical="0", valid_bytes="4096", generation="1")],
                allowed_paths={"cpu.fixture":["fixture"]})
    plan["plan_sha256"] = digest(plan)
    s.call("load_plan", *payload(plan))
    descriptor = Binding(1, C.sizeof(Binding), 1, 1, b"fixture", 7, 0, 1, 0x10000, 4096, 1, 0)
    s.call("bind_storage", C.byref(descriptor))
    s.call("initialize", C.byref(U()))
    s.call("begin_epoch", *payload({"epoch":"1"}))
    ticket = U()
    s.call("before_consumer", *payload(dict(epoch="1", path="cpu.fixture", occurrence="read",
           readiness_kind="REGION_READY", storage_ids=["fixture"])), C.byref(ticket))
    s.call("after_consumer", ticket, *payload(dict(synchronized=True, epoch="1")))
    s.call("end_epoch", 1)
    s.call("finish")
    result = s.snapshot()
    expect(result["parent_reads_completed"] == "1", "HOST_REGION_MISMATCH")
    s.close()
    wall_names=("initialization_ns","finish_ns")
    expect(all(int(result[k])>=0 for k in wall_names), "HOST_TIME_INVALID")
    comparison={k:v for k,v in result.items() if k not in wall_names}
    return dict(library=product(dll), exports=sorted(s.api), result=result, semantic=comparison, bad_version=rc)


def suite(args):
    import json
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    env = environment()
    old = read(args.old_registry)["adapters"]
    active = read(os.environ["GPU_RA_ADAPTERS"])["adapters"]
    inherited = {}
    for name in old.keys() - {"host"}:
        expect(old[name] == active[name], "LEGACY_ROUTE_CHANGED_" + name)
        verified = [p for p in old[name]["products"] if sha(p["path"]) == p["sha256"]]
        expect(len(verified) == len(old[name]["products"]), "LEGACY_PRODUCT_CHANGED_" + name)
        inherited[name] = verified
    host = {k:host_region(Path(v).with_name("gpu-ra-host.dll")) for k,v in
            (("installed",old["host"]["binary"]),("candidate",env["host_cli"]["path"]))}
    expect(host["installed"]["semantic"] == host["candidate"]["semantic"] and
           host["installed"]["exports"] == host["candidate"]["exports"], "HOST_ABI_DRIFT")
    def probe(tag, adapter, action, *extra, rc=0):
        cmd = [old[adapter]["binary"],"contract-test",action,str(ROOT/"tests/platform/cases-v2.json"),
               str(ROOT/"configs/platform-v1/ptx.json"),env["cupti"]["path"],str(dest/tag),*map(str,extra)]
        p = subprocess.run(cmd, capture_output=True, encoding="utf-8")
        (dest/(tag+".log")).write_text(p.stdout+p.stderr, encoding="utf-8")
        expect(p.returncode == rc, "LEGACY_FIXTURE_" + tag + ": " + p.stderr[-550:])
        return json.loads(p.stdout) if not rc else read(dest/tag/"fault.json")
    probe("pending","ptx","tile-plan")
    probe("profile","ptx-native","tile-calibrate",dest/"pending/plan.json")
    table = dest/"profile/compute-profile.json"
    probe("ready","ptx","tile-plan",table)
    plan = dest/"ready/plan.json"
    base = probe("base","ptx","tile-run",plan,table,"0")
    hold = probe("hold","ptx","tile-run",plan,table,"20000000")
    bad = probe("wrong-index","ptx","tile-fault",plan,table,"changed_index_escapes_selected_range",rc=8)
    expect(base["status"] == hold["status"] == "passed" and base["target"] == hold["target"] and
           base["witness_sha256"] == hold["witness_sha256"] and base["semantic_sha256"] == hold["semantic_sha256"] and
           int(hold["event_not_ready"]) == 2 and bad["actual_loads"] == "0" and bad["device_fault"] == "1", "LEGACY_TILE_MISMATCH")
    linux = ROOT/"reports/platform-vllm-001/case-matrix.json"
    frozen = read(linux)
    f1 = frozen["matrix"]["VLLM-C11"]["checks"]["C11-abi"]
    expect(f1["status"] == "passed", "HISTORICAL_F1_IDENTITY_MISSING")
    prior = []
    for rid in ("win-p1-release-001","win-p2-release-001"):
        p = ROOT/("reports/v1-platform-v2-win-subset-001/"+rid+".json")
        r = read(p)
        expect(r["verdict"] == "passed" and sha(ROOT/r["manifest"]) == r["manifest_sha256"], "HISTORICAL_RECEIPT_MISMATCH")
        prior.append(dict(report=product(p), code_commit=r["code_commit"], manifest=r["manifest_sha256"]))
    unchanged = ["include/gpu_ra/platform_c.h","src/ffi","src/adapters/torch","src/core","src/ptx","src/profiling",
                 "scripts/gpu-ra.ps1","reproduction/experiment.py","tests/platform/cases-v2.json"]
    delta = subprocess.check_output(["git","-C",str(ROOT),"diff","--name-only",args.baseline,"HEAD","--",*unchanged],text=True)
    expect(not delta.strip(), "INHERITED_SOURCE_CHANGED")
    result = dict(status="passed", baseline=args.baseline, unchanged=unchanged, inherited=inherited, host=host,
                  legacy=dict(base=base,hold=hold,wrong_index=bad), windows_history=prior,
                  f1_history=dict(endpoint="Linux SM89", report=frozen["report_commit"], science=frozen["scientific_commit"],
                                  run=frozen["runs"]["legacy"]["id"], matrix=product(linux), binding=f1["observation"]))
    write(dest/"regression-check.json",result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output","old-registry"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--baseline",required=True)
    suite(p.parse_args())
