"""Run the frozen host ABI and independent media replay fixtures through installed products."""
import argparse
import ctypes as C
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src/adapters/torch'))
from host import Binding, Session, U, canonical, digest, payload


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def cli(tool, args, rc=0):
    p = subprocess.run([str(tool), *map(str,args)], capture_output=True, encoding='utf-8')
    if p.returncode != rc:
        raise RuntimeError(f"{tool.name} {args} returned {p.returncode}, expected {rc}: {p.stderr[-500:]}")
    return json.loads(p.stdout if not rc else p.stderr)


def abi(directory, build, cases):
    path = directory/'fixture path'/'含空格目录'
    path.mkdir(parents=True)
    config = path/'输入.ini'
    shutil.copyfile(ROOT/'configs/platform-v1/region.ini', config)
    lib = build/'host/bin/libgpu-ra-host.so'
    collector = build/'host/bin/libgpu-ra-activity.so'
    products = {}
    for product in (lib,collector):
        dependencies = subprocess.check_output(['ldd',product],text=True)
        if any(name in dependencies for name in ('libcudart','libtorch','libllama','libggml','libcuda.so')):
            raise RuntimeError(dependencies)
        exports = subprocess.check_output(['nm','-D','--defined-only',product],text=True)
        products[product.name] = {'actual_path':str(product.resolve()), 'sha256':sha(product),
                                  'dependencies':dependencies.splitlines(),
                                  'c_exports':sorted(row.split()[-1] for row in exports.splitlines() if row.split()[-1].startswith('gpu_ra_'))}
    if (C.sizeof(Binding), Binding.storage_id_utf8.offset, Binding.device_base.offset) != (80,24,56):
        raise ValueError('ABI_STRUCT_SIZE')
    cfg = {'schema':'gpu_ra.session_config.v1','abi_version':'1','clock':'serialized_target_v1',
           'access_semantics':'region_ready_per_epoch_v1','media_config':str(config)}
    errors={}
    for variant in cases['fixtures']['ABI_V1']['negative']:
        name=variant['id']
        s=Session(lib)
        descriptor=Binding(2 if name=='abi_version_mismatch' else 1,79 if name=='abi_struct_too_small' else 80)
        s.open(cfg)
        rc=s.api['bind_storage'](s.h,C.byref(descriptor))
        error=s.snapshot()
        expected=variant['expected']
        assert (rc,error['error_code'],error['error_category'])==(int(expected['exit_code']),expected['error_code'],expected['error_category'])
        n=U()
        assert s.api['read_result'](s.h,None,0,C.byref(n))==0
        small=C.create_string_buffer(1)
        assert s.api['read_result'](s.h,small,1,C.byref(n))==100 and s.snapshot()==error
        errors[name]=error
        s.close();s.close()
    s=Session(lib);bad=dict(cfg,abi_version='9')
    assert s.api['open'](*payload(bad),C.byref(s.h))==2 and not s.h.value and s.snapshot()['error_code']=='ABI_VERSION_MISMATCH'
    s.open(cfg)
    plan={'schema':'gpu_ra.host_plan.v1','clock':cfg['clock'],'epochs':'1','rows':[],
          'selected':[{'storage_id':'fixture','logical':'0','valid_bytes':'4096','generation':'1'}],
          'allowed_paths':{'cpu.fixture':['fixture']}}
    plan['plan_sha256']=digest(plan);s.call('load_plan',*payload(plan))
    d=Binding(1,C.sizeof(Binding),1,1,b'fixture',7,0,1,0x10000,4096,1,0)
    s.call('bind_storage',C.byref(d));origin=U();s.call('initialize',C.byref(origin))
    s.call('begin_epoch',*payload({'epoch':'1'}));ticket=U()
    s.call('before_consumer',*payload({'epoch':'1','path':'cpu.fixture','occurrence':'read','readiness_kind':'REGION_READY','storage_ids':['fixture']}),C.byref(ticket))
    s.call('after_consumer',ticket,*payload({'synchronized':True,'epoch':'1'}));s.call('end_epoch',1);s.call('finish')
    result=s.snapshot();assert result==s.snapshot() and result['parent_reads_completed']=='1';s.close()
    tile_cpu=directory/'tile-coordinator-reference'
    media=ROOT/'configs/platform-v1/ptx.json'
    tool=build/'host/bin/gpu-ra-host-cli'
    direct=cli(tool,['tile-evidence-fixture',media,tile_cpu])
    h=read(tile_cpu/'header.json')
    tile_plan={'schema':'gpu_ra.host_plan.v1','source_site':h['source_site'],'clock':h['clock'],'epochs':'2','tile_plan':h['tile_plan'],
            'selected':[{'storage_id':h['storage'],'logical':h['logical'],'valid_bytes':h['valid'],'generation':'1'}],
            'allowed_paths':{'fixture.getrows':[h['storage']]},
            'rows':[{'boundary':r['boundary'],'duration_ps':r['cost_ps'],'tile':True,'activity_present':True,'path':'fixture.getrows'} for r in h['costs']]}
    tile_plan['plan_sha256']=digest(tile_plan)
    s.open(dict(cfg,clock=h['clock'],access_semantics='page_first_touch_per_epoch_v1',media_config=str(media)))
    s.call('load_plan',*payload(tile_plan));binding=Binding(1,80,1,1,b'embedding',9,0,1,0x20000,8192,1,0)
    s.call('bind_storage',C.byref(binding));s.call('initialize',C.byref(origin))
    for phase in h['tile_plan']:
        e=phase['epoch'];s.call('begin_epoch',*payload({'epoch':e}));parent=U()
        s.call('before_consumer',*payload({'epoch':e,'path':'fixture.getrows','occurrence':'getrows/'+e,'storage_ids':['embedding'],'readiness_kind':'PAGE_GATE_ARMED'}),C.byref(parent))
        ready=set()
        for t in phase['tiles']:
            ticket=U();s.call('before_tile',parent,*payload(dict(t,storage='embedding')),C.byref(ticket))
            common={'epoch':e,'page':t['page'],'generation':t['generation'],'source_site':h['source_site']}
            if t['page'] not in ready:
                s.call('observe_tile',ticket,*payload(dict(common,event='device_trigger',device_request_observed=True)))
                s.call('observe_tile',ticket,*payload(dict(common,event='ready_published',system_release_performed=True)));ready.add(t['page'])
            else:
                s.call('observe_tile',ticket,*payload(dict(common,event='host_launch_returned',success=True)))
            s.call('after_tile',ticket,*payload({'synchronized':True,'fault':'0','actual_source_loads':t['n']}))
        s.call('after_consumer',parent,*payload({'epoch':e,'synchronized':True}));s.call('end_epoch',int(e))
    s.call('finish');tile_result=s.snapshot();s.close()
    assert tile_result['hashes']==direct['hashes'] and tile_result['target_gpu_media_time_ps']==direct['target']['elapsed_ps']
    expected_symbols=len(s.api)
    assert len(products[lib.name]['c_exports'])>=expected_symbols and len(products[collector.name]['c_exports'])==6
    return {'status':'passed','size':80,'offsets':[24,56],'utf8_path':str(config),'products':products,
            'negatives':errors,'coordinator_result':result,'cpu_tile_transport_fixture':tile_result,'buffer_too_small':100}


def mutate(source, destination, variant):
    destination.mkdir()
    h=read(source/'header.json');footer=read(source/'footer.json')
    events=[json.loads(line) for chunk in footer['chunks'] for line in (source/chunk['file']).read_text(encoding='utf-8').splitlines()]
    def index(kind):
        return next(i for i,event in enumerate(events) if event['event']==kind)
    def event(kind):
        return events[index(kind)]
    if variant=='missing_footer':
        write(destination/'header.json',h);return
    if variant in ('alter_completion_1ns','changed_completion_1ns'):
        c=event('READ_COMPLETED');c['completed_ps']=str(int(c['completed_ps'])+1000)
    elif variant=='duplicate_completion':
        i=index('READ_COMPLETED');events.insert(i+1,dict(events[i]))
    elif variant=='missing_completion':
        events.pop(index('READ_COMPLETED'))
    elif variant=='unknown_schema':
        h['schema']='gpu_ra.trace.unknown'
    elif variant=='unknown_vocabulary':
        h['event_vocabulary_id']='unregistered_events'
    elif variant=='truncated_record_budget':
        footer['complete']=False
    elif variant=='changed_arrival_1ns':
        c=event('READ_SUBMITTED');c['offered_ps']=str(int(c['offered_ps'])+1000)
    elif variant=='missing_tile_cost':
        h['costs'].pop(next(i for i,r in enumerate(h['costs']) if r['tile']))
    elif variant=='wrong_page_reuse':
        c=next(r for r in events if r['event']=='READY_DEPENDENCY' and r['dependency_kind']=='same_epoch_reuse');c['dependency']+='/foreign'
    elif variant=='missing_first_touch_parent':
        events.pop(index('READ_SUBMITTED'))
    elif variant.startswith('alias-'):
        event('TILE_ARMED')['event']=variant.removeprefix('alias-')
    else:
        raise ValueError(variant)
    for i,e in enumerate(events):
        e['event_seq']=str(i)
    data=''.join(canonical(e)+'\n' for e in events).encode()
    chunk=destination/'events-0.jsonl';chunk.write_bytes(data)
    footer.update(header_sha256=digest(h),chunks=[{'file':chunk.name,'first_seq':'0','last_seq':str(len(events)-1),
        'sha256':hashlib.sha256(data).hexdigest(),'count':str(len(events))}],payload_bytes=str(len(data)))
    write(destination/'header.json',h);write(destination/'footer.json',footer)


def evidence(directory,build,cases):
    tool=build/'host/bin/gpu-ra-host-cli'
    report={}
    for suite,fixture,config in [('EVIDENCE_V1','region','region.ini'),('PTX_TARGET_EVIDENCE_V1','tile','ptx.json')]:
        source=directory/fixture
        original=cli(tool,[fixture+'-evidence-fixture',ROOT/'configs/platform-v1'/config,source])
        positive=cli(tool,['replay','--trace',source])
        assert positive['target_valid'] and original['hashes']==positive['hashes']
        negatives={}
        variants=[(v['id'],v['expected']['error_code'],int(v['expected']['exit_code'])) for v in cases['fixtures'][suite]['negative_variants']]
        if fixture=='tile':
            variants.extend(('alias-'+s,'UNKNOWN_TRACE_EVENT',2) for s in cases['trace_event_contract']['rejected_legacy_aliases']['names'])
            variants.append(('unknown_vocabulary','UNKNOWN_EVENT_VOCABULARY',2))
            names={json.loads(line)['event'] for c in read(source/'footer.json')['chunks'] for line in (source/c['file']).read_text().splitlines()}
            assert names==set(cases['trace_event_contract']['canonical_events'])
        for variant,code,rc in variants:
            bad=directory/(fixture+'-'+variant);mutate(source,bad,variant)
            result=cli(tool,['replay','--trace',bad],rc)
            assert result['error_code']==code and not result['replay_complete'] and result['target_gpu_media_time_ps'] is None, (variant,result)
            negatives[variant]=result
        report[suite]={'positive':positive,'negatives':negatives}
    return {'status':'passed','suites':report}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('suite',choices=['abi','evidence'])
    for key in ['build','catalog','output']:parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    result={'abi':abi,'evidence':evidence}[args.suite](args.output,args.build,read(args.catalog))
    write(args.output/'host-contract.json',result);print(json.dumps(result))
