#include "gpu_ra/cuda_bridge_c.h"
#include "activity.hpp"
#include "calibration.hpp"
#include "tile_owner.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
extern "C" {
#include <hash/sha256/sha256.h>
}
#include <array>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <thread>

namespace c = gpu_ra::core;
namespace pr = gpu_ra::profiling;
namespace fs = std::filesystem;
using J=c::Json;
using U=c::U64;
namespace {
constexpr const char* capability="vllm.embedding_f16_i64_serial_tile.v1";
constexpr U source_site=4*32768;
thread_local std::string response;
void require(bool cond,const char* why,int category=3){if(!cond)c::fail(why,category);}
void cuda_ok(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void driver_ok(CUresult e){if(e!=CUDA_SUCCESS){const char* s=nullptr;cuGetErrorString(e,&s);throw std::runtime_error(s?s:"CUDA driver error");}}
template<class T>void version(const T* v){require(v && v->abi_version==1 && v->struct_size==sizeof(T),"ABI_MISMATCH",2);}
template<class Fn>int protect(const char** out,Fn&& action){
    if(!out)return 2;
    int status=0;
    try{response=action().dump();}
    catch(const c::Error& e){status=e.exit_code;response=J{{"error",e.code},{"category",e.category}}.dump();}
    catch(const std::exception& e){status=6;response=J{{"error",e.what()}}.dump();}
    *out=response.c_str();return status;
}
std::string digest(const fs::path& p){
    std::ifstream in(p,std::ios::binary);require(bool(in),"MODULE_IDENTITY_MISMATCH",5);
    sha256_t h{};sha256_init(&h);std::array<unsigned char,65536> buf{};
    while(in){in.read(reinterpret_cast<char*>(buf.data()),buf.size());if(in.gcount())sha256_update(&h,buf.data(),in.gcount());}
    require(in.eof()&&!in.bad(),"MODULE_IDENTITY_MISMATCH",5);
    unsigned char bytes[32];sha256_final(&h,bytes);std::ostringstream out;
    for(auto b:bytes)out<<std::hex<<std::setw(2)<<std::setfill('0')<<int(b);
    return out.str();
}
std::vector<U> numbers(const J& a){std::vector<U> v;for(auto& x:a)v.push_back(c::number(x));return v;}
J read(const fs::path& p){std::ifstream f(p);require(bool(f),"MISSING_ARTIFACT",5);return J::parse(f);}
J tile_json(const c::Tile& t){
    return {{"id",t.id},{"t",std::to_string(t.token)},{"c",std::to_string(t.first)},{"n",std::to_string(t.lanes)},
            {"offset",std::to_string(t.offset)},{"page",std::to_string(t.page)},{"generation",std::to_string(t.generation)}};
}
std::vector<c::Tile> tiles(const std::string& epoch,const std::string& storage,U columns,U valid,U generation,const J& ids){
    auto ts=c::embedding_tiles(storage,columns,c::multiply(columns,2),valid,generation,numbers(ids));
    for(auto& t:ts)t.id=epoch+"/"+t.id;
    return ts;
}
struct Module {
    using Setter=cudaError_t(*)(void*);
    using Launch=cudaError_t(*)(const void*,const void*,void*,U,U,U,unsigned,cudaStream_t);
    Setter setter=nullptr;Launch launch=nullptr;J proof;
#ifdef _WIN32
    HMODULE handle=nullptr;
    ~Module(){if(handle) FreeLibrary(handle);}
    FARPROC symbol(const char* name) const {return GetProcAddress(handle,name);}
#else
    void* handle=nullptr;
    ~Module(){if(handle)dlclose(handle);}
    void* symbol(const char* name) const {return dlsym(handle,name);}
#endif
    void open(const J& product){
        fs::path p=fs::canonical(fs::u8path(product.at("path").get<std::string>()));
        require(digest(p)==product.at("sha256"),"MODULE_IDENTITY_MISMATCH",5);
#ifdef _WIN32
        handle=LoadLibraryExW(p.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        require(handle!=nullptr,"MODULE_LOAD_FAILED",5);
#else
        handle=dlopen(p.c_str(),RTLD_NOW|RTLD_LOCAL);if(!handle)throw std::runtime_error(dlerror());
#endif
        setter=reinterpret_cast<Setter>(symbol("vllm_set_tile_gate"));
        launch=reinterpret_cast<Launch>(symbol("vllm_launch_tile"));
        auto get=reinterpret_cast<const void*(*)()>(symbol("vllm_embedding_function"));
        require(setter&&launch&&get,"MODULE_ENTRY_MISMATCH",5);
        auto fun=get();
        cudaFuncAttributes attr{};
#ifdef _WIN32
        HMODULE mapped=nullptr;
        require(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(fun),&mapped) && mapped==handle,"MODULE_ENTRY_MISMATCH",5);
        std::wstring filename(32768,L'\0');
        auto chars=GetModuleFileNameW(mapped,filename.data(),static_cast<DWORD>(filename.size()));
        require(chars && chars<filename.size() && fs::equivalent(fs::path(filename.substr(0,chars)),p),"MODULE_ENTRY_MISMATCH",5);
        // CUDA host stubs are registered with their module's runtime instance.
        auto attributes=reinterpret_cast<cudaError_t(*)(cudaFuncAttributes*)>(symbol("vllm_embedding_attributes"));
        require(attributes!=nullptr,"MODULE_ENTRY_MISMATCH",5);
        cuda_ok(attributes(&attr));
        constexpr int required_sm=120;
#else
        Dl_info mapping{};require(dladdr(fun,&mapping)&&fs::equivalent(mapping.dli_fname,p),"MODULE_ENTRY_MISMATCH",5);
        cuda_ok(cudaFuncGetAttributes(&attr,fun));
        constexpr int required_sm=89;
#endif
        require(attr.binaryVersion==required_sm,"MODULE_ARCH_MISMATCH",5);
        proof={{"path",p.u8string()},{"sha256",product.at("sha256")},{"kernel","vllm_embedding_f16_i64"},
               {"function",std::to_string(reinterpret_cast<uintptr_t>(fun))},{"binary_sm",std::to_string(attr.binaryVersion)}};
    }
};
struct Session {
    const std::thread::id thread=std::this_thread::get_id();
    std::string mode,storage,epoch,open_window,consumer;
    U base=0,valid=0,columns=0,generation=0,logical=0,launches=0;
    int device=-1;CUcontext ctx=nullptr;
    J config,rows=J::array(),details=J::array(),phases=J::array(),before,phase_ids;
    bool active=false,embedded=false,failed=false,closed=false;
    Module module;
    std::unique_ptr<pr::Collector> collector;
    std::unique_ptr<gpu_ra::TileOwner> owner;
    explicit Session(J options):mode(options.at("mode")),config(std::move(options)){
        require(mode=="native"||mode=="calibrate"||mode=="ptx","INVALID_MODE",2);
        cuda_ok(cudaGetDevice(&device));driver_ok(cuCtxGetCurrent(&ctx));require(device==0&&ctx,"CUDA_CONTEXT_MISMATCH");
        auto& pair=config.at("pair");
        require(pair.at("capability")==capability && c::number(pair.at("site").at("source_site"))==source_site,"CAPABILITY_MISMATCH");
        module.open(pair.at("modules").at(mode=="ptx"?"ptx":"native").at("module"));
        if(mode=="calibrate"){
            auto& spec=config.at("cupti");collector=std::make_unique<pr::Collector>(spec.at("path").get<std::string>(),
                spec.at("sha256"),pr::header_api(),device,ctx);
            collector->enable_details(config.value("keep_activities",false));
        }
    }
    void on_thread() const {
        require(thread==std::this_thread::get_id()&&!failed&&!closed,"SESSION_LIFECYCLE_MISMATCH",8);
        CUcontext current=nullptr;driver_ok(cuCtxGetCurrent(&current));require(ctx==current,"CUDA_CONTEXT_MISMATCH");
    }
    void allocation(U ptr,U size) const {
        CUcontext alloc_ctx=nullptr;driver_ok(cuPointerGetAttribute(&alloc_ctx,CU_POINTER_ATTRIBUTE_CONTEXT,ptr));
        require(alloc_ctx==ctx,"CUDA_CONTEXT_MISMATCH");
        CUdeviceptr start=0;size_t extent=0;driver_ok(cuMemGetAddressRange(&start,&extent,ptr));
        require(start<=ptr && c::add(ptr,size)<=c::add(start,extent),"DEVICE_RANGE_MISMATCH");
    }
    void bind(const J& b){
        require(!base,"DUPLICATE_BINDING");base=c::number(b.at("base"));valid=c::number(b.at("valid"));
        columns=c::number(b.at("columns"));generation=c::number(b.at("generation"));logical=c::number(b.at("logical"));
        storage=b.at("storage");require(valid && columns && valid%(2*columns)==0 && generation,"INVALID_BINDING");allocation(base,valid);
        if(mode!="ptx")return;
        const auto& plan=config.at("plan");require(plan.at("status")=="READY"&&plan.at("framework")=="vllm"&&
            plan.at("capability")==capability&&plan.at("storage")==storage&&c::number(plan.at("valid"))==valid&&
            c::number(plan.at("logical"))==logical&&c::number(plan.at("generation"))==generation,"PLAN_IDENTITY_MISMATCH",5);
        fs::path table=config.at("profile").get<std::string>();require(digest(table)==plan.at("profile_sha256"),"PROFILE_IDENTITY_MISMATCH",5);
        auto profile=pr::acquire_profile(plan.at("identity"),table,{},{});const auto& prs=profile.at("rows");
        std::set<std::string> tile_set;
        for(auto& ph:plan.at("tile_plan")){
            auto expected=tiles(ph.at("epoch"),storage,columns,valid,generation,ph.at("tokens"));J list=J::array();
            for(const auto& t:expected){require(tile_set.insert(t.id).second,"TILE_PLAN_MISMATCH",8);list.push_back(tile_json(t));}
            require(list==ph.at("tiles")&&ph.at("storage")==storage,"TILE_PLAN_MISMATCH",8);
        }
        require(prs.size()==plan.at("boundaries").size(),"PROFILE_BOUNDARY_MISMATCH",8);
        std::vector<c::CostRow> costs;
        std::set<std::string> used;
        for(size_t i=0;i<prs.size();++i){
            const auto& r=prs.at(i);std::string id=r.at("boundary");
            require(plan.at("boundaries").at(i)==id && used.insert(id).second,"PROFILE_BOUNDARY_MISMATCH",8);
            bool tile=tile_set.erase(id)>0;require(!tile||r.at("path")==capability,"PROFILE_BOUNDARY_MISMATCH",8);
            costs.push_back({id,c::number(r.at("duration_ps")),tile});
        }
        require(tile_set.empty(),"PROFILE_BOUNDARY_MISMATCH",8);
        auto& media=plan.at("media");page_service::PlatformConfig cfg{unsigned(c::number(media.at("pages_per_block"))),
            unsigned(c::number(media.at("blocks_per_bank"))),c::number(media.at("max_events_per_batch"))};
        c::TraceOptions tr;tr.directory=config.at("trace").get<std::string>();tr.run=config.at("run_id");
        tr.header={{"tile_plan",plan.at("tile_plan")},{"execution_identity",plan.at("identity")},{"framework","vllm"},
                   {"capability",capability},{"plan_sha256",c::hash(plan)},{"profile_sha256",plan.at("profile_sha256")}};
        owner=std::make_unique<gpu_ra::TileOwner>(gpu_ra::TileDeviceBinding{device,ctx,[this](void* gate){cuda_ok(module.setter(gate));}},
            reinterpret_cast<void*>(base),valid,logical,storage,cfg,std::move(costs),source_site,c::number(config.at("hold_ns")),
            true,config.at("evidence").get<std::string>(),std::move(tr));
    }
    void begin_window(const std::string& id){
        require(active && open_window.empty(),"PROFILE_WINDOW_OVERLAP",8);open_window=id;if(collector)collector->begin();
    }
    void end_window(const std::string& id,bool tile=false){
        require(active && id==open_window,"PROFILE_BOUNDARY_MISMATCH",8);open_window.clear();
        const auto a=collector?collector->end_after_framework_sync():pr::ActivityWindow{};
        if(collector&&tile)require(a.count==1&&a.kernels==1&&a.union_ps>0,"PROFILE_INVALID_INTERVAL",6);
        if(!owner){
            J row={{"boundary",id},{"path",tile?capability:"vllm.worker."+id.substr(id.find('/')+1)},
                   {"records",std::to_string(a.count)},{"duration_ps",std::to_string(a.union_ps)}};
            if(collector)row["gpu_path_sha256"]=a.path_sha256;
            rows.push_back(std::move(row));
        }else if(!tile)owner->compute(id);
        if(collector&&config.value("keep_activities",false))for(auto& d:collector->details()){
            details.push_back({{"boundary",id},{"correlation",std::to_string(d.correlation)},{"device",std::to_string(d.device)},
                {"context",std::to_string(d.context)},{"stream",std::to_string(d.stream)},{"kind",d.kind},{"kernel",d.name},
                {"grid",{d.grid[0],d.grid[1],d.grid[2]}},{"block",{d.block[0],d.block[1],d.block[2]}},
                {"start_ns",std::to_string(d.start_ns)},{"end_ns",std::to_string(d.end_ns)}});
        }
    }
    J command(const J& x){
        on_thread();std::string op=x.at("op");
        if(op=="bind"){bind(x);return module.proof;}
        if(op=="begin"){
            require(base&&!active,"EPOCH_BOUNDARY_MISMATCH",8);epoch=x.at("epoch");phase_ids=x.at("tokens");
            require(c::number(x.at("epoch"))==phases.size()+1,"EPOCH_BOUNDARY_MISMATCH",8);
            if(owner){const auto& ph=config.at("plan").at("tile_plan").at(phases.size());
                require(ph.at("epoch")==epoch && ph.at("tokens")==phase_ids,"PHASE_INPUT_MISMATCH",8);
                before=owner->snapshot();owner->begin(c::number(x.at("epoch")));}
            active=true;embedded=false;return true;
        }
        if(op=="window_begin"){begin_window(x.at("boundary"));return true;}
        if(op=="window_end"){end_window(x.at("boundary"));return true;}
        if(op=="end"){
            require(active&&embedded&&open_window.empty(),"EPOCH_BOUNDARY_MISMATCH",8);
            J phase={{"epoch",epoch}};
            if(owner){owner->end();auto after=owner->snapshot();
                for(auto key:{"elapsed_ps","compute_ps","exposed_media_wait_ps","cold_parents","ready_reuses","tiles","source_loads"})
                    phase[key]=std::to_string(c::number(after.at(key))-c::number(before.at(key)));}
            phases.push_back(phase);active=false;return phase;
        }
        if(op=="finish"){
            require(!active&&!phases.empty(),"PENDING_REQUESTS_REMAIN",6);
            J result={{"phases",phases},{"rows",rows},{"activities",details},{"module",module.proof},
                      {"context",std::to_string(reinterpret_cast<uintptr_t>(ctx))},{"collector_enabled",bool(collector)}};
            if(owner)result["execution"]=owner->finish();closed=true;return result;
        }
        c::fail("UNKNOWN_BRIDGE_OPERATION",2);
    }
    J embedding(const gpu_ra_cuda_tensors_v1& t){
        on_thread();require(active&&!embedded&&open_window.empty(),"MISSING_CONSUMER_TICKET",3);
        require(t.storage_id && t.storage_id==storage && reinterpret_cast<uintptr_t>(t.weight)==base &&
                t.columns==columns && t.generation==generation && t.tokens==phase_ids.size(),"STORAGE_BINDING_MISMATCH",5);
        U ip=reinterpret_cast<uintptr_t>(t.indices),out=reinterpret_cast<uintptr_t>(t.output);
        U ni=c::multiply(t.tokens,8),no=c::multiply(c::multiply(t.tokens,columns),2);
        auto disjoint=[](U a,U an,U b,U bn){return c::add(a,an)<=b||c::add(b,bn)<=a;};
        require(disjoint(base,valid,ip,ni)&&disjoint(base,valid,out,no)&&disjoint(ip,ni,out,no),"TENSOR_ALIAS_MISMATCH",3);
        allocation(ip,ni);allocation(out,no);
        auto stream=static_cast<cudaStream_t>(t.stream);
        auto work=tiles(epoch,storage,columns,valid,generation,phase_ids);
        consumer=epoch+"/embedding";
        if(owner)owner->consumer(consumer,true);
        for(const auto& k:work){
            if(owner)owner->arm(k);
            begin_window(k.id);
            cuda_ok(module.launch(t.weight,t.indices,t.output,k.token,k.first,columns,unsigned(k.lanes),stream));
            ++launches;
            if(owner)owner->submitted(stream);
            cuda_ok(cudaStreamSynchronize(stream));
            end_window(k.id,true);
            if(owner)owner->done(k.id);
        }
        if(owner)owner->consumer(consumer,false);
        embedded=true;
        return {{"consumer",consumer},{"tiles",std::to_string(work.size())},{"stream",std::to_string(reinterpret_cast<uintptr_t>(stream))}};
    }
};
}
extern "C" int gpu_ra_cuda_open_v1(const gpu_ra_cuda_args_v1* a,void** s,const char** out){
    return protect(out,[&]{version(a);require(s&&a->json,"ABI_MISMATCH",2);*s=nullptr;
        auto ptr=std::make_unique<Session>(c::parse(a->json));auto proof=ptr->module.proof;*s=ptr.release();return proof;});
}
extern "C" int gpu_ra_cuda_call_v1(void* s,const gpu_ra_cuda_args_v1* a,const char** out){
    return protect(out,[&]{version(a);require(s&&a->json,"ABI_MISMATCH",2);return static_cast<Session*>(s)->command(c::parse(a->json));});
}
extern "C" int gpu_ra_cuda_embedding_v1(void* s,const gpu_ra_cuda_tensors_v1* t,const char** out){
    return protect(out,[&]{version(t);require(s,"MISSING_CONSUMER_TICKET");auto& sess=*static_cast<Session*>(s);
        try{return sess.embedding(*t);}catch(...){sess.failed=true;if(sess.owner){
            auto diagnostic=sess.owner->fault_state();diagnostic["kernel_launches"]=std::to_string(sess.launches);
            std::ofstream f(fs::path(sess.config.at("evidence").get<std::string>())/"device-fault.json");f<<diagnostic.dump(2);}
            throw;}});
}
extern "C" int gpu_ra_cuda_close_v1(void* s,const char** out){
    return protect(out,[&]{if(s){auto* p=static_cast<Session*>(s);require(p->thread==std::this_thread::get_id(),"WRONG_SESSION_THREAD");delete p;}return J(true);});
}
extern "C" int gpu_ra_cuda_offline_v1(const gpu_ra_cuda_args_v1* a,const char** out){
    return protect(out,[&]()->J{version(a);require(a->json,"ABI_MISMATCH",2);auto x=c::parse(a->json);
        if(x.at("op")=="tiles"){
            J result=J::array();
            for(const auto& t:tiles(x.at("epoch"),x.at("storage"),c::number(x.at("columns")),c::number(x.at("valid")),
                                    c::number(x.at("generation")),x.at("tokens")))result.push_back(tile_json(t));
            return result;
        }
        if(x.at("op")=="profile"){
            return pr::acquire_profile(x.at("identity"),{},x.at("output").get<std::string>(),[&](bool enabled,unsigned i){
                return enabled?x.at("samples").at(i):x.at("warmup");});
        }
        if(x.at("op")=="check_profile"){
            auto p=pr::acquire_profile(x.at("identity"),x.at("input").get<std::string>(),{},{});
            return {{"identity_sha256",p.at("identity_sha256")},{"rows_sha256",p.at("rows_sha256")}};
        }
        if(x.at("op")=="inventory"){
            std::vector<c::View> views;
            for(const auto& r:x.at("views")){
                c::View v;v.name=r.at("name");v.root_key=r.at("root_key");v.dtype=r.at("dtype");
                v.device_base=c::number(r.at("base"));v.root_bytes=c::number(r.at("valid"));v.generation=c::number(r.at("generation"));
                v.offset=c::number(r.at("offset"));v.extent=c::number(r.at("extent"));v.shape=numbers(r.at("shape"));v.strides=numbers(r.at("strides"));
                v.contiguous=r.at("contiguous");v.loaded_origin=r.at("origin");views.push_back(std::move(v));
            }
            c::Inventory inventory(x.at("model"),std::move(views));auto selected=inventory.select({x.at("selected").get<std::string>()});
            require(selected.size()==1,"AMBIGUOUS_SELECTED_STORAGE");return inventory.describe(true);
        }
        c::fail("UNKNOWN_BRIDGE_OPERATION",2);
    });
}
