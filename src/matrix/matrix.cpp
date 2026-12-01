#include "media_log.hpp"
#include "hbflab/platform.hpp"
#include <atomic>
#include <cupti.h>
#include <iostream>
#include <mutex>
using namespace gpu_ra;
using json=Json;
namespace fs=std::filesystem;
#include "gate.hpp"

namespace {
using Interval=std::pair<uint64_t,uint64_t>;
std::mutex activity_mutex;
std::vector<Interval> intervals;
bool listening=false, measure_intervals=false;
size_t activities=0;
std::atomic<size_t> activity_errors{0};
void cupti(CUptiResult code) {
    const char* info=nullptr;
    if(code!=CUPTI_SUCCESS){cuptiGetResultString(code,&info);throw std::runtime_error(info?info:"CUPTI failure");}
}
void CUPTIAPI allocate(uint8_t** data,size_t* size,size_t* maximum) {
    *size=4*1024*1024; *maximum=0;
    *data=static_cast<uint8_t*>(hbflab::platform::aligned_allocate(*size,8)); if(!*data){*size=0;++activity_errors;}
}
void CUPTIAPI collect(CUcontext ctx,uint32_t stream,uint8_t* buffer,size_t,size_t valid) {
    try{
        std::lock_guard<std::mutex> lock(activity_mutex); CUpti_Activity* raw=nullptr; CUptiResult code;
        while((code=cuptiActivityGetNextRecord(buffer,valid,&raw))==CUPTI_SUCCESS){
            if(!listening) continue;
            Interval span;
            // CUPTI records are packed. Copy timestamps before constructing the pair.
            auto times=[](const auto* a) -> Interval { return {uint64_t(a->start),uint64_t(a->end)}; };
            if(raw->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) span=times((CUpti_ActivityKernel10*)raw);
            else if(raw->kind==CUPTI_ACTIVITY_KIND_MEMCPY) span=times((CUpti_ActivityMemcpy6*)raw);
            else if(raw->kind==CUPTI_ACTIVITY_KIND_MEMSET) span=times((CUpti_ActivityMemset4*)raw);
            else continue;
            require(span.second>span.first,"invalid GPU activity interval"); ++activities;
            if(measure_intervals) intervals.push_back(span);
        }
        require(code==CUPTI_ERROR_MAX_LIMIT_REACHED,"CUPTI record read error");
        size_t dropped=0; cupti(cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped));activity_errors+=dropped;
    }catch(...){++activity_errors;}
    hbflab::platform::aligned_release(buffer);
}
struct Activity {
    Activity(){cupti(cuptiActivityRegisterCallbacks(allocate,collect));for(auto k:{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET})cupti(cuptiActivityEnable(k));}
    ~Activity(){for(auto k:{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET})cuptiActivityDisable(k);}
    static void begin(bool capture){std::lock_guard<std::mutex> guard(activity_mutex);require(!listening,"GPU windows overlap");intervals.clear();activities=0;measure_intervals=capture;listening=true;}
    static std::pair<size_t,uint64_t> end(){
        cuda_check(cudaDeviceSynchronize());cupti(cuptiActivityFlushAll(0));
        std::lock_guard<std::mutex> guard(activity_mutex);require(listening && !activity_errors,"incomplete CUPTI window");listening=false;
        std::sort(intervals.begin(),intervals.end());uint64_t ns=0,last=0;
        for(auto [lo,hi]:intervals){if(hi>last){ns+=hi-std::max(last,lo);last=hi;}}
        return {activities,ns*1000};
    }
};
Json output_of(const Json& row) {
    return {{"access_id",row.at("access_id")},{"offered_ps",row.at("offered_ps")},{"completed_ps",row.at("completed_ps")},
            {"registered",row.at("registered_globals")},{"finished",row.at("finished_globals")},{"success",row.at("success")}};
}
Json terminal(MatrixGate& gate) {
    const auto& r=gate.finish();
    require(r.at("host_drained")==true && r.at("device_drained")==true && r.at("input_closed")==true &&
            r.at("workload_success")==true && r.at("status")=="Completed" && r.at("online_audit").at("logical_failures")==0,
            "matrix terminal state failed");
    return {{"drained",true},{"requests",r.at("read_globals")},{"compute_ps",r.at("compute_ps")},
        {"wait_ps",r.at("accumulated_wait_ps")},{"model_begin_ps",r.at("request_t0_ps")},{"model_end_ps",r.at("finished_ps")}};
}
struct MatrixGraph {
    Model& m;
    bool capture;
    Json& rows;
    MatrixGate* gate=nullptr;
    MediaRecord* record=nullptr;
    int step=-1;
    uint64_t node=0,cursor=0,parents=0;
    std::set<size_t> seen;
    std::string active_node;
    void segment(const char* kind,uint64_t id,const std::string& operation) {
        auto [count,duration]=Activity::end();
        Json key={step,kind,id,operation};
        if(capture){rows.push_back({{"key",key},{"duration_ps",duration}});return;}
        require(cursor<rows.size(),"compute table exhausted"); const auto& row=rows.at(cursor++);
        require(row.at("key")==key && row.at("duration_ps").is_number_unsigned(),"compute table graph boundary mismatch");
        duration=row.at("duration_ps").get<uint64_t>();require((count>0)==(duration>0),"compute table GPU activity presence mismatch");
        if(gate){
            auto actual=gate->advance_segment(duration);
            if(record)record->row({{"op","compute"},{"epoch",step},{"duration_ps",duration}},actual);
        }
    }
    void boundary(int i,bool begin){
        if(begin){cuda_check(cudaDeviceSynchronize());cupti(cuptiActivityFlushAll(0));step=i;seen.clear();Activity::begin(capture);}
        else {segment("tail",node,"");require(seen.size()==3,"expected three actual FFN consumers");if(gate)gate->check_clock();step=-1;}
    }
    static bool callback(ggml_tensor* t,bool ask,void* user){
        auto& g=*static_cast<MatrixGraph*>(user);
        if(ask && t->op==GGML_OP_MUL_MAT)ggml_mul_mat_set_prec(t,GGML_PREC_F32);
        if(g.step<0)return false;
        if(ask){
            std::string name=std::string(ggml_op_name(t->op))+"/"+t->name;
            g.segment("gap",++g.node,name); g.active_node=name;
            if(auto it=g.m.weights->index.find(t->src[0]);it!=g.m.weights->index.end()){
                require(t->op==GGML_OP_MUL_MAT && g.seen.insert(it->second).second,"unexpected FFN consumer/duplicate release");
                if(g.gate){
                    auto actual=g.gate->read_matrix(g.m.weights->layout.at(it->second)); ++g.parents;
                    if(g.record)g.record->row({{"op","read"},{"epoch",g.step},{"region",it->second},{"offset",0},{"bytes",ggml_nbytes(t->src[0])}},output_of(actual));
                }
            }
        }else{g.segment("node",g.node,g.active_node);}
        Activity::begin(g.capture); return true;
    }
};
Json run(const Arguments& o) {
    auto start=Clock::now(); Model model(o,"matrix"); auto settings=Json{{"regions",model.weights->layout},{"effective_ini",bytes(o.media)}};
    model.effective["media"]={{"backend","HBF-EventLab"},{"clock_unit","ps"},{"adapter","TensorAccessBridge"},
        {"settings_ini",settings.at("effective_ini")}};
    Json identity=model.effective;identity.erase("media");identity.erase("mode");identity.erase("native_reference");identity.erase("media_sha256");
    identity["windows"]="synchronized gap/node/tail; union of kernel, memcpy and memset intervals in ps";
    Json rows=Json::array(); Activity activity; auto calibration=Clock::now(); Json native;
    if(o.table.empty()){
        MatrixGraph graph{model,true,rows};
        native=model.generate(MatrixGraph::callback,&graph,[&](int i,bool b){graph.boundary(i,b);},o.native);
        require(std::any_of(rows.begin(),rows.end(),[](const Json& r){return r.at("duration_ps")!=0;}),"empty native GPU compute table");
        if(!o.save_table.empty())write_json(o.save_table,{{"identity",identity},{"segments_sha256",digest(rows.dump())},{"segments",rows}});
    }else{
        auto table=read_json(o.table);require(table.at("identity")==identity,"native table does not match this build, model, input, device or execution length");
        rows=table.at("segments");require(table.at("segments_sha256")==digest(rows.dump()),"native compute table content digest differs");
    }
    const double calibration_ms=elapsed(calibration); auto init=Clock::now();
    std::unique_ptr<MatrixGate> gate; std::unique_ptr<MediaRecord> record;
    if(!o.native){
        gate=std::make_unique<MatrixGate>(fs::path{},settings,[](){return uint64_t{0};},false);
        gate->initialize();gate->request_begin();
        if(o.mode=="record")record=std::make_unique<MediaRecord>(o,Json{{"method","matrix"},{"identity",model.effective},
            {"settings",settings},{"initial","in-order initialize registered matrices then request_begin"},{"level","ordered matrix gates and compute segments"}});
    }
    double media_init_ms=elapsed(init); auto generation=Clock::now(); MatrixGraph graph{model,false,rows,gate.get(),record.get()};
    auto result=o.native && !native.is_null()?native:model.generate(MatrixGraph::callback,&graph,[&](int i,bool b){graph.boundary(i,b);},true);
    if(!o.native || native.is_null())require(graph.cursor==rows.size(),"unused native compute segments");
    double generation_ms=o.native && !native.is_null() ? calibration_ms : elapsed(generation); Json end=nullptr;
    if(gate)end=terminal(*gate);
    result.update({{"status","passed"},{"drained",true},{"effective",model.effective},{"model_load_ms",model.load_ms},
        {"compute_table_ms",calibration_ms},{"medium_init_ms",media_init_ms},{"generation_ms",generation_ms},{"elapsed_ms",elapsed(start)},
        {"matrix_releases",graph.parents},{"compute_segments",rows.size()},{"compute_table_sha256",digest(rows.dump())},{"media",end},
        {"record",record?record->finish(end):no_trace()}});
    result["modeled_inference_ms"]=gate ? Json((end["compute_ps"].get<double>()+end["wait_ps"].get<double>())/1e9):Json(nullptr);
    result["modeled_inference_reason"]="serialized measured native GPU activity plus online matrix waits in the same model clock";
    return result;
}
Json replay(const fs::path& trace) {
    auto h=replay_header(trace,"matrix");require(h.at("identity").at("adapter_sha256")==file_sha256(loaded_module()),"replay adapter differs");
    auto settings=h.at("settings");MatrixGate gate({},settings,[](){return uint64_t{0};},false);gate.initialize();gate.request_begin();
    uint64_t parents=0;
    auto saved=read_chunks(trace,h,[&](const Json& input,const Json& expected){
        Json actual;
        if(input.at("op")=="compute")actual=gate.advance_segment(input.at("duration_ps"));
        else {require(input.at("op")=="read","unknown matrix operation");auto& region=settings.at("regions").at(input.at("region").get<size_t>());
            require(input.at("offset")==0 && input.at("bytes")==region.at("valid_bytes"),"matrix request range differs");
            actual=output_of(gate.read_matrix(region));++parents;}
        require(actual==expected,"recomputed matrix completion differs");
    });
    auto actual=terminal(gate);require(actual==saved,"matrix replay terminal mismatch");
    return {{"status","passed"},{"drained",true},{"matrix_releases",parents},{"media",actual}};
}
}
static int command_main(int argc,char** argv) try {
    require(argc>=2,"use capabilities, run or replay");std::string action=argv[1];Json result;
    if(action=="capabilities" && argc==2)result=adapter_info("matrix");
    else if(action=="replay" && argc==4 && std::string(argv[2])=="--trace")result=replay(fs::u8path(argv[3]));
    else {require(action=="run","unknown matrix command");auto o=arguments(argc,argv,"matrix");result=run(o);if(!o.output.empty())write_json(o.output/"result.json",result);}
    std::cout<<result.dump()<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<Json({{"status","failed"},{"method","matrix"},{"error",e.what()}}).dump()<<'\n';return 1;}

#ifdef _WIN32
int wmain(int argc,wchar_t** args) try {
    return gpu_ra::windows_main(argc,args,command_main);
} catch(const std::exception& e) {
    std::cerr<<gpu_ra::Json({{"status","failed"},{"error",e.what()}}).dump()<<'\n';
    return 1;
}
#else
int main(int argc,char** argv) { return command_main(argc,argv); }
#endif
