#include "platform_support.hpp"
#include "media_trace.hpp"
#include "page_service.hpp"
#include "media_backend.hpp"
#include "projection.hpp"
#include "ggml-backend.h"
#include "gguf.h"
#include "hbflab/platform.hpp"
#include "sha256.hpp"
#include "model_tensor.hpp"
#include "llama.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>

using namespace gpu_ra;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point since) {
    return std::chrono::duration<double,std::milli>(Clock::now()-since).count();
}
static void cuda_ok(int code) {
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(code)));
}
static const char* checkpoint = "74878aba1d10648eae3d6cfef822f8c59ce3217b3808b35fce2dd02d975952a2";

struct Options {
    fs::path model, config, output, trace, witness;
    std::string prompt, method="ptx", mode="result", scope;
    int maximum=0;
    uint64_t trace_budget=512ull*1024*1024;
    unsigned chunk_records=1024;
    bool native=false, reference_two_step=false;
};
static Options parse_run(int argc, char** argv) {
    Options o;
    const bool contract=std::string(argv[1])=="contract-test";
    bool prompt_set=false;
    std::set<std::string> seen;
    for(int i=2;i<argc;++i) {
        const std::string name=argv[i];
        require(seen.insert(name).second,"duplicate option "+name);
        if(name=="--native-reference") { o.native=true; continue; }
        require(i+1<argc,"missing value for "+name);
        const std::string value=argv[++i];
        if(contract && name=="--suite") {
            require(value=="p0_ptx_numeric_reference_v1","unknown PTX contract suite");
            o.reference_two_step=true;
        }
        else if(name=="--model") o.model=fs::u8path(value);
        else if(name=="--method") o.method=value;
        else if(name=="--mode") o.mode=value;
        else if(name=="--media-config") o.config=fs::u8path(value);
        else if(name=="--trace-scope") o.scope=value;
        else if(name=="--trace-dir") o.trace=fs::u8path(value);
        else if(name=="--trace-budget-bytes" || name=="--trace-chunk-records") {
            size_t end=0;
            require(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,"invalid trace limit");
            const auto limit=std::stoull(value,&end);
            require(end==value.size() && limit>0,"invalid trace limit");
            if(name=="--trace-budget-bytes") o.trace_budget=limit;
            else { require(limit<=8192,"chunk size exceeds 8192 records"); o.chunk_records=unsigned(limit); }
        }
        else if(name=="--verify-dir") o.witness=fs::u8path(value);
        else if(name=="--output") o.output=fs::u8path(value);
        else if(name=="--max-new-tokens") {
            size_t end=0; o.maximum=std::stoi(value,&end);
            require(end==value.size() && o.maximum>=1 && o.maximum<=512,"max-new-tokens must be in [1,512]");
        } else if(name=="--prompt" || name=="--prompt-file") {
            require(!prompt_set,"choose one prompt source"); prompt_set=true;
            if(name=="--prompt") o.prompt=value;
            else {
                std::ifstream f(fs::u8path(value),std::ios::binary);
                require(f.is_open(),"prompt file missing");
                o.prompt.assign(std::istreambuf_iterator<char>(f),{});
            }
        } else throw std::invalid_argument("unknown run option "+name);
    }
    require(o.method=="ptx","adapter unavailable in this build: "+o.method);
    if(contract) require(o.reference_two_step && o.native && o.maximum==2 && !o.witness.empty() && o.mode=="result",
                         "P0 numerical reference requires native, two steps and a witness directory");
    require(!o.model.empty() && !o.config.empty() && prompt_set && o.maximum,"model, prompt, media-config and max-new-tokens required");
    require(o.mode=="result" || o.mode=="record","unsupported PTX mode "+o.mode);
    if(o.mode=="result") require(o.trace.empty() && o.scope.empty(),"trace options require record mode");
    else require(!o.native && !o.trace.empty() && (o.scope=="media" || o.scope=="access"),"choose a media or access recording scope");
    if(o.scope!="media") require(!seen.count("--trace-budget-bytes") && !seen.count("--trace-chunk-records"),
                                 "media trace limits require --mode record --trace-scope media");
    const bool detailed=std::string(GPU_RA_VARIANT)=="detail";
    require(detailed==(o.scope=="access"),"select the binary built for the requested observation variant");
    require(std::string(gpu_ra_media_variant())==GPU_RA_VARIANT,"executable and loaded PTX runtime variant differ");
    return o;
}
static Json capabilities() {
    const bool detail=std::string(GPU_RA_VARIANT)=="detail";
    return {{"method","ptx"},{"variant",GPU_RA_VARIANT},{"modes",detail ? Json({"record"}) : Json({"result","record"})},
        {"trace_scopes",detail ? Json({"access"}) : Json({"media"})},{"replay",detail ? Json::array() : Json({"media"})},{"model","Qwen3-0.6B F16"},
        {"model_sha256",checkpoint},{"platform",GPU_RA_PLATFORM},{"data","original VRAM"},{"kv","native F16"},
        {"epoch","one prefill call or one decode call"},{"max_prefill_tokens",256},{"context",512},
        {"units",{"convert","mmvf","binbcast","getrows"}},{"access","registered immutable global loads in these compiled model units"},
        {"unsupported",{"registered stores/atomics/async copy","cross-page weight loads","other modules, layouts or GPU targets"}}};
}
struct Ranges {
    std::vector<page_service::RangeSpec> specs;
    std::map<const ggml_tensor*,std::string> weights;
    uint64_t matrix_pages=0;
    Json layout=Json::array();
};
static Ranges register_weights(const Options& o,llama_model* model) {
    std::unique_ptr<gguf_context,decltype(&gguf_free)> header(
        gguf_init_from_file(o.model.u8string().c_str(),{true,nullptr}),gguf_free);
    require(header && gguf_get_n_tensors(header.get())==311,"unsupported weight inventory");
    std::map<std::string,int64_t> names;
    for(int64_t i=0;i<gguf_get_n_tensors(header.get());++i)
        require(names.emplace(gguf_get_tensor_name(header.get(),i),i).second,"duplicate weight name");
    Ranges ranges;
    uint64_t logical=0;
    for(const auto& [name,id]:names) {
        auto* w=gpu_ra_find_tensor(model,name.c_str());
        require(w && ggml_is_contiguous(w) && ggml_nbytes(w)==gguf_get_tensor_size(header.get(),id) &&
                (w->type==GGML_TYPE_F32 || w->type==GGML_TYPE_F16),"unsupported weight "+name);
        cudaPointerAttributes attr{};
        cuda_ok(cudaPointerGetAttributes(&attr,w->data));
        require(attr.type==cudaMemoryTypeDevice && attr.device==0,"weight outside CUDA0: "+name);
        const auto bytes=ggml_nbytes(w);
        bool embedding=name=="token_embd.weight";
        ranges.specs.push_back({w->data,bytes,logical,uint32_t(embedding || w->type==GGML_TYPE_F32)});
        require(ranges.weights.emplace(w,name).second,"unexpected weight alias");
        ranges.layout.push_back({{"name",name},{"bytes",bytes},{"logical",logical},{"base",uintptr_t(w->data)},
            {"retain_words",embedding || w->type==GGML_TYPE_F32}});
        if(!embedding) ranges.matrix_pages+=(bytes+4095)/4096;
        logical+=(bytes+32767)/32768*32768;
    }
    return ranges;
}
struct Graph {
    const Ranges& ranges;
    std::set<const ggml_tensor*> seen;
    bool active=false, invalid=false;
};
static bool model_graph(ggml_tensor* node,bool ask,void* opaque) {
    auto& g=*static_cast<Graph*>(opaque);
    if(!ask) return true; // A false post-node reply stops the scheduler.
    if(!g.active) return false;
    if(node->op==GGML_OP_MUL_MAT) ggml_mul_mat_set_prec(node,GGML_PREC_F32);
    for(unsigned slot=0;slot<GGML_MAX_SRC;++slot) {
        auto it=g.ranges.weights.find(node->src[slot]);
        if(it==g.ranges.weights.end()) continue;
        const auto& name=it->second;
        const bool norm=name.find("norm.weight")!=std::string::npos;
        const auto op=norm?GGML_OP_MUL:(name=="token_embd.weight"?GGML_OP_GET_ROWS:GGML_OP_MUL_MAT);
        if(node->op!=op || slot!=unsigned(norm) || !g.seen.insert(it->first).second) g.invalid=true;
    }
    // One-node dispatch is part of the validated arithmetic and kernel selection.
    return true;
}
static void prepare_environment(bool native) {
    for(const auto& kv:std::vector<std::pair<const char*,const char*>>{
        {"GGML_CUDA_DISABLE_FUSION","1"},{"GGML_CUDA_DISABLE_GRAPHS","1"},{"GGML_CUDA_CUBLAS_COMPUTE_TYPE","f32"},
        {"GPU_RA_TOKEN_INPUT_ONLY","1"},{"LLAMA_GRAPH_REUSE_DISABLE","1"},
        {"GPU_RA_TILE_PROJECTIONS",native?"native":"timed"}})
        hbflab::platform::set_environment(kv.first,kv.second);
}
static page_service::PlatformConfig media_config(const Json& cfg) {
    require(cfg.size()==4 && cfg.at("backend")=="eventlab" && cfg.at("pages_per_block")==4 &&
        cfg.at("blocks_per_bank").is_number_unsigned() && cfg.at("max_events_per_batch").is_number_unsigned(),"invalid media configuration");
    unsigned banks=cfg.at("blocks_per_bank").get<unsigned>();
    uint64_t events=cfg.at("max_events_per_batch").get<uint64_t>();
    require(banks>=65536 && banks<=262144 && events>0,"invalid medium capacity or event budget");
    return {4,banks,events};
}
static Json run_model(const Options& o, const Json& tf32_at_entry) {
    auto started=Clock::now();
    const auto cfg=read_json(o.config);
    const auto media=media_config(cfg);
    auto model_hash=file_sha256(o.model);
    require(model_hash==checkpoint,"PTX adapter supports the published Qwen3-0.6B F16 checkpoint");
    prepare_environment(o.native);
    cudaDeviceProp prop{}; cuda_ok(cudaGetDeviceProperties(&prop,0));
    require(prop.major*10+prop.minor==GPU_RA_TARGET_CC,"this PTX build requires " GPU_RA_PLATFORM);
    size_t free_bytes,total_bytes; cuda_ok(cudaMemGetInfo(&free_bytes,&total_bytes));
    require(free_bytes>=2308702208ull && hbflab::platform::available_host_memory()>=1006632960ull,"insufficient device or host memory");
    new_directory(o.output); new_directory(o.witness); if(o.scope=="access") new_directory(o.trace);
    if(o.scope=="media") require(!fs::exists(o.trace),"media trace directory already exists");
    llama_backend_init();
    const auto loading=Clock::now();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=999; mp.split_mode=LLAMA_SPLIT_MODE_NONE; mp.main_gpu=0;
    auto* gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU); require(gpu,"GPU backend missing");
    llama_model_tensor_buft_override overrides[]={{"^token_embd\\.weight$",ggml_backend_dev_buffer_type(gpu)},{nullptr,nullptr}};
    mp.tensor_buft_overrides=overrides;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(o.model.u8string().c_str(),mp),llama_model_free);
    require(bool(model),"model load failed");
    auto loaded_ms=ms(loading);
    auto ranges=register_weights(o,model.get());
    auto* vocab=llama_model_get_vocab(model.get());
    int n=-llama_tokenize(vocab,o.prompt.data(),int32_t(o.prompt.size()),nullptr,0,true,true);
    require(n>=1 && n<=256 && n+o.maximum-1<=512,"prefill must fit one 256-token batch and the 512-token context");
    std::vector<llama_token> tokens(n);
    require(llama_tokenize(vocab,o.prompt.data(),int32_t(o.prompt.size()),tokens.data(),n,true,true)==n,"tokenization failed");
    Graph graph{ranges};
    auto cp=llama_context_default_params();
    cp.n_ctx=512; cp.n_batch=cp.n_ubatch=256; cp.n_seq_max=1; cp.n_threads=cp.n_threads_batch=8;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.type_k=cp.type_v=GGML_TYPE_F16;
    cp.offload_kqv=cp.op_offload=true; cp.cb_eval=model_graph; cp.cb_eval_user_data=&graph;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    require(bool(ctx),"context initialization failed");
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(),llama_sampler_free);
    require(batch && sampler,"batch/sampler initialization failed");
    auto exe=file_sha256(loaded_module()), dll=file_sha256(loaded_module(Module::cuda));
    Json effective={{"method","ptx"},{"mode",o.mode},{"variant",GPU_RA_VARIANT},{"media",cfg},{"reference",o.native},
        {"model_sha256",model_hash},{"prompt_sha256",hbflab::sha256(o.prompt)},{"max_new_tokens",o.maximum},
        {"kv","native F16"},{"data","registered original CUDA0 allocations"},{"device",prop.name},{"gpu_ra_sha256",exe},
        {"ggml_cuda_sha256",dll},{"llama_sha256",file_sha256(loaded_module(Module::llama))}};
    struct Session {
        bool open=false;
        ~Session(){ if(open) gpu_ra_abort_media(); }
    } service;
    page_service::TraceResult trace_result{};
    if(!o.native) {
        if(o.scope=="media") {
            Json identity=effective; identity["region_names"]=Json::array();
            for(const auto& row:ranges.layout)identity["region_names"].push_back(row.at("name"));
            auto text=identity.dump();
            page_service::TraceOptions trace{o.trace.c_str(),text.c_str(),o.trace_budget,o.chunk_records};
            cuda_ok(gpu_ra_media_begin(ranges.specs.data(),ranges.specs.size(),media,&trace));
        } else {
            cuda_ok(gpu_ra_media_begin(ranges.specs.data(),ranges.specs.size(),media));
        }
        service.open=true;
    }
    if(!o.witness.empty()) write_json(o.witness/"layout.json",ranges.layout);
    if(o.reference_two_step) {
        effective["profile"]="p0_ptx_numeric_reference_v1";
        effective["tf32_before_cuda"]=tf32_at_entry;
        effective["cublas_compute_type"]="f32";
        effective["eventlab_enabled"]=service.open;
    }
    std::vector<llama_token> input=tokens, generated;
    Json steps=Json::array();
    llama_pos position=0;
    auto generation=Clock::now();
    auto init_ms=std::chrono::duration<double,std::milli>(generation-started).count();
    std::string stop="max_new_tokens";
    for(int step=0;step<o.maximum;++step) {
        auto phase=Clock::now();
        graph.seen.clear(); graph.active=true;
        if(service.open) cuda_ok(gpu_ra_begin_epoch());
        llama_batch_ext_clear(batch.get());
        for(auto id:input) {
            auto index=llama_batch_ext_add_token(batch.get(),0,id);
            require(index>=0 && llama_batch_ext_set_pos(batch.get(),index,&position),"batch position");
            ++position;
        }
        require(llama_batch_ext_set_output_logits(batch.get(),int32_t(input.size()-1),true),"logit selection");
        auto compute=Clock::now();
        require(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"model process failed");
        llama_synchronize(ctx.get()); auto compute_ms=ms(compute);
        graph.active=false; require(!graph.invalid && graph.seen.size()==ranges.weights.size(),
            "unsupported weight consumer or incomplete graph: matched "+std::to_string(graph.seen.size())+
            " of "+std::to_string(ranges.weights.size())+" weights");
        page_service::PhaseResult stats{};
        auto closing=Clock::now();
        if(service.open) {
            cuda_ok(gpu_ra_media_end(step,o.scope=="access"?o.trace.c_str():nullptr,o.witness.empty()?nullptr:o.witness.c_str(),&stats));
            std::set<uint32_t> gathered;
            for(auto t:input) gathered.insert(uint32_t(t)/2);
            require(stats.requests==ranges.matrix_pages+gathered.size(),"actual first-touch count differs from model access scope");
        }
        auto close_ms=ms(closing);
        auto* logits=llama_get_logits_ith(ctx.get(),-1); require(logits,"missing logits");
        if(!o.witness.empty()) {
            const int words=llama_vocab_n_tokens(vocab);
            require(std::all_of(logits,logits+words,[](float f){return std::isfinite(f);}),"nonfinite logit");
            std::ofstream f(o.witness/("logits-"+std::to_string(step)+".f32"),std::ios::binary);
            f.exceptions(std::ios::badbit|std::ios::failbit);
            f.write(reinterpret_cast<const char*>(logits),words*sizeof(float)); f.close();
        }
        auto token=llama_sampler_sample(sampler.get(),ctx.get(),-1); generated.push_back(token);
        auto memory=llama_get_memory(ctx.get());
        require(llama_memory_seq_pos_min(memory,0)==0 && llama_memory_seq_pos_max(memory,0)==position-1,"invalid KV sequence positions");
        steps.push_back({{"epoch",step},{"input_count",input.size()},{"requests",stats.requests},{"wall_ms",ms(phase)},
            {"medium_init_ms",stats.medium_init_ms},{"model_call_and_sync_ms",compute_ms},{"host_service_ms",stats.host_service_ms},
            {"stage_close_ms",close_ms},{"model_begin_ps",stats.model_begin_ps},{"model_end_ps",stats.model_end_ps},
            {"observation_device_bytes",stats.observed_device_bytes},{"observation_d2h_bytes",stats.observed_d2h_bytes}});
        if(llama_vocab_is_eog(vocab,token) && !o.reference_two_step){stop="eos";break;}
        input.assign(1,token);
    }
    const double generation_ms=ms(generation);
    if(service.open){service.open=false;cuda_ok(gpu_ra_media_finish(&trace_result));}
    if(!o.witness.empty()) {
        size_t size=llama_state_seq_get_size(ctx.get(),0);
        require(size && size<=128ull*1024*1024,"KV witness size");
        std::vector<uint8_t> state(size);
        require(llama_state_seq_get_data(ctx.get(),state.data(),size,0)==size,"KV serialization incomplete");
        std::ofstream f(o.witness/"kv.bin",std::ios::binary); f.exceptions(std::ios::failbit|std::ios::badbit);
        f.write(reinterpret_cast<const char*>(state.data()),state.size()); f.close();
    }
    auto memory=llama_get_memory(ctx.get());
    require(llama_memory_seq_rm(memory,0,0,-1) && llama_memory_seq_pos_min(memory,0)<0 &&
            llama_memory_seq_pos_max(memory,0)<0,"sequence release failed");
    Json result={{"status","passed"},{"effective",effective},{"prompt_tokens",tokens},{"tokens",generated},{"stop",stop},
        {"epochs",steps},{"drained",true},{"model_load_ms",loaded_ms},{"initialization_ms",init_ms},{"generation_ms",generation_ms},
        {"modeled_inference_ms",nullptr},{"modeled_inference_reason","PTX provides media ticks and observed wall time"},
        {"record",{{"enabled",!o.trace.empty()},{"scope",o.scope},{"exact_replay",trace_result.complete},{"complete",o.scope=="access" || trace_result.complete},
                   {"payload_bytes",trace_result.bytes},{"requests",trace_result.records},{"error",trace_result.error}}}};
    return result;
}
static Json protocol_probe(const fs::path& trace_dir={},uint64_t budget=1000000) {
    require(std::string(gpu_ra_media_variant())=="result","use the result binary");
    constexpr int words=4096;
    std::vector<uint16_t> input(words,0x3c00);
    std::vector<float> output(words);
    struct Buffers {
        void* source=nullptr; float* dest=nullptr;
        ~Buffers(){ if(source)cudaFree(source); if(dest)cudaFree(dest); }
    } gpu;
    cuda_ok(cudaMalloc(&gpu.source,words*sizeof(uint16_t)));
    cuda_ok(cudaMalloc(&gpu.dest,words*sizeof(float)));
    cuda_ok(cudaMemcpy(gpu.source,input.data(),words*sizeof(uint16_t),cudaMemcpyHostToDevice));
    const page_service::RangeSpec range{gpu.source,words*sizeof(uint16_t),0,0};
    const page_service::PlatformConfig cfg{4,65536,2000000000};
    auto backend_hash=file_sha256(loaded_module(Module::cuda));
    const std::string identity=Json({{"method","ptx"},{"mode","record"},{"model","CUDA convert F16 to F32"},
        {"input_sha256",hbflab::sha256(std::string_view(reinterpret_cast<const char*>(input.data()),input.size()*2))},
        {"ggml_cuda_sha256",backend_hash},{"gpu_ra_sha256",file_sha256(loaded_module())},{"region_names",{"test.weight"}}}).dump();
    if(!trace_dir.empty()) require(!fs::exists(trace_dir),"trace directory already exists");
    const page_service::TraceOptions trace{trace_dir.c_str(),identity.c_str(),budget,2};
    cuda_ok(gpu_ra_media_begin(&range,1,cfg,trace_dir.empty()?nullptr:&trace));
    page_service::PhaseResult phase{};
    uint64_t previous=0;
    for(unsigned i=0;i<3;++i) {
        cuda_ok(gpu_ra_begin_epoch());
        for(int repeat=0;repeat<2;++repeat) cuda_ok(gpu_ra_convert_f16(gpu.source,gpu.dest,words));
        cuda_ok(gpu_ra_media_end(i,nullptr,nullptr,&phase));
        require(phase.requests==2 && phase.model_end_ps>phase.model_begin_ps &&
                (!i || phase.model_begin_ps==previous) && phase.observed_device_bytes==0 &&
                phase.observed_d2h_bytes==0,"epoch ownership, clock or observation mismatch");
        previous=phase.model_end_ps;
        cuda_ok(cudaMemcpy(output.data(),gpu.dest,words*sizeof(float),cudaMemcpyDeviceToHost));
        require(std::all_of(output.begin(),output.end(),[](float x){return x==1.0f;}),"invalid converted value");
    }
    page_service::TraceResult recorded{};
    cuda_ok(gpu_ra_media_finish(&recorded));
    cuda_ok(gpu_ra_media_begin(&range,1,cfg)); cuda_ok(gpu_ra_begin_epoch());
    const auto empty=gpu_ra_media_end(0,nullptr,nullptr,&phase);
    const auto closed=gpu_ra_abort_media();
    require(empty!=0 && closed!=0,"empty stage escaped terminal validation");
    return {{"status","passed"},{"epochs",3},{"unique_pages_per_epoch",2},{"conversions_per_epoch",2},
            {"trace_complete",recorded.complete},{"trace_error",recorded.error},{"trace_records",recorded.records},
            {"empty_epoch_rejected",true},{"erroneous_session_rejected",true},{"final_model_ps",previous}};
}
static int command_main(int argc,char** argv) {
    try {
        const auto begin=Clock::now();
        const char* tf32=std::getenv("NVIDIA_TF32_OVERRIDE");
        const Json tf32_at_entry=tf32 ? Json(tf32) : Json(nullptr);
        if(argc==5 && std::string(argv[1])=="contract-test" && std::string(argv[2])=="resolve-media") {
            const std::string kind=argv[3];
            const auto path=fs::u8path(argv[4]);
            auto resolved=[&]() {
                if(kind=="ptx") return hbflab::resolve_backend_options(backend_options(media_config(read_json(path))));
                require(kind=="region","unknown media adapter");
                std::ifstream input(path);
                require(input.is_open(),"missing region configuration");
                return hbf_eventlab::resolve_configuration(hbf_eventlab::read_configuration(input,path.u8string()));
            }();
            const auto& geometry=resolved.values().device.geometry;
            std::ostringstream ini;
            hbf_eventlab::write_effective_configuration(ini,resolved);
            std::cout<<Json({{"effective_ini",ini.str()},{"effective_sha256",hbflab::sha256(ini.str())},
                {"host_channels",geometry.host_channels},{"dies_per_channel",geometry.dies_per_channel},
                {"banks_per_die",geometry.banks_per_die},{"pages_per_block",geometry.pages_per_block},
                {"blocks_per_bank",geometry.blocks_per_bank},{"block_group_bytes",geometry.block_group_dlus()*4096},
                {"logical_capacity_bytes",geometry.channel_bytes()*geometry.host_channels}}).dump()<<'\n';
            return 0;
        }
        if(argc>=2 && std::string(argv[1])=="check-protocol"){
            require(argc==2 || argc==3 || argc==4,"check-protocol [new-trace-dir [payload-budget]]");
            std::cout<<protocol_probe(argc>2?fs::u8path(argv[2]):fs::path(),argc>3?std::stoull(argv[3]):1000000).dump()<<std::endl;
            return 0;
        }
        if(argc>=2 && std::string(argv[1])=="replay"){
            require(argc==4 && std::string(argv[2])=="--trace","replay --trace DIRECTORY");
            std::cout<<gpu_ra::replay_trace(fs::u8path(argv[3]),file_sha256(loaded_module(Module::cuda)),file_sha256(loaded_module()))<<std::endl;
            return 0;
        }
        if(argc==2 && std::string(argv[1])=="capabilities"){std::cout<<capabilities().dump(2)<<'\n';return 0;}
        require(argc>=2 && (std::string(argv[1])=="run" || std::string(argv[1])=="contract-test"),"expected run or contract-test");
        auto options=parse_run(argc,argv); auto result=run_model(options,tf32_at_entry);
        result["wall_ms"]=ms(begin);
        if(!options.output.empty()) write_json(options.output/"result.json",result);
        std::cout<<result.dump()<<'\n'; return 0;
    } catch(const std::exception& e) {
        std::cerr<<Json({{"status","failed"},{"error",e.what()}}).dump()<<'\n';return 1;
    }
}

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
