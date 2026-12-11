#include "session_c.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Json=nlohmann::json;
using Bytes=std::vector<std::uint8_t>;
using U64=std::uint64_t;
namespace fs=std::filesystem;
void require(bool ok,const char* message) {if(!ok) throw std::runtime_error(message);}
void checked(cudaError_t status) {if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));}
void api(int status) {if(status) throw std::runtime_error(ra_source_error());}
void save(const fs::path& path,const void* data,std::size_t bytes) {
    std::ofstream out(path,std::ios::binary);out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(static_cast<const char*>(data),bytes);
}
struct Region {
    Json settings,reads=Json::array();
    fs::path out;
    std::string name,mode;
    U64 offset,size;
    Bytes image,scratch;
    void* session=nullptr;
    cudaStream_t stream=nullptr;
    const ggml_tensor* current=nullptr;
    bool active=false;
    unsigned consumed=0;
    Region(const fs::path& config,const fs::path& weights,fs::path output):out(std::move(output)) {
        std::ifstream file(config);file>>settings;
        mode=settings.at("condition");name=settings.at("workload").at("object");
        offset=settings.at("selected_offset");size=settings.at("workload").at("bytes");
        std::ifstream data(weights,std::ios::binary|std::ios::ate);
        require(data && U64(data.tellg())==size && size>0,"selected file size");
        image.resize(size);scratch.resize(size);data.seekg(0);data.read(reinterpret_cast<char*>(image.data()),size);
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        if(mode=="ram_store" || mode=="ssd_store") api(ra_source_open(config.c_str(),image.data(),size,&session));
    }
    ~Region() {if(session) ra_source_close(session);if(stream) cudaStreamDestroy(stream);}
    static bool observe(ggml_tensor* node,bool ask,void* user) {
        auto& r=*static_cast<Region*>(user);
        if(!r.active || node->op!=GGML_OP_MUL_MAT || !node->src[0] || node->src[0]->name!=r.name) return false;
        if(ask) r.before(node); else r.after(node);
        return true;
    }
    void before(ggml_tensor* node) {
        const auto* weight=node->src[0];
        require(!current && ggml_is_contiguous(weight) && weight->type==GGML_TYPE_F16 &&
                offset<=ggml_nbytes(weight) && size<=ggml_nbytes(weight)-offset,"invalid selected matrix range");
        cudaPointerAttributes attr{};checked(cudaPointerGetAttributes(&attr,weight->data));
        require(attr.type==cudaMemoryTypeDevice,"selected weight must be CUDA-resident");
        auto* destination=static_cast<std::uint8_t*>(weight->data)+offset;
        checked(cudaDeviceSynchronize());checked(cudaMemcpy(scratch.data(),destination,size,cudaMemcpyDeviceToHost));
        require(scratch==image,"registered GGUF bytes differ from live weight");
        if(mode!="native") checked(cudaMemsetAsync(destination,0,size,stream));
        if(session) {
            U64 now=0,ticket=0,ready=0,length=0;int ok=0;
            api(ra_source_now(session,&now));api(ra_source_submit(session,0,size,now,0,&ticket));
            require(ticket!=0,"selected input backpressured");
            api(ra_source_resolve(session,ticket,scratch.data(),size,&ready,&length,&ok));
            require(ok && length==size,"Host rejected publication");
            checked(cudaMemcpyAsync(destination,scratch.data(),size,cudaMemcpyHostToDevice,stream));
            reads.push_back({{"ticket",ticket},{"arrival_ps",now},{"target_ready_ps",ready},{"h2d_bytes",size}});
        }
        checked(cudaStreamSynchronize(stream));current=node;
    }
    void after(ggml_tensor* node) {
        require(current==node,"consumer node generation mismatch");current=nullptr;
        Bytes result(ggml_nbytes(node));
        ggml_backend_tensor_get(node,result.data(),0,result.size());
        save(out/("consumer-"+std::to_string(++consumed)+".bin"),result.data(),result.size());
        if(mode=="poison") {
            auto* destination=static_cast<std::uint8_t*>(node->src[0]->data)+offset;
            checked(cudaMemcpy(destination,image.data(),size,cudaMemcpyHostToDevice));
        }
    }
};
}
int main(int argc,char** argv) {
    try {
        require(argc==5,"usage: gpu-ra-source-llama model.gguf session.json selected.fp16 output");
        Region region(argv[2],argv[3],argv[4]);
        llama_backend_init();
        auto mp=llama_model_default_params();mp.n_gpu_layers=999;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        require(bool(model),"model load failed");
        auto cp=llama_context_default_params();cp.n_ctx=128;cp.n_batch=cp.n_ubatch=64;cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=4;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k=cp.type_v=GGML_TYPE_F16;cp.cb_eval=Region::observe;cp.cb_eval_user_data=&region;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        require(bool(ctx),"context load failed");
        auto vocab=llama_model_get_vocab(model.get());
        const auto prompt=region.settings.at("prompt").get<std::string>();
        const int count=-llama_tokenize(vocab,prompt.data(),prompt.size(),nullptr,0,true,true);
        require(count>0,"empty prompt");
        std::vector<llama_token> input(count);require(llama_tokenize(vocab,prompt.data(),prompt.size(),input.data(),count,true,true)==count,"tokenization");
        std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
        int position=0;Json tokens=Json::array();Json ranges=Json::array();
        for(unsigned i=0;i<region.settings.at("tokens").get<unsigned>();++i) {
            llama_batch_ext_clear(batch.get());
            for(auto token:input) {
                auto row=llama_batch_ext_add_token(batch.get(),0,token);
                require(row>=0 && llama_batch_ext_set_pos(batch.get(),row,&position),"invalid batch position");++position;
            }
            require(llama_batch_ext_set_output_logits(batch.get(),int(input.size())-1,true),"no output logits");
            region.active=true;
            require(!llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()),"decode failed");
            llama_synchronize(ctx.get());region.active=false;require(!region.current,"incomplete consumption");
            auto logits=llama_get_logits_ith(ctx.get(),-1);const int n=llama_vocab_n_tokens(vocab);
            require(logits && std::all_of(logits,logits+n,[](float v){return std::isfinite(v);}),"nonfinite logits");
            save(region.out/("logits-"+std::to_string(i)+".f32"),logits,n*sizeof(float));
            auto token=llama_token(std::max_element(logits,logits+n)-logits);tokens.push_back(token);input={token};
            auto memory=llama_get_memory(ctx.get());require(llama_memory_seq_pos_min(memory,0)==0 &&
                llama_memory_seq_pos_max(memory,0)==position-1,"invalid live KV range");ranges.push_back({0,position-1});
        }
        require(region.consumed>=tokens.size(),"configured tensor was not consumed");
        Json result={{"mode",region.mode},{"consumer_calls",region.consumed},{"tokens",tokens},{"kv_positions",ranges},
                     {"model_reads",region.reads},{"vocab_size",llama_vocab_n_tokens(vocab)}};
        if(region.session) result["source"]=Json::parse(ra_source_stats(region.session));
        std::ofstream(region.out/"model.json")<<result.dump(2);
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
