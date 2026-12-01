#pragma once
#include "media_backend.hpp"
#include "target_clock.hpp"
namespace gpu_ra {
inline core::Json tile_evidence_fixture(const core::Json& cfg,const std::filesystem::path& output){
    using namespace core;
    auto opts=backend_options({cfg.at("pages_per_block").get<unsigned>(),cfg.at("blocks_per_bank").get<unsigned>(),cfg.at("max_events_per_batch").get<U64>()});opts.target_parent_yield=true;
    hbflab::TimingBackend backend(opts);reserve_layout(backend,opts,{{0,8192}});const auto origin=backend.target_frontier();
    TraceOptions trace;trace.directory=output;trace.run="ptx-target-cold-reuse-fixture";trace.chunk=9;
    trace.header={{"clock","ptx_serial_tile_target_v1"},{"storage","embedding"},{"logical","0"},{"valid","8192"},{"source_site","17"},
        {"origin_ps",std::to_string(origin.tick)},{"origin_backend",{{"causal_continuation",origin.causal_continuation},{"host_drained",origin.host_drained},
          {"device_drained",origin.device_drained},{"next_event_ps",origin.next_event?Json(std::to_string(*origin.next_event)):Json(nullptr)}}},
        {"media",{{"pages_per_block",std::to_string(opts.geometry.pages_per_block)},{"blocks_per_bank",std::to_string(opts.geometry.blocks_per_bank)},
             {"max_events",std::to_string(opts.max_events_per_batch)}}},{"tile_plan",Json::array()},{"costs",Json::array()}};
    std::vector<CostRow> rows;std::vector<std::vector<Tile>> epochs;
    for(U64 epoch=1;epoch<=2;++epoch){
        const auto indices=epoch==1?std::vector<U64>{0,0,32}:std::vector<U64>{0};
        auto plan=embedding_tiles("embedding",64,128,8192,1,indices);
        Json geometry={{"epoch",std::to_string(epoch)},{"storage","embedding"},{"columns","64"},{"row_stride","128"},
                       {"indices",Json::array()},{"tiles",Json::array()}};
        for(const auto index:indices) geometry["indices"].push_back(std::to_string(index));
        for(auto& t:plan){t.id=std::to_string(epoch)+"/"+t.id;rows.push_back({t.id,5000,true});
            geometry["tiles"].push_back({{"id",t.id},{"t",std::to_string(t.token)},{"c",std::to_string(t.first)},{"n",std::to_string(t.lanes)},
                {"offset",std::to_string(t.offset)},{"page",std::to_string(t.page)},{"generation","1"}});
            trace.header["costs"].push_back({{"boundary",t.id},{"cost_ps","5000"},{"tile",true}});
        }
        trace.header["tile_plan"].push_back(geometry);epochs.push_back(std::move(plan));
    }
    TargetClock clock(origin.tick,rows,[&](U64 t){backend.advance_target_compute_to(t);},std::make_shared<Evidence>(std::move(trace)),false);
    U64 parent=0;
    for(size_t n=0;n<epochs.size();++n){
        clock.begin(n+1);clock.before_consumer("getrows/"+std::to_string(n+1),n+1);
        for(const auto& t:epochs[n]){
            const auto key=t.storage+"/1/"+std::to_string(t.page);clock.arm(t);
            if(!clock.ready(key)){
                const auto offered=clock.now(),logical=t.page*4096;
                clock.trigger(key,offered,{{"logical",std::to_string(logical)},{"valid_bytes","4096"},{"service_bytes","4096"},{"source_site","17"}});
                auto actual=backend.target_read(++parent,offered,logical,4096);
                if(actual.status!=hbflab::Status::Ok) fail("MISSING_COMPLETION",6);
                clock.completion(actual.end_ps,actual.end_ps,backend.now_ps());clock.publish(key);
            }else clock.launch();
            clock.dependency(key,n+1);clock.done(t.id);
        }
        clock.after_consumer(n+1);clock.end();
    }
    backend.finish_target();clock.run_end(backend.now_ps());
    return {{"status","passed"},{"target",clock.result(true)},{"hashes",clock.hashes()}};
}
}
