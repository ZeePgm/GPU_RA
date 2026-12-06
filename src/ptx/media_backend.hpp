#pragma once
#include "page_service.hpp"
#include "hbflab/backend.hpp"
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpu_ra {
enum class ReservationLayout { block_groups, selected_pages };
inline constexpr char selected_page_layout[] = "selected_pages_v1";
inline hbflab::BackendOptions backend_options(const page_service::PlatformConfig& cfg) {
    hbflab::BackendOptions options;
    options.geometry.pages_per_block=cfg.pages_per_block;
    options.geometry.blocks_per_bank=cfg.blocks_per_bank;
    options.max_events_per_batch=cfg.max_events;
    options.resident_fragments=256;
    options.direct_device_transactions=true;
    options.coalesce_capacity_feedback=true;
    return options;
}
inline void reserve_layout(hbflab::TimingBackend& backend,const hbflab::BackendOptions& options,
                           const std::vector<std::pair<uint64_t,uint64_t>>& layout,
                           ReservationLayout policy=ReservationLayout::block_groups) {
    uint64_t next=0, group=uint64_t(options.geometry.block_group_dlus())*4096;
    const bool exact=policy==ReservationLayout::selected_pages;
    if(exact && layout.size()!=1) throw std::runtime_error("selected page layout requires one range");
    for(auto [logical,bytes]:layout) {
        if(logical<next || logical%group || !bytes || bytes>UINT64_MAX-(group-1)) throw std::runtime_error("invalid media layout");
        if(exact && bytes%4096) throw std::runtime_error("selected range must comprise whole pages");
        const auto reserved=exact ? bytes : (bytes+group-1)/group*group;
        if(logical>UINT64_MAX-reserved) throw std::runtime_error("media layout overflow");
        if(logical>next) backend.reserve_gap(logical-next);
        const auto base=exact ? backend.reserve_selected_pages(reserved) : backend.reserve(reserved);
        if(base!=logical) throw std::runtime_error("media reservation mismatch");
        next=logical+reserved;
    }
    if(options.target_parent_yield) {
        const auto origin=backend.target_frontier();
        if(!origin.causal_continuation) throw std::runtime_error("TARGET_ADMISSION_FLOOR_CLOSED");
    } else if(!backend.drained()) throw std::runtime_error("media initialization did not drain");
}
template<class Complete>
void service_cohort(hbflab::TimingBackend& backend, const std::vector<hbflab::TimedRead>& reads, Complete complete) {
    if(reads.empty() || reads.size()>16) throw std::runtime_error("invalid cohort size");
    backend.begin_stream(16);
    for(std::size_t i=0;i<reads.size();++i) backend.submit_read(i+1,reads[i]);
    std::size_t finished=0;
    bool advanced;
    do {
        advanced=backend.advance_before(UINT64_MAX);
        for(const auto& item:backend.take_completed()) {
            if(!item.id || item.id>reads.size()) throw std::runtime_error("unknown completion");
            complete(std::size_t(item.id-1),item.result);
            ++finished;
        }
    } while(advanced);
    if(finished!=reads.size()) throw std::runtime_error("incomplete cohort");
    backend.end_stream();
}
}
