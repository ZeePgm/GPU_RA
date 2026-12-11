#include "selected_image.hpp"
#include <algorithm>
#include <cstring>

namespace gpu_ra {
using namespace hbf_eventlab;
using namespace hbf_eventlab::data;

SelectedImage::Key SelectedImage::key(const PhysicalNandAddress& p,U64 epoch) {
    return {p.channel,p.die,p.bank,p.block,p.page,epoch};
}
SelectedImage::SelectedImage(const MediaSettings& settings,U64 base,Bytes bytes,std::size_t limit,bool audit)
    :mode_(settings.data_mode),path_(settings.store_path),limit_(limit),audit_(audit) {
    const auto resolved=resolved_media(settings);
    const auto& cfg=resolved.values();
    const auto& g=cfg.device.geometry;
    slots_=cfg.execution.bank_cache_pages_per_bank;
    banks_=checked_mul(checked_mul(g.host_channels,g.dies_per_channel),g.banks_per_die);
    if(!limit_) throw std::invalid_argument("empty ticket budget");
    add_object(base,std::move(bytes));
}
void SelectedImage::add_object(U64 base,Bytes bytes) {
    if(frozen_ || bytes.empty() || base%dlu_bytes) throw std::invalid_argument("invalid selected object");
    const auto end=checked_add(base,bytes.size());
    auto next=objects_.lower_bound(base);
    if(next!=objects_.end() && end>next->first) throw std::invalid_argument("selected objects overlap");
    if(next!=objects_.begin()) {
        const auto previous=std::prev(next);
        if(previous->second.size()>base-previous->first) throw std::invalid_argument("selected objects overlap");
    }
    objects_.emplace_hint(next,base,std::move(bytes));
}
void SelectedImage::freeze(const GpuRemappedInterleaver& mapping) {
    if(frozen_ || programmed_.empty()) throw std::logic_error("invalid immutable image boundary");
    if(mode_!="timing_only") {
        StoreConfig config;
        config.region_pages.at(static_cast<std::size_t>(StoreRegion::Nand))=programmed_.size();
        config.jobs=config.buffers=limit_;
        store_=open_byte_store(mode_=="ram_store"?"host-ram":"physical-ssd","Host",path_,config,
                               checked_mul(programmed_.size(),dlu_bytes));
    }
    for(const auto& [physical,dlu]:programmed_) {
        auto version=std::make_shared<Version>(Version{physical,{}});
        if(store_) {
            StoreWorkingPage page{}; // Explicit zero padding for peer and prefix pages.
            for(U64 off=0;off<dlu_bytes;off+=host_unit_bytes) {
                const U64 global=mapping.inverse({dlu.channel,LocalByteAddress{dlu.dlu.value*dlu_bytes+off}}).value;
                auto object=objects_.upper_bound(global);
                if(object==objects_.begin()) continue;
                --object;
                const auto offset=global-object->first;
                const auto& data=object->second;
                if(offset>=data.size()) continue;
                const auto count=std::min<U64>(host_unit_bytes,data.size()-offset);
                std::memcpy(page.data()+off,data.data()+offset,count);
            }
            auto extent=store_->allocate_writable(StoreRegion::Nand);
            if(!extent) throw std::runtime_error("immutable image extent budget exhausted");
            auto job=store_->try_write(*extent,page.data());
            if(!job) throw std::runtime_error("immutable image write admission failed");
            auto completion=store_->wait(*job);
            if(completion.status!=StoreStatus::Ok || completion.actual_bytes!=dlu_bytes)
                throw std::runtime_error("incomplete immutable image program");
            version->extent=std::move(*extent);
            preload_bytes_+=completion.actual_bytes;
        }
        versions_.emplace(physical,std::move(version));
    }
    objects_.clear();
    programmed_.clear();
    frozen_=true;
}
SelectedImage::Cached& SelectedImage::slot(const CacheFill& fill) {
    auto [it,inserted]=cache_slots_.try_emplace(fill.bank);
    if(inserted) it->second.resize(slots_);
    return it->second.at(fill.slot);
}
void SelectedImage::select(const StatReadSourceSelected& e) {
    if(e.bytes!=host_unit_bytes || e.selection_id<=last_selection_) throw std::logic_error("invalid selection ID or size");
    last_selection_=e.selection_id;
    const auto attempt_id=commands_.at(e.command);
    auto& a=attempts_.at(attempt_id);
    if(a.pin.selection) throw std::logic_error("duplicate selection on a read attempt");
    Pin pin;
    pin.selection=e.selection_id; pin.attempt=attempt_id;
    CacheFill fill{};
    const auto* nand=std::get_if<NandSourceIdentity>(&e.source);
    if(nand) {
        fill=nand->fill;
        if(!nand->written) {
            // Erased page has no publishable Host read; retain the selected identity.
            pin.version=std::make_shared<Version>(Version{key(nand->physical,nand->erase_epoch),{}});
        } else pin.version=versions_.at(key(nand->physical,nand->erase_epoch));
        slot(fill)={fill.generation,pin.version};
        pin.source_offset=nand->physical.byte_offset;
        ++nand_;
    } else if(const auto* cache=std::get_if<CacheSourceIdentity>(&e.source)) {
        fill=cache->fill;
        const auto& saved=slot(fill);
        if(!saved.version || saved.generation!=fill.generation) throw std::logic_error("retired cache generation");
        pin.version=saved.version; pin.source_offset=cache->page_byte_offset;
        ++cache_;
    } else throw std::logic_error("pending source in drained immutable measurement");
    if(pin.source_offset%host_unit_bytes || pin.source_offset>=dlu_bytes) throw std::logic_error("invalid selected offset");
    a.pin=pin; // Keep the actual extent alive before the model can run another event.
    if(audit_) trace_.push_back({e.selection_id,e.at.value,e.command.first,e.command.second.value,attempt_id,
        nand?"nand":"cache",pin.version->key,pin.source_offset,fill.bank.channel,fill.bank.die,fill.bank.bank,
        fill.slot,fill.generation.value,nand?nand->read_operation.value:0,nand?nand->written:true});
}
void SelectedImage::observe(const StatisticsEvent& event) {
    if(const auto* p=std::get_if<StatPageProgrammed>(&event)) {
        if(frozen_ || !programmed_.emplace(key(p->physical,p->erase_epoch),p->dlu).second)
            throw std::logic_error("unexpected program generation");
    }
    if(!frozen_) return;
    if(const auto* e=std::get_if<StatGlobalDefined>(&event)) {
        if(e->op!=Op::Read || !globals_.emplace(e->id.value,Global{}).second) throw std::logic_error("invalid immutable global");
    } else if(const auto* e=std::get_if<StatWorkDefined>(&event)) {
        works_.emplace(e->id.value,e->parent.value);
    } else if(const auto* e=std::get_if<StatAttemptStarted>(&event)) {
        CommandKey command{e->command.address.channel,e->command.id};
        if(!commands_.emplace(command,e->id.value).second) throw std::logic_error("overlapping command generation");
        attempts_.emplace(e->id.value,Attempt{command});
    } else if(const auto* e=std::get_if<StatAttemptLinked>(&event)) {
        if(e->work.size()!=1) throw std::logic_error("expected one Host read work per 64-byte key");
        auto& a=attempts_.at(e->id.value);
        a.work=e->work.front().value; a.global=works_.at(a.work);
    } else if(const auto* e=std::get_if<StatReadSourceSelected>(&event)) {
        select(*e);
    } else if(const auto* e=std::get_if<StatGlobalFinished>(&event)) {
        auto& g=globals_.at(e->id.value);
        g.finished=true; g.success=e->success;
        host_failed_+=!e->success;
    } else if(const auto* e=std::get_if<StatAttemptAssessed>(&event)) {
        auto it=attempts_.find(e->id.value);
        if(it==attempts_.end()) throw std::logic_error("missing stable read attempt");
        auto& a=it->second;
        if(e->success) {
            if(!a.pin.version) throw std::logic_error("successful read lacks a pinned selection");
            globals_.at(a.global).pin=std::move(a.pin);
        }
        commands_.erase(a.command); works_.erase(a.work); attempts_.erase(it);
    }
}
void SelectedImage::bind(U64 parent,U64 backend,U64 address,U64 bytes,bool merged) {
    // The controller emits every fanout of a Global contiguously. Retain the
    // Global for that fanout; each consumer independently owns its pinned extent.
    if(previous_global_ && previous_global_!=backend) globals_.erase(previous_global_);
    previous_global_=backend;
    const auto& g=globals_.at(backend);
    if(!g.finished) throw std::logic_error("consumer linked before final Host outcome");
    if(!g.success) return;
    auto& reservation=reservations_.at(parent);
    if(!g.pin.version || !bytes || address%host_unit_bytes+bytes>host_unit_bytes)
        throw std::logic_error("invalid consumer fragment");
    reservation.fragments.push_back({address,bytes,g.pin});
    ++mapped_;
    merged_+=merged;
}
bool SelectedImage::reserve(U64 ticket) {
    if(!frozen_ || reservations_.count(ticket)) throw std::logic_error("invalid ticket reservation");
    if(reservations_.size()==limit_) return false;
    Reservation r;
    if(store_) {
        r.lane=store_->try_reserve_lane();
        if(!r.lane) return false;
    }
    reservations_.emplace(ticket,std::move(r));
    return true;
}
void SelectedImage::discard(U64 ticket) {
    if(!reservations_.erase(ticket)) throw std::logic_error("stale ticket release");
    if(reservations_.empty() && previous_global_) {globals_.erase(previous_global_);previous_global_=0;}
}
SelectedImage::Bytes SelectedImage::payload(U64 ticket,U64 address,U64 bytes) {
    auto& r=reservations_.at(ticket);
    auto& fragments=r.fragments;
    std::sort(fragments.begin(),fragments.end(),[](const Fragment& a,const Fragment& b){return a.address<b.address;});
    U64 next=address;
    Bytes result(store_?bytes:0);
    StoreWorkingPage page;
    std::shared_ptr<const Version> resident;
    for(const auto& piece:fragments) {
        if(piece.address!=next || piece.bytes>bytes-(next-address)) throw std::logic_error("consumer coverage gap");
        if(store_) {
            if(resident!=piece.pin.version) {
                auto job=store_->try_read(*r.lane,piece.pin.version->extent);
                if(!job) throw std::runtime_error("reserved read lane unavailable");
                auto done=store_->wait(*job,page.data(),page.size());
                if(done.status!=StoreStatus::Ok || done.actual_bytes!=page.size())
                    throw std::runtime_error("failed or short DA read");
                io_bytes_+=done.actual_bytes;resident=piece.pin.version;
            }
            const U64 offset=piece.pin.source_offset+piece.address%host_unit_bytes;
            std::memcpy(result.data()+(next-address),page.data()+offset,piece.bytes);
        }
        next=checked_add(next,piece.bytes);
    }
    if(next-address!=bytes) throw std::logic_error("consumer payload incomplete");
    return result;
}
SelectedImage::Json SelectedImage::summary() const {
    return {{"data_mode",mode_},{"semantics","immutable_image_v1"},{"cache_backing","shared_immutable_extent"},
        {"cache_slots_per_bank",slots_},{"model_cache_budget_bytes",checked_mul(checked_mul(banks_,slots_),dlu_bytes)},
        {"physical_image_pages",versions_.size()},{"preload_store_bytes",preload_bytes_},{"external_read_bytes",io_bytes_},
        {"nand_selections",nand_},{"cache_selections",cache_},{"pinned_before_consumer_mapping",nand_+cache_},
        {"mapped_fragments",mapped_},{"merged_consumers",merged_},{"host_failures",host_failed_},
        {"outstanding_tickets",reservations_.size()},{"outstanding_attempts",attempts_.size()}};
}
}
