#include "session.hpp"
namespace gpu_ra {
using namespace hbf_eventlab;
RuntimeSession::RuntimeSession(MediaSettings settings,U64 base,Bytes input,std::size_t tickets,
                               std::size_t units,bool audit,bool observe)
    :base_(base),size_(input.size()),limit_(tickets),fragment_limit_(units) {
    if(settings.time.is_null() || settings.time.at("arrival_source")!="logical_dependencies" ||
       !limit_ || !fragment_limit_ || !size_ || base_%dlu_bytes)
        throw std::invalid_argument("missing time, image or admission contract");
    if(observe) {
        data_=std::make_unique<SelectedImage>(settings,base,std::move(input),limit_,audit);
        settings.data_port=data_.get();
    } else if(settings.data_mode!="timing_only") throw std::invalid_argument("data delivery requires source observations");
    timing_=std::make_unique<ConfiguredMedia>(std::move(settings));
    timing_->preload(base,checked_mul(checked_add(size_,dlu_bytes-1)/dlu_bytes,dlu_bytes));
    timing_->begin_reads();
}
std::optional<RuntimeSession::U64> RuntimeSession::try_submit(U64 address,U64 bytes,U64 arrival,std::optional<U64> expected) {
    const auto end=checked_add(address,bytes);
    if(!bytes || address<base_ || end-base_>size_ || arrival<now())
        throw std::invalid_argument("read outside frozen image or before frontier");
    const U64 units=(end-1)/host_unit_bytes-address/host_unit_bytes+1;
    if(units>fragment_limit_) throw std::length_error("parent exceeds admission capacity");
    if(active_.size()==limit_ || units>fragment_limit_-reserved_units_) {++refused_;return {};}
    const auto id=checked_add(serial_,1);
    if(data_ && !data_->reserve(id)) {++refused_;return {};}
    active_.emplace(id,Request{address,bytes,arrival,units});
    try {
        timing_->enqueue(id,arrival,address,bytes,expected);
    } catch(...) {
        active_.erase(id); if(data_) data_->discard(id); throw;
    }
    reserved_units_+=units;serial_=id;
    return id;
}
void RuntimeSession::cancel(U64 ticket) {
    auto& r=active_.at(ticket);
    if(r.cancelled) throw std::logic_error("duplicate cancellation");
    r.cancelled=true;++cancelled_;
}
RuntimeSession::Result RuntimeSession::resolve(U64 ticket) {
    const auto request=active_.at(ticket);
    timing_->wait_parent(ticket);
    const auto parent=timing_->completions().at(ticket);
    Result result{request.issued,parent.at,parent.success,request.cancelled,{}};
    const auto release=[&] {
        if(data_) data_->discard(ticket);
        timing_->retire(ticket);active_.erase(ticket);reserved_units_-=request.units;
    };
    try {
        if(data_ && result.success && !result.cancelled) result.payload=data_->payload(ticket,request.address,request.bytes);
    } catch(...) {release();throw;}
    release();
    return result;
}
nlohmann::json RuntimeSession::snapshot() const {
    auto j=timing_->result();
    j["pending_parents"]=active_.size(); j["admission_refusals"]=refused_; j["cancelled"]=cancelled_;
    j["pending_dlus"]=timing_->device().activity().pending_dlus;
    if(data_) { j["data"]=data_->summary();j["selections"]=data_->trace(); }
    return j;
}
}
