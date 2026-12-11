#pragma once
#include "selected_image.hpp"
namespace gpu_ra {
class RuntimeSession {
public:
    using U64=std::uint64_t;
    using Bytes=SelectedImage::Bytes;
    struct Result { U64 issued,completed; bool success,cancelled; Bytes payload; };
    RuntimeSession(MediaSettings,U64 base,Bytes input,std::size_t ticket_limit,std::size_t fragment_limit,bool audit,bool observe);
    std::optional<U64> try_submit(U64 address,U64 bytes,U64 arrival,std::optional<U64> expected={});
    void cancel(U64 ticket);
    Result resolve(U64 ticket);
    void advance(U64 tick) { timing_->advance_compute(tick); }
    U64 now() const { return timing_->now(); }
    nlohmann::json snapshot() const;
private:
    struct Request { U64 address,bytes,issued,units; bool cancelled=false; };
    U64 base_,size_,limit_,fragment_limit_,reserved_units_=0,serial_=0,refused_=0,cancelled_=0;
    std::map<U64,Request> active_;
    std::unique_ptr<SelectedImage> data_;
    std::unique_ptr<ConfiguredMedia> timing_;
};
}
