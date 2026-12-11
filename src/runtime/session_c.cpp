#include "session.hpp"
#include <cstring>
#include <fstream>
#include <limits>

namespace {
using Session=gpu_ra::RuntimeSession;
using U64=Session::U64;
thread_local std::string error_text,response;
template<class F> int call(F action) {
    try {action();error_text.clear();return 0;}
    catch(const std::exception& e) {error_text=e.what();return -1;}
}
}
extern "C" {
const char* ra_source_error() {return error_text.c_str();}
int ra_source_open(const char* path,const std::uint8_t* bytes,U64 size,void** handle) {
    return call([&] {
        if(!path || !bytes || !size || !handle) throw std::invalid_argument("missing source session or image");
        *handle=nullptr;
        const auto file=std::filesystem::u8path(path);
        std::ifstream in(file);const auto j=nlohmann::json::parse(in);
        auto media=gpu_ra::read_media_settings(j,file.parent_path());
        const auto& scope=j.at("workload");
        if(scope.at("semantics")!="immutable_image_v1" || scope.at("bytes")!=size ||
           scope.at("object").get<std::string>().empty()) throw std::invalid_argument("invalid workload manifest");
        auto session=std::make_unique<Session>(std::move(media),scope.at("global_base").get<U64>(),
            Session::Bytes(bytes,bytes+size),j.at("ticket_limit").get<U64>(),j.at("fragment_limit").get<U64>(),
            j.value("record_selections",false),j.value("observe_sources",true));
        *handle=session.release();
    });
}
void ra_source_close(void* handle) {delete static_cast<Session*>(handle);}
int ra_source_now(void* handle,U64* value) {
    return call([&]{*value=static_cast<Session*>(handle)->now();});
}
int ra_source_advance(void* handle,U64 tick) {
    return call([&]{static_cast<Session*>(handle)->advance(tick);});
}
int ra_source_submit(void* handle,U64 address,U64 bytes,U64 arrival,int mismatch,U64* ticket) {
    return call([&] {
        auto id=static_cast<Session*>(handle)->try_submit(address,bytes,arrival,mismatch?
            std::optional<U64>(std::numeric_limits<U64>::max()):std::nullopt);
        *ticket=id.value_or(0);
    });
}
int ra_source_cancel(void* handle,U64 ticket) {
    return call([&]{static_cast<Session*>(handle)->cancel(ticket);});
}
int ra_source_resolve(void* handle,U64 ticket,std::uint8_t* destination,U64 capacity,
                      U64* completed,U64* returned,int* success) {
    return call([&] {
        *returned=0;*success=0;
        auto result=static_cast<Session*>(handle)->resolve(ticket);
        *completed=result.completed;
        if(result.cancelled || !result.success) return;
        if(result.payload.size()>capacity || (!result.payload.empty() && !destination))
            throw std::length_error("invalid destination buffer");
        if(!result.payload.empty()) std::memcpy(destination,result.payload.data(),result.payload.size());
        *returned=result.payload.size();*success=1;
    });
}
const char* ra_source_stats(void* handle) {
    if(call([&]{response=static_cast<Session*>(handle)->snapshot().dump();})!=0) return nullptr;
    return response.c_str();
}
}
