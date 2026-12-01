#pragma once
#include "target_clock.hpp"
#include <filesystem>
#include <memory>

namespace gpu_ra::core {
struct RegionBinding {std::string id;U64 logical,valid,generation;};
class RegionSession {
public:
    RegionSession(const std::filesystem::path& config,std::vector<RegionBinding>,std::vector<CostRow>,U64 hold_ns,TraceOptions trace={});
    ~RegionSession();
    U64 origin() const;
    Json snapshot() const;
    void begin(U64 epoch);
    void compute(const std::string& boundary);
    U64 admit(const std::string& occurrence,const std::vector<std::string>& storage);
    void complete(U64 ticket);
    bool permitted(const std::string& storage) const;
    void end();
    Json finish();
private:
    struct Impl;
    std::unique_ptr<Impl> s_;
};
}
