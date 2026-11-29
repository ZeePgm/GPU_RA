#pragma once
#include <cstddef>
#include <cstdint>

#if defined(_WIN32) && defined(GPU_RA_DEVICE_BUILD)
#define GPU_RA_DEVICE_API __declspec(dllexport)
#elif defined(_WIN32)
#define GPU_RA_DEVICE_API __declspec(dllimport)
#else
#define GPU_RA_DEVICE_API
#endif

namespace page_service {
struct PlatformConfig {
    unsigned pages_per_block, blocks_per_bank;
    std::uint64_t max_events;
};
struct TraceOptions {
    const wchar_t* directory;
    const char* identity;
    std::uint64_t payload_budget;
    std::uint32_t chunk_records;
};
struct TraceResult {
    bool complete;
    std::uint64_t records, bytes;
    char error[256];
};
struct PhaseResult {
    std::uint64_t requests, model_begin_ps, model_end_ps, observed_device_bytes, observed_d2h_bytes;
    double medium_init_ms, host_service_ms;
};
struct RangeSpec {
    const void* base;
    std::uint64_t bytes, logical;
    std::uint32_t retain_words;
};
}

extern "C" {
GPU_RA_DEVICE_API int gpu_ra_media_begin(const page_service::RangeSpec*, std::size_t, page_service::PlatformConfig, const page_service::TraceOptions* = nullptr);
GPU_RA_DEVICE_API int gpu_ra_media_finish(page_service::TraceResult*);
GPU_RA_DEVICE_API int gpu_ra_media_end(unsigned step, const wchar_t* detail_directory,
    const wchar_t* validation_directory, page_service::PhaseResult*);
GPU_RA_DEVICE_API const char* gpu_ra_media_variant();
GPU_RA_DEVICE_API int gpu_ra_convert_f16(const void*, float*, std::int64_t);

GPU_RA_DEVICE_API int gpu_ra_begin_epoch();
GPU_RA_DEVICE_API int gpu_ra_abort_media();
}
