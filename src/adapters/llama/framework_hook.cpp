#include "gpu_ra_hook.h"
#include <atomic>
#include <mutex>
namespace {
std::mutex binding_lock;
std::atomic<gpu_ra_dispatch_fn> handler{nullptr};
void* context=nullptr;
}
// One model/session owns the binding. The adapter synchronizes before detach.
extern "C" int gpu_ra_bind_dispatch(gpu_ra_dispatch_fn fn,void* user) {
    std::lock_guard<std::mutex> lock(binding_lock);
    if(fn && handler.load(std::memory_order_acquire)) return 1;
    if(!fn) { handler.store(nullptr,std::memory_order_release); context=nullptr; return 0; }
    context=user;
    handler.store(fn,std::memory_order_release);
    return 0;
}
extern "C" int gpu_ra_emit_dispatch(const gpu_ra_dispatch* e) {
    auto fn=handler.load(std::memory_order_acquire);
    return fn ? fn(context,e) : 0;
}
