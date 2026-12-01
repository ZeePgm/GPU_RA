#include "tile_owner.hpp"
#include "tile_gate.hpp"
#include "media_backend.hpp"
#include "budget_log.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#ifdef _WIN32
#include <intrin.h>
#endif

extern "C" cudaError_t gpu_ra_set_target_tile(void*);
namespace gpu_ra {
namespace {
using namespace std::chrono;
using Steady=steady_clock;
using core::Json;
using U64=core::U64;
void checked(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
unsigned acquire(const std::uint32_t* x) {
#ifdef _WIN32
    return static_cast<unsigned>(_InterlockedCompareExchange(reinterpret_cast<volatile long*>(const_cast<std::uint32_t*>(x)),0,0));
#else
    return __atomic_load_n(x,__ATOMIC_ACQUIRE);
#endif
}
void release(std::uint32_t* x,unsigned value) {
#ifdef _WIN32
    _InterlockedExchange(reinterpret_cast<volatile long*>(x),value);
#else
    __atomic_store_n(x,value,__ATOMIC_RELEASE);
#endif
}
}
struct TileOwner::Impl {
    page_service::TileGate* gate=nullptr;
    cudaEvent_t event=nullptr;
    std::atomic<bool> event_recorded{false};
    std::mutex mutex;
    std::condition_variable wake;
    std::function<void()> command;
    bool exiting=false,probe,bound=false;
    std::thread worker;
    std::exception_ptr failure;
    std::unique_ptr<hbflab::TimingBackend> backend;
    std::unique_ptr<BudgetLog> budget;
    std::unique_ptr<core::TargetClock> clock;
    const U64 address,bytes,logical,site,hold;
    std::string storage,key,mutation;
    U64 ordinal=0,epoch=0,parents=0,writes=0,reads=0,peak_events=0,peak_rounds=0,max_interval=0;
    U64 origin=0,completed_tiles=0,expected_lanes=0,actual_lanes=0,successful_events=0,not_ready=0;
    bool active=false,launched=false;
    Json holds=Json::array(),initial=Json::object(),prefix=Json::array();
    Impl(const void* base,U64 size,U64 offset,std::string id,U64 source_site,U64 h,bool test):
        probe(test),address(reinterpret_cast<uintptr_t>(base)),bytes(size),logical(offset),site(source_site),hold(h),storage(std::move(id)) {}
    void loop() noexcept {
        for(;;) {
            std::function<void()> work;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if(!command && !exiting) {
                    if(active) wake.wait_for(lock,microseconds(20),[&]{return command || exiting;});
                    else wake.wait(lock,[&]{return command || exiting;});
                }
                if(exiting) return;
                work=std::move(command);
            }
            if(work) work();
            if(active && !failure && acquire(&gate->status)==page_service::requested) {
                try {service();}
                catch(...) {failure=std::current_exception();release(&gate->status,page_service::aborted);}
            }
        }
    }
    template<class Fn>void call(Fn&& fn) {
        std::packaged_task<void()> task([&]{if(failure) std::rethrow_exception(failure);fn();});
        auto done=task.get_future();
        {std::lock_guard<std::mutex> lock(mutex);if(command || exiting) core::fail("UNSUPPORTED_PTX_TARGET_EXECUTION",3);command=[&task]{task();};}
        wake.notify_one();done.get();
    }
    void publish() {
        gate->release_epoch=epoch;gate->release_generation=gate->generation;gate->release_ticket=ordinal;
        gate->release_page=gate->page;gate->release_base=core::add(address,core::multiply(gate->page,4096));
        release(&gate->status,page_service::released);
    }
    void service() {
        if(!active || gate->request_epoch!=epoch || gate->request_generation!=gate->generation ||
           gate->request_ticket!=ordinal || gate->request_page!=gate->page || gate->request_site!=site)
            core::fail("UNEXPECTED_PTX_REQUEST",6);
        const U64 offered=clock->now();
        if(mutation=="unexpected_request") clock->trigger(key+"/foreign",offered);
        clock->trigger(key,offered);launched=true;
        if(mutation=="early_ready") clock->publish(key);
        const auto r=backend->target_read(++parents,offered,core::add(logical,core::multiply(gate->page,4096)),4096);
        if(r.begin_ps!=offered || r.status!=hbflab::Status::Ok) core::fail("TARGET_ARRIVAL_MISMATCH",8);
        clock->completion(r.end_ps,r.end_ps,backend->now_ps());
        if(hold) {
            const auto start=Steady::now(),deadline=start+nanoseconds(hold);
            bool observed=false;
            while(Steady::now()<deadline) {
                if(probe && !observed && event_recorded.load(std::memory_order_acquire)) {
                    const auto query=cudaEventQuery(event);
                    if(query==cudaErrorNotReady) observed=true;else checked(query);
                }
                std::this_thread::sleep_until(std::min(deadline,Steady::now()+microseconds(150)));
            }
            if(observed) ++not_ready;
            holds.push_back({{"ticket",std::to_string(ordinal)},{"requested_ns",std::to_string(hold)},
                {"observed_ns",std::to_string(duration_cast<nanoseconds>(Steady::now()-start).count())},{"event_not_ready",observed}});
        }
        clock->publish(key);publish();
    }
    void initialize(page_service::PlatformConfig cfg,std::vector<core::CostRow> rows,const std::filesystem::path& evidence) {
        if(!address || !bytes || (hold && hold!=20000000)) core::fail("UNSUPPORTED_PTX_TARGET_EXECUTION",3);
        checked(cudaHostAlloc(&gate,sizeof(*gate),cudaHostAllocMapped));*gate={};
        void* device=nullptr;checked(cudaHostGetDevicePointer(&device,gate,0));
        if(probe) checked(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
        checked(gpu_ra_set_target_tile(device));bound=true;
        worker=std::thread([this]{loop();});
        call([&] {
            checked(cudaSetDevice(0));
            if(!evidence.empty()) budget=std::make_unique<BudgetLog>(evidence,std::vector<page_service::RangeSpec>{{reinterpret_cast<const void*>(address),bytes,logical,0}});
            auto opts=backend_options(cfg);opts.target_parent_yield=true;
            opts.budget_observer=[this](const hbflab::BudgetInterval& i) {
                if(budget) budget->observe(i);
                if(i.status!="completed" || i.end>i.ceiling || i.peak_events>100000 || i.peak_rounds>100000)
                    core::fail("BACKEND_BUDGET_FAILURE",6);
                peak_events=std::max<U64>(peak_events,i.peak_events);peak_rounds=std::max<U64>(peak_rounds,i.peak_rounds);
                max_interval=std::max<U64>(max_interval,i.end-i.start);
                if(i.reason=="target_read") ++reads;
                if(i.reason=="initialization_write") {
                    ++writes;
                    if(prefix.size()<256) prefix.push_back({{"ordinal",std::to_string(writes)},{"start",std::to_string(i.start)},
                        {"end",std::to_string(i.end)},{"ceiling",std::to_string(i.ceiling)}});
                }
            };
            backend=std::make_unique<hbflab::TimingBackend>(opts);
            reserve_layout(*backend,opts,{{logical,bytes}});
            const auto f=backend->target_frontier();origin=f.tick;
            initial={{"causal_continuation",f.causal_continuation},{"host_drained",f.host_drained},{"device_drained",f.device_drained},
                {"next_event_ps",f.next_event?Json(std::to_string(*f.next_event)):Json(nullptr)}};
            clock=std::make_unique<core::TargetClock>(origin,std::move(rows),[this](U64 t){backend->advance_target_compute_to(t);});
        });
    }
    ~Impl() {
        if(gate) release(&gate->status,page_service::aborted);
        {std::lock_guard<std::mutex> lock(mutex);exiting=true;}
        wake.notify_one();if(worker.joinable()) worker.join();
        if(bound) {cudaDeviceSynchronize();gpu_ra_set_target_tile(nullptr);}
        if(event) cudaEventDestroy(event);
        if(gate) cudaFreeHost(gate);
    }
};
TileOwner::TileOwner(const void* b,U64 n,U64 logical,std::string id,page_service::PlatformConfig cfg,
                     std::vector<core::CostRow> rows,U64 site,U64 hold,bool probe,std::filesystem::path evidence):
    s_(std::make_unique<Impl>(b,n,logical,std::move(id),site,hold,probe)) {s_->initialize(cfg,std::move(rows),evidence);}
TileOwner::~TileOwner()=default;
void TileOwner::begin(U64 e){auto& s=*s_;s.call([&]{s.clock->begin(e);s.epoch=e;});}
void TileOwner::compute(const std::string& row){auto& s=*s_;s.call([&]{s.clock->compute(row);});}
void TileOwner::arm(const core::Tile& planned) {
    auto& s=*s_;s.call([&] {
        if(s.active) core::fail("UNSUPPORTED_PTX_TARGET_EXECUTION",3);
        if(planned.storage!=s.storage || core::add(planned.offset,2*planned.lanes)>s.bytes) core::fail("TILE_PLAN_MISMATCH",8);
        s.clock->arm(planned);s.active=true;s.launched=false;++s.ordinal;
        s.key=s.storage+"/"+std::to_string(planned.generation)+"/"+std::to_string(planned.page);
        s.event_recorded.store(false,std::memory_order_release);*s.gate={};
        s.gate->base=s.address;s.gate->bytes=s.bytes;s.gate->offset=planned.offset;s.gate->page=planned.page;
        s.gate->epoch=s.epoch;s.gate->generation=planned.generation;s.gate->ticket=s.ordinal;s.gate->lanes=planned.lanes;
        s.expected_lanes=core::add(s.expected_lanes,planned.lanes);
        if(s.clock->ready(s.key) || s.mutation=="missing_first_touch_request") s.publish();
        else release(&s.gate->status,page_service::armed);
    });
}
void TileOwner::submitted(void* stream) {
    auto& s=*s_;
    if(s.probe) {checked(cudaEventRecord(s.event,static_cast<cudaStream_t>(stream)));s.event_recorded.store(true,std::memory_order_release);}
}
void TileOwner::done(const std::string& row) {
    auto& s=*s_;
    if(s.probe) checked(cudaEventQuery(s.event));
    s.call([&] {
        if(acquire(&s.gate->fault)==2) core::fail("PTX_DEPENDENCY_PROBE_INCOMPLETE",9);
        if(acquire(&s.gate->fault)) core::fail("TILE_PLAN_MISMATCH",8);
        if(!s.active || !s.clock->ready(s.key) || acquire(&s.gate->status)!=page_service::released) core::fail("MISSING_PTX_REQUEST",6);
        if(!s.launched) s.clock->launch();
        if(s.gate->actual_loads!=s.gate->lanes) core::fail("TILE_PLAN_MISMATCH",8);
        s.actual_lanes=core::add(s.actual_lanes,s.gate->actual_loads);
        s.clock->dependency(s.key,s.epoch);s.clock->done(row);s.active=false;++s.completed_tiles;
        if(s.probe) ++s.successful_events;
    });
}
void TileOwner::end(){auto& s=*s_;s.call([&]{s.clock->end();});}
void TileOwner::fixture_fault(std::string mutation) {
    auto& s=*s_;s.call([&]{if(!s.probe || s.ordinal) core::fail("TILE_LIFECYCLE_MISMATCH",8);s.mutation=std::move(mutation);});
}
core::Json TileOwner::fault_state() const {
    const auto& s=*s_;return {{"actual_loads",std::to_string(acquire(&s.gate->actual_loads))},
        {"device_fault",std::to_string(acquire(&s.gate->fault))},{"ticket",std::to_string(s.ordinal)}};
}
core::Json TileOwner::finish(){
    auto& s=*s_;core::Json out;s.call([&] {
        auto result=s.clock->result(true);s.backend->finish_target();
        if(s.reads!=s.parents || s.actual_lanes!=s.expected_lanes) core::fail("MISSING_SERVICE_EVIDENCE",6);
        if(s.probe && s.hold && (!s.not_ready || s.successful_events!=s.completed_tiles)) core::fail("PTX_DEPENDENCY_PROBE_INCOMPLETE",9);
        out={{"target",result},{"events",s.clock->events()},{"semantic_sha256",core::hash(s.clock->events())},{"holds",s.holds},
             {"tiles",std::to_string(s.completed_tiles)},{"actual_source_loads",std::to_string(s.actual_lanes)},
             {"event_not_ready",std::to_string(s.not_ready)},{"events_complete",std::to_string(s.successful_events)},
             {"origin_ps",std::to_string(s.origin)},{"terminal_tick_ps",std::to_string(s.backend->now_ps())},
             {"origin_state",s.initial},{"initialization_writes",std::to_string(s.writes)},{"budget_prefix",s.prefix},
             {"max_interval_events",std::to_string(s.max_interval)},{"peak_events_per_tick",std::to_string(s.peak_events)},
             {"peak_rounds_per_tick",std::to_string(s.peak_rounds)}};
    });return out;
}
}
