# Adapted for GPU_RA to build the runtime and tensor bridge libraries.
cmake_minimum_required(VERSION 3.20)
project(HBFEventLab VERSION 0.5.0 LANGUAGES CXX)
add_library(hbf_eventlab STATIC
    src/diagnostics/runtime_profile.cpp
    src/configuration/simulation_configuration.cpp
    src/host/host_configuration.cpp
    src/architecture/topology_configuration.cpp
    src/architecture/ucie_profile.cpp
    src/statistics/collector.cpp
    src/statistics/event_stream.cpp
    src/statistics/pending.cpp
    src/statistics/media.cpp
    src/statistics/reads.cpp
    src/host/global_request_splitter.cpp
    src/host/retention_store.cpp
    src/host/recovery_manager.cpp
    src/host/host_driver.cpp
    src/host/host_input.cpp
    src/host/host_indices.cpp
    src/host/host_storage.cpp
    src/host/write_retry.cpp
    src/runtime/simulation_runner.cpp
    src/runtime/simulation_session.cpp
    src/architecture/execution_configuration.cpp
    src/runtime/bank_cache.cpp
    src/runtime/device_driver.cpp
    src/architecture/device_description.cpp
    src/policies/reference_address_layout.cpp
    src/policies/round_robin_interleaver.cpp
    src/runtime/zone_mapping.cpp
    src/runtime/block_replacement.cpp
    src/runtime/capacity_retirement_coordinator.cpp
    src/runtime/nand_media_state.cpp
    src/runtime/write_path.cpp
    src/runtime/read_path.cpp
    src/runtime/command_admission.cpp
    src/runtime/admission_wait_registry.cpp
    src/runtime/write_assembly.cpp
    src/runtime/block_write_order.cpp
    src/infrastructure/event_queue.cpp
    src/policies/read_dispatch.cpp
)
add_library(HBFEventLab::core ALIAS hbf_eventlab)
target_include_directories(hbf_eventlab PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(hbf_eventlab PUBLIC cxx_std_17)
set_target_properties(hbf_eventlab PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(hbf_eventlab PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/EHsc>" PRIVATE /W4 /permissive-)
else()
    target_compile_options(hbf_eventlab PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(hbf_eventlab_tensor_bridge STATIC src/adapters/tensor_access_bridge.cpp)
add_library(HBFEventLab::tensor_bridge ALIAS hbf_eventlab_tensor_bridge)
target_link_libraries(hbf_eventlab_tensor_bridge PUBLIC HBFEventLab::core)
