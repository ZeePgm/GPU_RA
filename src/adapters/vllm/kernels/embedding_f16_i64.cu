#include <cuda_runtime.h>
#include <cstdint>

extern "C" {
__device__ void* gpu_ra_target_tile_gate = nullptr;

__global__ void vllm_embedding_f16_i64(const std::uint16_t* weight, const std::int64_t* indices,
                                       std::uint16_t* output, std::uint64_t occurrence,
                                       std::uint64_t column, std::uint64_t columns, unsigned lanes) {
    unsigned lane = threadIdx.x;
    if (lane >= lanes) return;
    auto row = indices[occurrence];
    auto position = column + lane;
    output[occurrence * columns + position] = weight[row * columns + position];
}

cudaError_t vllm_set_tile_gate(void* gate) {
    return cudaMemcpyToSymbol(gpu_ra_target_tile_gate, &gate, sizeof(gate));
}

const void* vllm_embedding_function() {
    return reinterpret_cast<const void*>(vllm_embedding_f16_i64);
}

cudaError_t vllm_launch_tile(const void* weight, const void* ids, void* output, std::uint64_t occurrence,
                             std::uint64_t column, std::uint64_t columns, unsigned lanes, cudaStream_t stream) {
    vllm_embedding_f16_i64<<<1,32,0,stream>>>(static_cast<const std::uint16_t*>(weight),
        static_cast<const std::int64_t*>(ids), static_cast<std::uint16_t*>(output), occurrence, column, columns, lanes);
    return cudaGetLastError();
}
}
