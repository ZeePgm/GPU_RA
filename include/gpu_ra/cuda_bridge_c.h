#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct gpu_ra_cuda_args_v1 {
    uint32_t abi_version, struct_size;
    const char* json;
} gpu_ra_cuda_args_v1;
typedef struct gpu_ra_cuda_tensors_v1 {
    uint32_t abi_version, struct_size;
    const void *weight, *indices;
    void *output, *stream;
    uint64_t tokens, columns, generation;
    const char *storage_id;
} gpu_ra_cuda_tensors_v1;
/* Output strings are owned by this thread until its next bridge call. */
int gpu_ra_cuda_open_v1(const gpu_ra_cuda_args_v1*, void** session, const char** result);
int gpu_ra_cuda_call_v1(void* session, const gpu_ra_cuda_args_v1*, const char** result);
int gpu_ra_cuda_embedding_v1(void* session, const gpu_ra_cuda_tensors_v1*, const char** result);
int gpu_ra_cuda_close_v1(void* session, const char** result);
int gpu_ra_cuda_offline_v1(const gpu_ra_cuda_args_v1*, const char** result);
#ifdef __cplusplus
}
#endif
