# Third-party notices

| Component | Pinned upstream source | License |
| --- | --- | --- |
| llama.cpp and ggml | [ggml-org/llama.cpp, b3fa699](https://github.com/ggml-org/llama.cpp/tree/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9) | [MIT](licenses/llama.cpp.txt). Additional notices accompany the fetched upstream tree. |
| HBF-EventLab | [sjtu-epcc/HBF-EventLab, 8ccb1f3](https://github.com/sjtu-epcc/HBF-EventLab/tree/8ccb1f353630f893f761b017d621812b7b9d5bf2) | [Apache License 2.0](third_party/hbf-eventlab/LICENSE) |

GPU_RA fetches llama.cpp at the commit above. Its patch exposes read-only lookup of loaded tensors, selects a token-only input graph, and tiles conversion and matrix-vector launches on the PTX path. The patch is included for inspection. [llama.cpp changes](patches/llama-cuda.patch)

This distribution includes HBF-EventLab's core and tensor bridge. GPU_RA adapts their CMake targets and modifies the device driver and simulation session to support indexed active transaction lookup while preserving attempt order. The four modified runtime files carry a change notice. [Included HBF-EventLab source](third_party/hbf-eventlab)

Qwen3 weights are obtained separately under the model publisher's terms. CUDA, CUPTI and the Visual Studio toolchain are supplied by their respective vendors. [Qwen model and license](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
