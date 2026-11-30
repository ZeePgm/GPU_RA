# GPU_RA

[简体中文](README.zh-CN.md)

**GPU_RA is a companion project built on HBF-EventLab. It brings High Bandwidth Flash (HBF) access timing into large language model inference on a real GPU.** HBF-EventLab simulates each read from admission through scheduling to completion. GPU_RA runs the model with llama.cpp and connects those completion events to the CUDA operations that consume the weights. This lets you trace which weights an inference request reads and which computations wait for those reads. [HBF-EventLab upstream repository](https://github.com/sjtu-epcc/HBF-EventLab)

## Related work

HBF-EventLab implements a transaction-level discrete-event model based on the OCP HBF specification. It lets researchers study how host requests, device resources and scheduling policies affect access latency. The paper also combines measured GPU activity with simulated HBF access delays to estimate time to first token and time per output token. GPU_RA uses this simulation backend to make individual weight accesses wait for completion during inference. [HBF-EventLab paper](https://arxiv.org/abs/2611.19861)

SlugLab's HBFSim studies how HBF timing, capacity and thermal effects influence inference workloads on a real GPU. GPU_RA focuses on the dependency between a weight read and the CUDA operation that consumes it, and records the requests for independent replay. [SlugLab/HBFSim](https://github.com/SlugLab/HBFSim)

## How GPU_RA connects to inference

The default adapter rewrites the PTX of CUDA kernels at compile time. During inference, the first load from a registered 4 KiB weight page triggers an HBF read and waits for it to complete. Subsequent loads from that page reuse the completion within the same prefill or decode step. Weights stay in their original GPU allocations, and the KV cache uses native F16.

| Adapter | When computation resumes | Current coverage |
| --- | --- | --- |
| **PTX page access** `ptx` | The kernel proceeds with the load once the first read of its weight page completes. | All 311 weight tensors in the supported Qwen3 graph, across type conversion, matrix-vector multiplication, broadcasting and row gathering. |
| **Whole-matrix read gate** `matrix` | A matrix multiplication can start once all 4 KiB subrequests for its weight matrix have completed. | The gate, up and down projections in feed-forward layer 10. |
| **Read-only weight publication** `publish` | CUDA reads the weights in 512-byte units, assembles the matrix and writes it back to its original GPU allocation before the consumer runs. | The same three projections, with byte-for-byte verification of each published matrix. |

## Quick start

### Linux x86_64 · RTX 6000 Ada

The Linux build on this branch targets SM 8.9 and uses GCC, GNU Make, CMake, CUDA 13.2 with CUPTI, Git, Python 3.11+ and PowerShell 7. Run these commands from the repository root. A user-local PowerShell installation can be invoked by its full path.

```bash
pwsh -NoProfile -File scripts/build.ps1 -CudaRoot /usr/local/cuda -Jobs 8
./build/install/gpu-ra capabilities
./build/install/gpu-ra check-protocol ./runs/protocol
./build/install/gpu-ra replay --trace ./runs/protocol
./build/install/gpu-ra run --method matrix --model ./models/Qwen3-0.6B-F16.gguf \
  --prompt-file ./examples/prompt.txt --max-new-tokens 1 --media-config ./configs/matrix.ini
```

For the default PTX method, omit `--method` and use `configs/ptx.json`. Run `pwsh -NoProfile -File scripts/verify.ps1 -Output ./runs/model-check -Model ./models/Qwen3-0.6B-F16.gguf` for the full model checks. Use fresh recording and verification directories. [Checkpoint identity and preparation](docs/checkpoint.md)

### Windows x64 · RTX 5070

The verified configuration uses Windows x64, an RTX 5070 and CUDA Toolkit 13.0.2. The build requires CUPTI, Visual Studio 2022 C++ Build Tools with CMake and Ninja, Git, PowerShell 7 and Python 3.11 or later.

```powershell
git clone https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH

$gpu = './build/install/gpu-ra.ps1'
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

The protocol check runs on the GPU and reads two weight pages in each of three epochs. Replay should reproduce all six reads and the same final media clock. Once you have the supported Qwen3-0.6B F16 GGUF, use the same entry point to run the model. [Prepare the checkpoint](docs/checkpoint.md) · [Run options and examples](docs/usage.md)

## Verification results

On the included 44-token prompt, all three adapters generated the same token. All 151,936 output logits matched each adapter's native CUDA reference byte for byte. The default PTX adapter served 291,152 first-touch page reads. A separate process replayed the trace, reproduced every read completion and reached the same final media clock. The full KV state from inference also matched the native reference. [Validation report](docs/validation.md) · [Upstream revisions and licenses](THIRD_PARTY_NOTICES.md)
