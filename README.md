# GPU_RA

[简体中文](README.zh-CN.md)

**GPU_RA is a companion project built on HBF-EventLab. It brings High Bandwidth Flash (HBF) access timing into large language model inference on a real GPU.** HBF-EventLab simulates each read from admission through scheduling to completion. GPU_RA runs the model with llama.cpp and connects those completion events to the CUDA operations that consume the weights. This lets you trace which weights an inference request reads and which computations wait for those reads. [HBF-EventLab upstream repository](https://github.com/sjtu-epcc/HBF-EventLab)

## How GPU_RA connects to inference

The default adapter rewrites the PTX of CUDA kernels at compile time. During inference, the first load from a registered 4 KiB weight page triggers an HBF read and waits for it to complete. Subsequent loads from that page reuse the completion within the same prefill or decode step. Weights stay in their original GPU allocations, and the KV cache uses native F16.

| Adapter | When computation resumes | Current coverage | Implementation and media config |
| --- | --- | --- | --- |
| **PTX page access** `ptx` | The kernel proceeds with the load once the first read of its weight page completes. | All 311 weight tensors in the supported Qwen3 graph, across type conversion, matrix-vector multiplication, broadcasting and row gathering. | [Page service](src/ptx/page_service.cu) · [ptx.json](configs/ptx.json) |
| **Whole-matrix read gate** `matrix` | A matrix multiplication can start once all 4 KiB subrequests for its weight matrix have completed. | The gate, up and down projections in feed-forward layer 10. | [Matrix gate](src/matrix/gate.hpp) · [matrix.ini](configs/matrix.ini) |
| **Read-only weight publication** `publish` | CUDA reads the weights in 512-byte units, assembles the matrix and writes it back to its original GPU allocation before the consumer runs. | The same three projections, with byte-for-byte verification of each published matrix. | [Publication adapter](src/publish/publish.cpp) · [publish.json](configs/publish.json) |

## Quick start

Both platforms use Git, Python 3.11+, PowerShell 7, CMake 3.24+ and a CUDA Toolkit with CUPTI.

| Verified host | GPU | CUDA Toolkit | Host build tools |
| --- | --- | --- | --- |
| Ubuntu 24.04.5 x86_64 | RTX 6000 Ada, SM89 | 13.2 | GCC 13.3 and GNU Make |
| Windows x64 | GeForce RTX 5070, SM120a | 13.0.2 | Visual Studio 2022 C++ Build Tools with CMake and Ninja |

The build script selects SM89 on Linux and SM120a on Windows. The adapter checks the GPU architecture at startup.

```sh
git clone https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
```

### Build and check the GPU protocol

**Linux** (Bash). If PowerShell is installed in your home directory, use the full path to `pwsh` for the build. The installed launcher uses that same PowerShell.

```bash
pwsh -NoProfile -File scripts/build.ps1 -CudaRoot /usr/local/cuda -Jobs 8
./build/install/gpu-ra capabilities
./build/install/gpu-ra check-protocol ./runs/protocol
./build/install/gpu-ra replay --trace ./runs/protocol
```

**Windows** (PowerShell 7). Set `CUDA_PATH` to the toolkit directory.

```powershell
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH
$gpu = './build/install/gpu-ra.ps1'
& $gpu capabilities
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

You can run the protocol check before downloading a checkpoint. It reads two GPU weight pages in each of three epochs. A successful replay reports `passed`, six requests and a drained backend, with the same final media clock as the live check. Choose a fresh trace directory for each recording.

### Run Qwen3-0.6B F16

Place the supported GGUF at `models/Qwen3-0.6B-F16.gguf` or pass its path with `--model`. The matrix example runs prefill and one decode step using the prompt included in the repository. [Checkpoint preparation and SHA-256](docs/checkpoint.md)

**Linux**

```bash
./build/install/gpu-ra run --method matrix --model models/Qwen3-0.6B-F16.gguf \
  --prompt-file examples/prompt.txt --max-new-tokens 2 --media-config configs/matrix.ini
```

**Windows**

```powershell
& ./build/install/gpu-ra.ps1 run --method matrix --model models/Qwen3-0.6B-F16.gguf `
  --prompt-file examples/prompt.txt --max-new-tokens 2 --media-config configs/matrix.ini
```

The JSON result contains token IDs `[32, 6366]`, which decode to `A computer`. A single run on the RTX 6000 Ada took 37.6 s. For the default full-weight PTX path, omit `--method` and use `--media-config configs/ptx.json`. Add `--output <new-directory>` to save `result.json`. For a replayable model run, add `--mode record --trace-scope media --trace-dir <new-directory>`, then call `replay --trace <directory>` with the same installation. [Run options and timing definitions](docs/usage.md)

## Implementation

| Part | What it does | Source |
| --- | --- | --- |
| Dependency preparation and build | Fetches the pinned llama.cpp revision, verifies the patched source tree and builds the instrumented and native CUDA backends. | [Preparation](scripts/prepare.py) · [llama.cpp patch](patches/llama-cuda.patch) · [CMake targets](CMakeLists.txt) |
| PTX instrumentation | Rewrites supported global loads in four CUDA translation units, assembles the device image and checks that the host object embeds it. | [Compiler launcher](ptx/compile_cuda.py) · [Rewrite pass](ptx/rewrite_ptx.py) |
| Media timing and replay | HBF-EventLab schedules reads through completion. The PTX replayer rebuilds the timing backend and checks each recorded completion. The matrix and publication adapters share media log helpers. | [HBF-EventLab](third_party/hbf-eventlab) · [PTX replay](src/ptx/media_trace.cpp) · [Graph adapter logs](src/common/media_log.hpp) |
| Installed command | Records executable and shared-library hashes, selects an adapter and verifies its products before a run or replay. | [Installation](scripts/configure.ps1) · [Command dispatcher](scripts/gpu-ra.ps1) |

## Verification results

With the included 44-token prompt and one output token, all three adapters generated token ID 32. Each adapter's 151,936 output logits matched its native CUDA reference byte for byte. Independent replay reproduced 291,152 PTX page reads, 4,608 matrix subrequests and 36,864 publication reads. PTX also matched the complete serialized KV state. [Validation report](docs/validation.md) · [Linux verification JSON](docs/linux-sm89-verification.json)

Run the same checks from the repository root with a fresh output directory.

```sh
pwsh -NoProfile -File scripts/verify.ps1 -Output ./runs/model-check -Model ./models/Qwen3-0.6B-F16.gguf
```

## Related work

HBF-EventLab implements a transaction-level discrete-event model based on the OCP HBF specification. It lets researchers study how host requests, device resources and scheduling policies affect access latency. The paper also combines measured GPU activity with simulated HBF access delays to estimate time to first token and time per output token. GPU_RA uses this simulation backend to make individual weight accesses wait for completion during inference. [HBF-EventLab paper](https://arxiv.org/abs/2611.19861)

SlugLab's HBFSim studies how HBF timing, capacity and thermal effects influence inference workloads on a real GPU. GPU_RA focuses on the dependency between a weight read and the CUDA operation that consumes it, and records the requests for independent replay. [SlugLab/HBFSim](https://github.com/SlugLab/HBFSim) · [Upstream revisions and licenses](THIRD_PARTY_NOTICES.md)
