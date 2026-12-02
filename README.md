# GPU_RA Platform

[简体中文](README.zh-CN.md)

GPU_RA connects High Bandwidth Flash (HBF) simulation to the CUDA operations that read model weights during inference. HBF-EventLab schedules each simulated read and signals its completion. On the `feat/Platform` branch you can select a named weight tensor, record which reads its CUDA kernels issue, and follow each dependency through to completion. The implementation includes llama.cpp adapters and a C interface used by a PyTorch linear layer. [HBF-EventLab](third_party/hbf-eventlab) · [C interface](include/gpu_ra/platform_c.h)

## What runs on each platform

| Qualification host | Coverage | Result |
| --- | --- | --- |
| Ubuntu, RTX 6000 Ada (SM89), CUDA 13.2 | P0 environment and reference checks (5), P1 weight selection and CUDA dispatch (4), P2 timing and calibration (6), P3 C ABI and replay (5), P4 Qwen3-1.7B and PyTorch (6) | **26/26 passed** · [Linux report](reports/v1-platform-v2-linux-001/README.md) · [Case verdicts](reports/v1-platform-v2-linux-001/linux-v2-erratum-1-results.json) |
| Windows x64, RTX 5070 (SM120a), CUDA 13.0.2 | Two Qwen3-0.6B F16 weights exercised the three mechanisms below | **3/3 passed** · [Windows report](reports/v1-platform-v2-win-subset-001/README.md) · [Case verdicts](reports/v1-platform-v2-win-subset-001/windows-case-matrix.json) |

The Windows cases used a 44-token prompt followed by one decode step. All three produced token IDs `[32, 6366]`. The complete logits after each step and the final KV cache matched the corresponding native CUDA run byte for byte. Both endpoints used `NVIDIA_TF32_OVERRIDE=0` for these model comparisons. The two Windows target-clock cases also fixed `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

| Windows case | Selected weight | What the run measured |
| --- | --- | --- |
| `PLAT-P1-M0-W` · live page reads | `blk.10.ffn_gate.weight` | The first access to each selected 4 KiB page waited for its read to complete. Prefill and decode each served 1,536 distinct pages. |
| `PLAT-P2-REGION-W` · whole-region reads | `blk.10.ffn_gate.weight` | Each phase issued one parent read. The two parents covered 3,072 lower-level reads. Target time was 18.626507604 ms. |
| `PLAT-P2-PTX-W` · embedding row lookup | `token_embd.weight` | Across 1,440 tiles, the kernel first touched 31 pages in prefill and one in decode. It reused a ready page 1,408 times. Target time was 20.030188104 ms. |

Target time adds compute costs measured on the native GPU with CUPTI to the simulated storage wait exposed to computation. Delaying each ready notification by 20 ms on the host reproduced the exact target time in both Windows target-clock cases. The reports give wall-clock measurements separately. [Windows timings and controls](reports/v1-platform-v2-win-subset-001/README.md#目标时间与实际墙钟)

## Build and run the first check

Use Git, Python 3.11+, PowerShell 7, CMake 3.24+ and the CUDA Toolkit with CUPTI. The Linux build uses GCC and GNU Make. Windows uses the Visual Studio 2022 C++ Build Tools with CMake and Ninja.

```sh
git clone --branch feat/Platform --single-branch --config core.longpaths=true https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
```

**Linux** (Bash)

```bash
pwsh -NoProfile -File ./scripts/build.ps1 -CudaRoot /usr/local/cuda -PlatformV2 -PlatformTiles -PlatformHost
./build/install/gpu-ra capabilities
./build/install/gpu-ra check-protocol ./runs/protocol
./build/install/gpu-ra replay --trace ./runs/protocol
```

**Windows** (PowerShell 7, with `CUDA_PATH` pointing to the toolkit)

```powershell
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH -PlatformV2 -PlatformTiles
$gpu = './build/install/gpu-ra.ps1'
& $gpu capabilities
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

The protocol check needs no checkpoint. Use a fresh trace directory. A successful replay reports `passed`, three epochs, six completed page requests and a drained backend.

To inspect the weights in Qwen3-0.6B, prepare the pinned F16 checkpoint and run the following command from either platform. For this checkpoint, `inventory.json` enumerates 311 weight storage objects. [Checkpoint preparation and SHA-256](docs/checkpoint.md)

```sh
pwsh -NoProfile -File ./build/install/gpu-ra.ps1 inventory --model ./models/Qwen3-0.6B-F16.gguf --output ./runs/m0-inventory
```

## Reproduce a scoped experiment

A target-clock run begins with `native-audit` for the chosen weight and input. Build a plan with `plan`, collect its native compute costs with `calibrate`, then supply that table to `plan --compute-table` before calling `run-plan`. The acceptance runner automates these steps and checks the output tensors, read completions and target clock against the matched reference. [Runner](scripts/verify-platform.ps1) · [Case catalog](tests/platform/cases-v2.json) · [Current acceptance rules](tests/platform/cases-v2-erratum-1.json)

For a new managed run, fill in a local copy of the endpoint manifest and register the command with `reproduction/experiment.py start`. Each published run report identifies the code that executed it. Git holds the reports, configuration and SHA-256 manifests. Checkpoints, local build products and retained raw outputs live in the experiment data store. [Linux manifest template](tests/platform/linux-sm89.example.json) · [Windows manifest template](tests/platform/windows-sm120a.example.json) · [Experiment workflow](reproduction/EXPERIMENTS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
