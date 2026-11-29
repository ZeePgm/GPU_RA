# GPU_RA

[简体中文](README.zh-CN.md)

GPU_RA connects CUDA inference to a High Bandwidth Flash (HBF) timing model. llama.cpp runs Qwen3 on an NVIDIA GPU. When a kernel first touches a registered weight page, its PTX waits for HBF-EventLab to complete the read before the load can use the weight. The model's weights stay in GPU memory and its KV cache uses native F16.

Use the default PTX adapter to study page-level dependencies across the model. Two additional adapters expose the same inference workload at the boundary of a complete feed-forward matrix.

| Method | What releases the CUDA computation | Coverage |
| --- | --- | --- |
| `ptx` (default) | The first reader of a 4 KiB page waits for its media completion. Other readers reuse that completion within the same prefill or decode call. | All 311 registered weight tensors on the supported Qwen3 graph. The compiler instruments global loads in conversion, matrix-vector multiplication, broadcast and row gathering. |
| `matrix` | The graph callback releases a matrix multiplication after every 4 KiB subrequest for its input matrix completes. | The gate, up and down projections in layer 10. CUPTI records native GPU activity for the compute intervals. |
| `publish` | CUDA reads the weight tiles through a warp-level protocol, assembles a complete matrix and publishes it back to its original GPU allocation before the consumer runs. | The same three layer-10 projections, using 512-byte reads grouped into 4 KiB batches. |

## Quick start

The verified target is Windows x64 with an RTX 5070 (SM120a), CUDA Toolkit 13.0.2 including CUPTI, Visual Studio 2022 C++ Build Tools with CMake and Ninja, Git, PowerShell 7 and Python 3.11 or later. The build uses a pinned llama.cpp checkout and the HBF-EventLab sources shipped here.

```powershell
git clone https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH
$gpu = './build/install/gpu-ra.ps1'
& $gpu capabilities
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

The protocol check needs only the GPU. It converts F16 values twice in each of three epochs. The recording and replay should agree on six page reads and the final media clock. Choose a fresh directory for each recording.

### Run the model

Set `$model` to the supported Qwen3-0.6B F16 GGUF. The checkpoint preparation guide gives the upstream revision, conversion command and expected SHA-256. [Prepare the checkpoint](docs/checkpoint.md)

```powershell
$model = './models/Qwen3-0.6B-F16.gguf'
& $gpu run --model $model --prompt-file ./examples/prompt.txt --max-new-tokens 1 --media-config ./configs/ptx.json --output ./runs/ptx-result
```

One generated token executes prefill. Request two tokens to also exercise one decode step if generation continues. Each request supports up to 256 input tokens with a 512-token context. A full-model PTX run can take tens of minutes on this configuration.

### Record and replay

```powershell
& $gpu run --method matrix --model $model --prompt-file ./examples/prompt.txt --max-new-tokens 1 --media-config ./configs/matrix.ini --mode record --trace-scope media --trace-dir ./runs/matrix-trace
& $gpu replay --trace ./runs/matrix-trace
```

Each method supports media recording. For weight publication use `--method publish --media-config ./configs/publish.json`. For PTX use `--media-config ./configs/ptx.json`. Replay uses the recorded input, matching adapter build and media profile to recompute completions. It runs without loading the GGUF. [Modes, diagnostics and timing fields](docs/usage.md)

## Verification

On the included 44-token prompt, all three adapters produced token `32` and matched all 151,936 native logits. PTX served 291,152 first-touch pages, the matrix gate served 4,608 subrequests, and publication served 36,864 warp reads. The checker also replays the media trace and compares the PTX run's complete serialized KV state to its native reference. [Verified outcomes and conditions](docs/validation.md)

```powershell
python -m unittest discover -s ptx -p 'test_*.py'
./scripts/verify.ps1 -Output ./runs/verification -Model $model
```

## Project layout

| Path | Contents |
| --- | --- |
| [ptx](ptx) | Windows compiler launcher, PTX rewriting pass, standalone rewrite tool and range tests |
| [src/ptx](src/ptx) | GPU page ownership, timing service, model adapter and binary media replay |
| [src/matrix](src/matrix) | Whole-matrix gate, online coverage audit and CUPTI compute timing |
| [src/publish](src/publish) | Warp read protocol, CUDA publication and completion tracking |
| [configs](configs) | Media parameters for each adapter |
| [scripts](scripts) | Source preparation, build, dispatch and verification |
| [third_party/hbf-eventlab](third_party/hbf-eventlab) | HBF media simulation core and tensor access bridge |

Upstream revisions, local changes and third-party licenses are documented in the [third-party notices](THIRD_PARTY_NOTICES.md).
