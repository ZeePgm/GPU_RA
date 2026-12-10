# GPU_RA Platform

[简体中文](README.zh-CN.md) · [Acceptance and evidence index](docs/platform-status.md)

GPU_RA lets a researcher select a weight and ask which parts of an inference request wait for its pages. A real GPU executes the model, routes tokens, loads weights and produces logits and KV state. HBF-EventLab schedules media reads for the selected range. The record connects each completed read to its readiness signal (`READY`) and the GPU tile that consumed it. A CPU reader can then reconstruct the request's target clock. [HBF-EventLab](third_party/hbf-eventlab) · [Host replay](src/core/replay.cpp)

On a Linux L20, a 32-token OLMoE prefill routed one token to the selected expert and triggered four cold-page reads. The following decode step routed around the expert and issued zero selected-range reads. Holding each READY signal for 20 ms changed the observed request wall time from **161.114479 ms** to **241.351316 ms**. Both records replay to the same target elapsed time of **13.195628888 ms**. [Routing evidence](reports/platform-moe-001/l20/selection.json) · [GPU receipts](reports/platform-moe-001/l20/model-acceptance.json)

## Replay the OLMoE request

Use the `platform-2026.12.06` tag and its companion `olmoe-l20-replay-v1.zip` (269,277 bytes). Replay runs on a CPU and requires Git, Python 3.11+, PowerShell 7 (`pwsh`), CMake 3.24+, Ninja and C/C++ compilers with C++17 support. On Windows, use the x64 Developer PowerShell for Visual Studio 2022. The archive contains the two original records, the frozen profile, the phase measurements and the third-party source files needed to build the reader.

The first three commands fetch the tag and its asset after publication. If you already have a clean checkout of the tag and the ZIP beside it, start at the last line. On Linux, use `python3` if that is the name of the interpreter.

```sh
git clone --config core.longpaths=true --branch platform-2026.12.06 https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
curl --fail --location --output ../olmoe-l20-replay-v1.zip https://github.com/ZeePgm/GPU_RA/releases/download/platform-2026.12.06/olmoe-l20-replay-v1.zip
python -B reproduction/replay_olmoe.py ../olmoe-l20-replay-v1.zip --output ../olmoe-replay-check
```

Choose a new output directory. Its `replay-check.json` gives per-phase counts and compares the terminal state and four semantic hashes for each record against its GPU receipt. Expect elapsed time `13195628888 ps`, terminal tick `13199973692 ps` and `0` pending reads in both modes. In a copy of the trace header’s cost table, the negative control changes `1/prefix` from `599074000` to `599074001 ps` and reseals its envelope. The public reader returns `PROFILE_BOUNDARY_MISMATCH` (exit 8) and a null target. [Replay receipts](reports/platform-moe-001/l20/replay.json) · [Run the model on a Linux GPU](docs/olmoe/reproduce.md)

The release snapshot is `23d69fe1722d0793e217bf215ebcb4cfaf2f20fa`. A clean checkout of the local tag on Windows x64 rebuilt the Host reader using the companion archive and reproduced both records and the cost rejection. [Clean-checkout replay receipt](provenance/platform-2026.12.06-replay.json)

## Measured coverage

Prefill processes the prompt. Decode consumes the first generated token. The selected range identifies the storage that the adapter controls. A tile is a block of that weight processed by the CUDA consumer.

| Framework and model | OS and GPU | Selected weights and consumer | Phases and measured result |
|---|---|---|---|
| vLLM 0.11.2 · TinyLlama-1.1B-Chat-v1.0 | Linux · RTX 6000 Ada | Full 131,072,000-byte `model.embed_tokens.weight`, tiled FP16 embedding in the worker | Prefill / decode executed 2,048 / 64 tiles and touched 16 / 1 cold pages. Target **8.578403774 ms**. 12/12 cases, 50/50 checks passed. [Linux report](reports/platform-vllm-001/README.md) |
| vLLM 0.21.0+cu132 · same TinyLlama | Windows x64 · RTX 5070 | Same full embedding, paired Windows CUDA DLLs, FlashAttention 2 | The same 67,584 source loads and 2,095 READY reuses across the two phases. Target **10.561343774 ms**. 12/12 cases, 50/50 checks passed. [Windows report](reports/platform-vllm-win-001/README.md) |
| vLLM 0.11.2 · OLMoE-1B-7B-0924 | Linux · L20 | First eight W2 rows of expert 30 in layer 0, 16 KiB. A gated W2 projection consumes the selection. Native Triton handles the disjoint complement. | One prefill route hit, 256 tiles, 8,192 source loads, four cold reads and 252 reuses. Zero selected-range reads in decode. 10/10 cases, 47/47 checks passed. [L20 report](reports/platform-moe-001/README.md) |
| llama.cpp · Qwen3-0.6B / 1.7B F16 | Linux · RTX 6000 Ada | Whole named storage. The 0.6B cases cover conversion, MMVF, binbcast and getrows. Target-clock cases cover tiled embedding and the layer 3 FFN down region. | Both models ran prefill and decode. The 1.7B live path served 6,176 / 6,145 pages. Its embedding touched 33 cold pages and its region path completed two parent reads. [Linux platform report](reports/v1-platform-v2-linux-001/README.md) |
| llama.cpp · Qwen3-0.6B F16 | Windows x64 · RTX 5070 | Page or region gating of `blk.10.ffn_gate.weight`, tiled getrows for `token_embd.weight` | Page mode served 1,536 pages per phase. The region had two parent reads and a target of 18.626507604 ms. The embedding touched 32 cold pages and had a target of 20.030188104 ms. **3/3** cases passed. [Windows subset](reports/v1-platform-v2-win-subset-001/README.md) |
| PyTorch 2.9.1 · F1 public C interface regression | Linux · RTX 6000 Ada | Full 6,291,456-byte gate weight exported from Qwen3-0.6B, bias-free eager `F.linear` | Batch 1 took 338,302,604 target ps over two epochs. Batch 8 took 169,359,302 ps over one. Both direct and aliased reads without a ticket were rejected before the first matrix multiply. [F1 receipt](reports/v1-platform-v2-linux-001/p4-release-002.cases.json) |

The Linux llama.cpp, PyTorch and common-platform suite passed **26/26** under the current criteria. The TF32 settings produced `DIFFERENT` outputs with reproducible results within each configuration. All 21 P1–P4 checks used TF32=0. The current verdict comes from re-evaluating the sealed runs. The F1 compatibility entry in the Windows vLLM suite cites its Linux execution. [Current verdicts](reports/v1-platform-v2-linux-001/linux-v2-erratum-1-results.json) · [Windows regression sources](reports/platform-vllm-win-001/capability-status.json)

Both TinyLlama endpoints produced `[0, 29874]`. Embedding outputs, full logits and valid KV matched byte for byte across stock, tiled native, base and hold on each endpoint. OLMoE produced `[187, 187]`. Its selected projection, merge, full logits and valid KV matched the local partitioned native reference. All three vLLM results use one eager FP16 request with TF32=0, TP=PP=1 and the recorded segmented schedule. Each TinyLlama target uses the costs measured on its own GPU and software stack. [Linux TinyLlama](reports/platform-vllm-001/capability-status.json) · [Windows TinyLlama](reports/platform-vllm-win-001/capability-status.json) · [OLMoE numeric comparison](reports/platform-moe-001/l20/numeric-comparison.json)

## How a cold read enters the clock

In the base record, token 19 selected expert 30 in slot 7 of its top eight. Events 6–7 capture the GPU triggering the first cold page and its parent read being submitted at 603,418,804 ps. Events 8–11 capture EventLab completing the read, the host publishing READY, the GPU dependency being satisfied and the tile completing at 603,636,026 ps. This page exposed 217,222 ps of wait. In hold, CUDA reported `NotReady` before all four delayed releases. [Selected range](reports/platform-moe-001/l20/selection.json) · [Base manifest](evidence/platform-moe-001/ali-base-002/manifest.json) · [Hold manifest](evidence/platform-moe-001/ali-hold-002/manifest.json)

**Target elapsed time = frozen native GPU compute + exposed media wait.** Timing starts after initialization of the four pages. Compute is the sum of per-window medians from three CUPTI samples. The individual sample totals were 13.205525, 13.197952 and 13.185290 ms. The first three columns below apply to both records. The wall columns are single observations per mode. Phase wall times come from worker `wall_ns`. The full request uses engine `request_wall_ns`, which also covers work outside the worker phase boundaries. [Frozen windows](reports/platform-moe-001/l20/compute-profile.json) · [Phase and request receipts](reports/platform-moe-001/l20/model-acceptance.json)

| OLMoE on L20 | Frozen GPU compute (ms) | Exposed wait (µs) | Target elapsed (ms) | Base wall (ms) | Hold wall (ms) |
|---|---:|---:|---:|---:|---:|
| Prefill | 9.030486 | 0.868888 | 9.031354888 | 127.360942 | 207.609437 |
| Decode | 4.164274 | 0 | 4.164274000 | 28.248659 | 28.029768 |
| Full request | 13.194760 | 0.868888 | **13.195628888** | **161.114479** | **241.351316** |

The four host holds totaled 80.157956 ms. In the companion archive, `base/request-0/witness.json` and `hold/request-0/witness.json` give the individual phase wall times. The corresponding `engine-result.json` files give the full request wall times. [Per-page hold observations](reports/platform-moe-001/l20/model-acceptance.json)

## Find the executing code and evidence

A is the actual GPU execution commit, B holds the run report, and the third commit collects the verdicts for that case. Run `git rev-parse 'platform-2026.12.06^{commit}'` for the shared release commit and `git show <commit>` for a historical tree. Module and profile SHA-256 digests below are abbreviated to 12 digits. The receipts carry the full digests.

| Case | A / B / case summary | Model revision | Loaded modules, compute profile and records |
|---|---|---|---|
| TinyLlama · Linux | `05629f8` / `ff16573` / `248476e` | `fe8a4ea1ffed` | Native / PTX modules `f5754c83e48e` / `a972c2707a58`, profile `5f6ac277f7d5`. [Identities](reports/platform-vllm-001/capability-status.json) · [Base](evidence/platform-vllm-001/base-sm89-002/manifest.json) · [Hold](evidence/platform-vllm-001/hold-sm89-002/manifest.json) · [Replay](reports/platform-vllm-001/replay-sm89-001.json) |
| TinyLlama · Windows | `d97b845` / `42a33ad` / `5ce17ec` | `fe8a4ea1ffed` | Native / PTX DLLs `e1c92d8dfbc3` / `9d444c184780`, profile `89c4d3cbc31b`. [Identities](reports/platform-vllm-win-001/capability-status.json) · [Base](evidence/platform-vllm-win-001/base-sm120a-004/manifest.json) · [Hold](evidence/platform-vllm-win-001/hold-sm120a-004/manifest.json) · [Replay](reports/platform-vllm-win-001/replay-sm120a-004.json) |
| OLMoE · Linux | `f2c1f65` / `f6e6ccf` / `9aa827c` | `6d84c48581ec` | Native / PTX modules `fe02f7774010` / `ab81d983fa1f`, profile `3179e2c0e941`. [Modules](reports/platform-moe-001/l20/model-acceptance.json) · [Costs](reports/platform-moe-001/l20/compute-profile.json) · [Base](reports/platform-moe-001/ali-base-002.json) · [Hold](reports/platform-moe-001/ali-hold-002.json) · [Replay and control](reports/platform-moe-001/l20/replay.json) |
| Qwen3-0.6B · Linux P3 replay | `d2ab60d` / `e66c923` / `c9fe3fa` | `c1899de289a0` | [Loaded CUDA modules](reports/v1-platform-v2-linux-001/linux-build-identities.json) · [Live, embedding and region records, costs and replay](reports/v1-platform-v2-linux-001/p3-release-003.cases.json) |
| Qwen3-1.7B · Linux P4 | `e66c923` / `08df23f` / `c9fe3fa` | GGUF `daeb8e2d528a` | [CUDA modules](reports/v1-platform-v2-linux-001/linux-build-identities.json) · [Costs and numerics for all three paths](reports/v1-platform-v2-linux-001/p4-release-002.cases.json) |
| PyTorch F1 · Linux P4 | `e66c923` / `08df23f` / `c9fe3fa` | Qwen3-0.6B `c1899de289a0` | [PyTorch and loaded artifacts](reports/v1-platform-v2-linux-001/linux-build-identities.json) · [Batch 1/8 profiles and batch 1 replay manifest](evidence/v1-platform-v2-linux-001/p4-release-002/manifest.json) |
| Qwen3-0.6B · Windows weight subset | `f3858d6` / `1cf1e5f` / `ac2a354` | `c1899de289a0` | [DLLs, local profiles and base/hold comparisons](reports/v1-platform-v2-win-subset-001/windows-case-matrix.json). This subset checks live accesses and delayed publication. [Run verification](reports/v1-platform-v2-win-subset-001/windows-verification.json) |

The RTX 6000 Ada ran the OLMoE preparation fixtures. The full-model stock route was captured on L20 at `f7a13fb`. Partitioned native, calibration, base and hold all ran on L20 at `f2c1f65` with environment lock `ada1fc44ed76`. Native and calibration loaded the same native module. Base and hold loaded the same gated module and bound the same frozen profile. The earlier TinyLlama header supplied the EventLab media configuration. The separate +1 ps public replay control has report B `08489b8`. [Preparation](reports/platform-moe-001/preparation-report.md) · [Native](reports/platform-moe-001/ali-native-002.json) · [Calibration](reports/platform-moe-001/ali-calibration-002.json) · [Environment](reports/platform-moe-001/l20/environment.json) · [Cost control](reports/platform-moe-001/ali-cost-replay-002.json)

## Extend a case

| Change | What to establish | Worked example |
|---|---|---|
| Weight or range | Audit inventory and aliases. Bind the storage, shape, generation and range. For a supported consumer, retain its dispatch hook and derive page sets, tile geometry, costs and numeric references for the new input. | [Qwen scopes](tests/platform/cases-v2.json) · [Moving from 0.6B to 1.7B](reports/v1-platform-v2-linux-001/p4-release-002.cases.json) |
| Device or software stack | Record the GPU, driver, loaded code and arithmetic settings. Warm up the matched native path once and collect three samples on that endpoint. Bind both formal runs to the resulting profile. | [TinyLlama on Windows](reports/platform-vllm-win-001/README.md) · [L20 reproduction](docs/olmoe/reproduce.md) |
| Consumer or operator | Hook the actual dispatch. Establish the address and completion of the selected load. For a native complement, check loaded PTX, arguments and disjoint ranges, then compare full-model outputs. | [W2 dispatch review](reports/platform-moe-001/l20/hook-review.md) · [Native exclusion proof](reports/platform-moe-001/l20/native-exclusion-proof.json) |

The llama.cpp build entry accepts `-CudaRoot <toolkit> -PlatformV2 -PlatformTiles -PlatformHost`. After building, run the following commands in PowerShell 7 on either OS. Use a new protocol directory. The last command requires the pinned Qwen3-0.6B F16 file. [Build script](scripts/build.ps1) · [Qwen model preparation](docs/checkpoint.md) · [Linux configuration](tests/platform/linux-sm89.example.json) · [Windows configuration](tests/platform/windows-sm120a.example.json)

```powershell
./build/install/gpu-ra.ps1 capabilities
./build/install/gpu-ra.ps1 check-protocol ./runs/protocol
./build/install/gpu-ra.ps1 replay --trace ./runs/protocol
./build/install/gpu-ra.ps1 inventory --model ./models/Qwen3-0.6B-F16.gguf --output ./runs/m0-inventory
```

The project rights holder has yet to specify a license for GPU_RA's own code. The third-party notice identifies the upstream components and model sources. [Third-party notices](THIRD_PARTY_NOTICES.md)
