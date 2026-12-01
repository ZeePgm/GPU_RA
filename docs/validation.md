# Release verification

## Inputs and procedure

The November 29, 2026 check used Windows x64, an NVIDIA GeForce RTX 5070 (SM120a), driver 616.56, CUDA Toolkit 13.0.2 (NVCC 13.0.88), MSVC 19.44.35229, Python 3.12.10 and PowerShell 7.6.9. The project was built from source, including separate result and detailed PTX backends and a native CUDA backend for both graph adapters.

A fresh fetch from the upstream repository and a build prepared from a local Git mirror produced the same patched llama.cpp tree, `9f8c77f2096bc1a6fcddf23fde521faadd6025c9`.

The F16 GGUF was rebuilt from nine pinned Qwen3 source files. It matched the expected 1,509,347,712 bytes and SHA-256 `74878aba1d10648eae3d6cfef822f8c59ce3217b3808b35fce2dd02d975952a2`. The 44-token prompt has SHA-256 `ce4fa40becfa4a191064fbda15721985a953ae231557ea6f6f8f7b669e0d1a74`. The model check requests one generated token. [Checkpoint preparation](checkpoint.md) · [Exact prompt](../examples/prompt.txt)

## Model results

Each adapter runs the same prompt once as a native reference and once with live recording. The checker compares the complete logit vectors, then starts a fresh replay and checks its request count and final media tick against the live trace.

| Adapter | Generated token ID | Completed reads | Numerical and replay checks |
| --- | ---: | ---: | --- |
| PTX page service | 32 | 291,152 | All logits and 5,047,504 serialized KV bytes matched the native reference. Replay reproduced every completion and drained the timing backend. |
| Whole-matrix gate | 32 | 4,608 | All logits matched. The replay released the same three matrices. |
| Read-only publication | 32 | 36,864 | All logits matched. The GPU published and verified 18,874,368 bytes over three matrices. Replay matched the live terminal state. |

Each complete logit vector contains 607,744 bytes with SHA-256 `d7314a9ae1948be9e591fda710db24e009e8201a976a5fb7d33d19e5796c69cf`. The PTX reference and online KV state both have SHA-256 `33e9612125057d382094753726aca8c6aef0e12428e3718fb875c6a71cb928cf`.

The PTX recording stored 30,279,808 payload bytes in 285 chunks. A separate process replayed its 20,522 batches and reached the same final media tick of 340,952,447,726 ps.

In result mode, a separate two-token check exercised prefill and one decode step for both graph adapters. Both returned `[32, 6366]` and matched the native logit vector at each step. Matrix gating reused a saved CUPTI compute table and completed 9,216 subrequests. Publication completed 73,728 warp reads. The JSON returned to PowerShell matched each saved `result.json`.

## Compiler and protocol checks

Both PTX builds rewrote 919 load sites in conversion, 11,776 in matrix-vector multiplication, 1,566 in broadcast and 1,870 in row gathering. Running the standalone rewrite on each emitted input produced the same PTX bytes and site list as the build. The range tests exercised scalar and vector loads, predication, and accesses at the boundaries of two disjoint registered spans. [PTX pass and tests](../ptx)

The optional detailed build ran the same model and prompt through `--trace-scope access`. Its served-page IDs, complete logits and serialized KV bytes matched the result variant. Across all 291,152 served pages, the earliest observed load for each page met its release deadline. The smallest observed margin was 1,614,758 ns. The trace included 315 nonempty region/site records across the four CUDA units.

The model-free protocol check served two pages per epoch for three epochs. Two conversions in each epoch returned the expected values. The second conversion reused the pages, and replay matched the six requests and the final media clock. The protocol check also exercised an empty epoch and a failed session. Replaying a copy with one altered completion or an incomplete footer returned an error.

On November 30, a fresh Windows SM120a build of the cross-platform source passed the same model-free check on the RTX 5070. Independent replay drained all six reads in three epochs and matched the live final clock of 7,552,076 ps.

## Reproduce the checks

```powershell
python -m unittest discover -s ptx -p 'test_*.py'
./scripts/verify.ps1 -Output ./runs/protocol-only
./scripts/verify.ps1 -Output ./runs/model-check -Model ./models/Qwen3-0.6B-F16.gguf
```

Each invocation creates a fresh output directory containing per-command JSON, diagnostics, witnesses and the recorded traces. A successful run writes `verification.json`. Request counts in the table use the unit served by each adapter. Wall-clock time and the live ordering of requests can vary with scheduling. Replay checks the ordering and results of the particular trace it reads.

## Linux x86_64 on RTX 6000 Ada

The November 30, 2026 deployment used public revision `ce6c204` with the Linux changes through `6b7e510`. The host ran Ubuntu 24.04.5, driver 595.99.02, CUDA 13.2 (NVCC 13.2.86) with CUPTI, GCC 13.3, CMake 3.28.3, Python 3.12.3 and PowerShell 7.6.10. The checkpoint, patched llama.cpp tree, prompt and acceptance script match the inputs described above.

NVCC emitted SM89 device code. An independent invocation of the pass reproduced the rewritten PTX and site lists for all four units. Conversion contained 649 sites, matrix-vector multiplication 7,920, broadcast 1,117 and row gathering 928. The GPU protocol check rejected both error cases and its independent replay reproduced six requests over three epochs at 7,441,541 ps.

Each model run used the published 44-token prompt and generated token ID 32. The online output matched all 151,936 logits from the corresponding native reference. For PTX, the 5,047,504-byte serialized KV state also matched, with SHA-256 `a5d1cfcfcb0b77fae800b951f5b61f2eaa7e7048541eda519d87130c082d40da`. Publication verified 18,874,368 bytes across the three layer-10 matrices.

| Adapter | Completed reads | SHA-256 of the native and online logit vectors |
| --- | ---: | --- |
| PTX | 291,152 | `6013ebd43db9ef6332e9f3db6ee28d41f06253771146a38bb85184709a27f229` |
| Matrix | 4,608 | `ddedf33c9aac01cd0d9c75c4eeadab0143054ffbb5019d58f509b5db94201307` |
| Publish | 36,864 | `ddedf33c9aac01cd0d9c75c4eeadab0143054ffbb5019d58f509b5db94201307` |

All three independent media replays reproduced the live request counts and final media clocks and reached a drained state. The PTX trace contained 30,279,808 payload bytes in 285 chunks. Replay reproduced 20,474 batches and the final clock of 340,947,142,046 ps. The recorded PTX, matrix and publish runs took 1,382.691 s, 20.250 s and 10.537 s respectively at the installed entry point, one observation per method with validation readback enabled. [Original verification JSON](linux-sm89-verification.json)

A separate call to `build/install/gpu-ra run` used the default method and mode with the same model and prompt. It returned token 32, served 291,152 pages and drained in 1,412.109 s of entry-point wall time. Optional observation allocation and download were both zero bytes. The requested output directory contained only the 1,738-byte `result.json`, which matched the JSON on stdout.

The matrix result path also completed prefill and one decode step with `--max-new-tokens 2`. It returned `[32, 6366]` (`A computer` in this checkpoint), released six matrices and drained after 9,216 subrequests. Its single entry-point measurement was 37.584 s.
