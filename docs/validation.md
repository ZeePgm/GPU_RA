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

## Reproduce the checks

```powershell
python -m unittest discover -s ptx -p 'test_*.py'
./scripts/verify.ps1 -Output ./runs/protocol-only
./scripts/verify.ps1 -Output ./runs/model-check -Model ./models/Qwen3-0.6B-F16.gguf
```

Each invocation creates a fresh output directory containing per-command JSON, diagnostics, witnesses and the recorded traces. A successful run writes `verification.json`. Request counts in the table use the unit served by each adapter. Wall-clock time and the live ordering of requests can vary with scheduling. Replay checks the ordering and results of the particular trace it reads.
