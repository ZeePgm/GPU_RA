# Running and interpreting GPU_RA

## Build and installation

Run `scripts/build.ps1` from PowerShell 7. The script builds a PTX-instrumented CUDA backend and a separate native backend for the two graph adapters. It writes a local registry with the SHA-256 identities of each executable and its shared libraries. The dispatcher checks those identities when running an adapter. Keep the build and its installation directory together. On Linux SM89 the installed command is `build/install/gpu-ra`. Its launcher uses the same PowerShell executable that configured the installation.

| Build option | Purpose |
| --- | --- |
| `-BuildRoot <dir>` | Put dependencies, compiled products and the installation under this directory. The default is `build` at the repository root. |
| `-LlamaRepository <repo>` | Read the pinned commit from a local Git mirror for an offline build. The same patch and source tree checks apply. |
| `-Jobs <n>` | Set the number of native compilation jobs. |
| `-WithAccessTrace` | Also build the PTX variant that records per-page and per-site observations. |
| `-Python <exe>` | Select the Python 3.11+ interpreter used by the CUDA compiler launcher. |

With a custom build root, pass `-Entry <build>/install/gpu-ra.ps1` to `scripts/verify.ps1` on either operating system.

The published Linux checks cover the standard PTX, matrix and publish binaries, including media recording and replay. The Windows checks also cover the optional detailed PTX build and its access traces. [Verification by platform](validation.md)

## Run options

`check-protocol <new-trace-dir>` runs a short GPU conversion and tests rejection of an empty epoch. The JSON fields `empty_epoch_rejected` and `erroneous_session_rejected` report those checks. The diagnostic messages for the rejected epoch go to stderr.

`run` takes `--model`, `--media-config`, `--max-new-tokens` and either `--prompt` or `--prompt-file`. Use a UTF-8 prompt file to preserve exact input bytes. Each model request runs on CUDA device 0. The JSON result is written to stdout. llama.cpp writes diagnostics to stderr.

| Option | Effect |
| --- | --- |
| `--method ptx`, `matrix` or `publish` | Select the adapter. PTX is the default. Use the matching file in `configs/`. |
| `--output <new-dir>` | Save `result.json`, including token IDs, phase counts, timing and build identity. |
| `--mode result` | Generate tokens with live media timing. This is the default. |
| `--mode record --trace-scope media --trace-dir <new-dir>` | Record the live media requests and completions in chunks for replay. |
| `--trace-budget-bytes <n>`, `--trace-chunk-records <n>` | Bound a media recording's payload or set its chunk size. Check `record.complete` and `record.error` before replay. |
| `--native-reference --verify-dir <new-dir>` | Run the matching native reference and save full output logits. The PTX adapter also saves its weight layout and serialized KV state. |
| `--verify-dir <new-dir>` | Save the same numerical witnesses for a live model run. Publication additionally verifies the bytes copied back to the matrices. |
| `--mode record --trace-scope access --trace-dir <new-dir>` | With the optional detailed PTX build, collect page and instruction-site observations. Use the media scope for timing replay. |
| `--save-compute-table <file>` or `--compute-table <file>` | On the matrix adapter, export the native CUPTI table or reuse a table with matching model, input, device, build and generation length. |

Output, witness and trace directories must be distinct and fresh. `replay --trace <dir>` reads the method from the trace header and checks completion order, coverage and terminal state. Use the same installation that made the trace.

## Clocks and coverage

`entry_wall_ms` measures elapsed time at the PowerShell entry point. It includes adapter verification and native process startup. `generation_ms` covers the generation loop. The media model uses picoseconds. Subtract `model_begin_ps` from `model_end_ps` within the same method and phase. For PTX these fields occur per epoch.

The matrix adapter also reports `modeled_inference_ms`. It combines the union of native CUDA activities in each measured interval with the simulated wait for its three matrices. PTX and publication expose the clocks separately. PTX counts first-touch pages over the full supported weight graph, while matrix and publication serve three layer-10 projections. Their request counts therefore describe different scopes and granularities.

PTX registers every supported weight tensor before the first forward pass. The token embedding gathers the rows selected by the input IDs, so the number of distinct pages served can change with the prompt.

## Inspect a compiler rewrite

The build saves the original PTX, rewritten PTX and site manifest beneath `build/result/platform-ptx/<unit>/` with Ninja or `build/result/llama/ggml/src/ggml-cuda/platform-ptx/<unit>/` with GNU Make. The standalone pass processes the compiler-emitted input without running the model.

```powershell
python ./ptx/rewrite.py --input ./build/result/platform-ptx/convert/native.ptx --unit convert --variant result --output-dir ./runs/inspect-convert
```

Supported units are `convert`, `mmvf`, `binbcast` and `getrows`. The guard distinguishes registered immutable weights from other memory. It rejects unsupported accesses to registered ranges, including writes and cross-page loads.
