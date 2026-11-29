# Windows matrix 接入

matrix 使用第 10 层的三个完整 FFN 矩阵。原生运行先由 CUPTI 在每个同步窗口测量 kernel、memcpy 和 memset 的 GPU 活动时间并集。在线矩阵门控按同一图和输入使用该计算表。可用 `--save-compute-table` 保存表，或用 `--compute-table` 引用同构建、GPU、输入和长度的表。未指定表时自动测量。门控返回前，OnlineAudit 核对所有子请求的结束与覆盖。结果分别给出实测墙钟、计算表与等待合成的模型时间。介质回放重建初始化并按序推进计算窗口与矩阵访问。

```powershell
pwsh -NoProfile -File platform/build.ps1 -CudaRoot $cuda -BaseBuild $baseModelBuild -BuildRoot $build
pwsh -NoProfile -File platform/configure.ps1 -Destination $install -CudaRoot $cuda -Matrix "$build/bin/gpu-ra-matrix.exe"
& "$install/gpu-ra.ps1" capabilities
& "$install/gpu-ra.ps1" run --method matrix --model $model --prompt 'Hello' --max-new-tokens 1 --media-config experiments/gpu_ffn/H0-512MiB.ini
```

运行要求 PowerShell 7、Windows x64、CUDA 13 与 SM120a。基础构建为该版本已构建的集成 llama.cpp 模型构建目录。配置安装时还可同时传入 `-Ptx`、`-PtxDetail`、`-Matrix`、`-Publish`。将安装目录加到 PowerShell 的 PATH 后即可调用 `gpu-ra`。默认方法为 PTX，默认模式为 result。结果以 JSON 返回，也可指定 `--output 新目录`。模型能力为同一 Qwen3-0.6B F16 检查点、单批至多 256 个输入 token 与 512 上下文。需要数值验证时用 `--verify-dir 新目录`。

给同一模型运行增加 `--mode record --trace-scope media --trace-dir 新目录` 记录有界分块轨迹，`gpu-ra replay --trace 轨迹目录` 从头部自动选择方法。先检查模型状态，再看 `record.complete` 与 `record.error`。安装清单绑定实际程序和同目录 DLL 的 SHA-256。
