# GPU_RA

[English](README.md)

**GPU_RA 是基于 HBF-EventLab 开发的配套项目，将高带宽闪存（High Bandwidth Flash，HBF）的访存时序接入真实 GPU 上的大语言模型推理。** HBF-EventLab 模拟读取请求从接纳、调度到完成的过程。GPU_RA 使用 llama.cpp 在 GPU 上运行模型，并将读取完成事件接到实际消费权重的 CUDA 操作上。这样就可以观察一次推理访问了哪些权重，以及哪些计算必须等待这些读取完成。[HBF-EventLab 上游仓库](https://github.com/sjtu-epcc/HBF-EventLab)

## 相关工作

HBF-EventLab 依据 OCP HBF 规范建立事务级离散事件模型，用于研究主机请求、设备资源和调度策略如何共同影响访存延迟。其论文也展示了如何结合真实 GPU 的计算活动与模拟的 HBF 访问延迟，估算首个 token 和后续 token 的生成时间。GPU_RA 沿用这一仿真后端，进一步把等待落实到推理执行中的具体权重访问。[HBF-EventLab 论文](https://arxiv.org/abs/2611.19861)

同一研究方向上的 HBFSim 将 HBF 时序、容量和热效应引入真实 GPU 推理，用于研究这些因素对工作负载的影响。GPU_RA 关注权重读取与 CUDA 计算之间的依赖，并提供可以独立回放的请求记录。[SlugLab/HBFSim](https://github.com/SlugLab/HBFSim)

## GPU_RA 如何接入推理

默认方法在编译时改写 CUDA 内核的 PTX。模型执行时，内核首次读取某个已登记的 4 KiB 权重页，会触发 HBF 读取并等待完成。同一次预填充或解码中，再次读取该页可以复用完成状态。模型权重保存在 GPU 原有的显存分配中，KV 缓存使用原生 F16。

| 接入方法 | 计算何时继续 | 当前覆盖范围 |
| --- | --- | --- |
| **PTX 页级接入** `ptx` | 权重页的首次读取完成后，内核继续执行对应的加载指令。 | Qwen3 支持图中的全部 311 个权重张量，涉及类型转换、矩阵向量乘、广播和行索引。 |
| **整矩阵读取门控** `matrix` | 一个权重矩阵的全部 4 KiB 子请求完成后，放行对应的矩阵乘法。 | 第 10 层前馈网络的 gate、up、down 三个投影。 |
| **只读权重发布** `publish` | CUDA 按 512 字节读取并组装权重，将完整矩阵写回原显存位置后，放行消费者。 | 相同的三个投影，可逐字节核对发布后的矩阵。 |

## 快速开始

### Linux x86_64 · RTX 6000 Ada

在本分支上，Linux 构建面向 SM 8.9，使用 GCC、GNU Make、CMake、CUDA 13.2（含 CUPTI）、Git、Python 3.11+ 和 PowerShell 7。从仓库根目录执行。已安装在用户目录的 PowerShell 可以直接用绝对路径调用。

```bash
pwsh -NoProfile -File scripts/build.ps1 -CudaRoot /usr/local/cuda -Jobs 8
./build/install/gpu-ra capabilities
./build/install/gpu-ra check-protocol ./runs/protocol
./build/install/gpu-ra replay --trace ./runs/protocol
./build/install/gpu-ra run --method matrix --model ./models/Qwen3-0.6B-F16.gguf \
  --prompt-file ./examples/prompt.txt --max-new-tokens 1 --media-config ./configs/matrix.ini
```

省略 `--method` 并使用 `configs/ptx.json` 可运行默认 PTX 路径。完整模型验证使用 `pwsh -NoProfile -File scripts/verify.ps1 -Output ./runs/model-check -Model ./models/Qwen3-0.6B-F16.gguf`。每次录制或验证都需使用新目录。[模型身份与准备](docs/checkpoint.md)

### Windows x64 · RTX 5070

已验证的配置为 Windows x64、RTX 5070 和 CUDA Toolkit 13.0.2。构建需要 CUPTI、Visual Studio 2022 C++ Build Tools（含 CMake 和 Ninja）、Git、PowerShell 7 及 Python 3.11 或更新版本。

```powershell
git clone https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH

$gpu = './build/install/gpu-ra.ps1'
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

这组命令只需 GPU 即可运行。自检在三个阶段各读取两个权重页，回放应复现全部六次读取及相同的最终介质时钟。准备好指定的 Qwen3-0.6B F16 GGUF 后，即可通过同一入口运行模型。[模型准备](docs/checkpoint.md) · [运行参数与示例](docs/usage.md)

## 验证结果

在随附的 44-token 提示词上，三种方法生成了相同的 token，全部 151,936 个输出 logits 均与各自的原生 CUDA 参考逐字节一致。默认 PTX 方法服务了 291,152 次首次页读取。独立进程从轨迹重新计算，复现了每次读取的完成结果和最终介质时钟，完整 KV 状态也与原生参考一致。[验证报告](docs/validation.md) · [上游版本与许可证](THIRD_PARTY_NOTICES.md)
