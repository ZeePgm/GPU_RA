# GPU_RA

[English](README.md)

**GPU_RA 是基于 HBF-EventLab 开发的配套项目，将高带宽闪存（High Bandwidth Flash，HBF）的访存时序接入真实 GPU 上的大语言模型推理。** HBF-EventLab 模拟读取请求从接纳、调度到完成的过程。GPU_RA 使用 llama.cpp 在 GPU 上运行模型，并将读取完成事件接到实际消费权重的 CUDA 操作上。这样就可以观察一次推理访问了哪些权重，以及哪些计算必须等待这些读取完成。[HBF-EventLab 上游仓库](https://github.com/sjtu-epcc/HBF-EventLab)

## GPU_RA 如何接入推理

默认方法在编译时改写 CUDA 内核的 PTX。模型执行时，内核首次读取某个已登记的 4 KiB 权重页，会触发 HBF 读取并等待完成。同一次预填充或解码中，再次读取该页可以复用完成状态。模型权重保存在 GPU 原有的显存分配中，KV 缓存使用原生 F16。

| 接入方法 | 计算何时继续 | 当前覆盖范围 | 实现与介质配置 |
| --- | --- | --- | --- |
| **PTX 页级接入** `ptx` | 权重页的首次读取完成后，内核继续执行对应的加载指令。 | Qwen3 支持图中的全部 311 个权重张量，涉及类型转换、矩阵向量乘、广播和行索引。 | [页面服务](src/ptx/page_service.cu) · [ptx.json](configs/ptx.json) |
| **整矩阵读取门控** `matrix` | 一个权重矩阵的全部 4 KiB 子请求完成后，放行对应的矩阵乘法。 | 第 10 层前馈网络的 gate、up、down 三个投影。 | [矩阵门控](src/matrix/gate.hpp) · [matrix.ini](configs/matrix.ini) |
| **只读权重发布** `publish` | CUDA 按 512 字节读取并组装权重，将完整矩阵写回原显存位置后，放行消费者。 | 相同的三个投影，可逐字节核对发布后的矩阵。 | [发布适配器](src/publish/publish.cpp) · [publish.json](configs/publish.json) |

## 快速开始

两个平台都需要 Git、Python 3.11 或更新版本、PowerShell 7、CMake 3.24 或更新版本，以及包含 CUPTI 的 CUDA Toolkit。

| 已验证的系统 | GPU | CUDA Toolkit | 主机构建工具 |
| --- | --- | --- | --- |
| Ubuntu 24.04.5 x86_64 | RTX 6000 Ada，SM89 | 13.2 | GCC 13.3、GNU Make |
| Windows x64 | GeForce RTX 5070，SM120a | 13.0.2 | Visual Studio 2022 C++ Build Tools，含 CMake 和 Ninja |

构建脚本在 Linux 上生成 SM89 设备代码，在 Windows 上生成 SM120a 设备代码。适配器启动时会检查 GPU 架构。

```sh
git clone https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
```

### 构建与 GPU 协议自检

**Linux（Bash）**。如果 PowerShell 安装在用户目录，用 `pwsh` 的完整路径运行构建脚本。生成的命令会自动使用同一个 PowerShell。

```bash
pwsh -NoProfile -File scripts/build.ps1 -CudaRoot /usr/local/cuda -Jobs 8
./build/install/gpu-ra capabilities
./build/install/gpu-ra check-protocol ./runs/protocol
./build/install/gpu-ra replay --trace ./runs/protocol
```

**Windows（PowerShell 7）**。将 `CUDA_PATH` 指向 CUDA Toolkit 目录。

```powershell
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH
$gpu = './build/install/gpu-ra.ps1'
& $gpu capabilities
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

协议自检可以在准备模型前运行。它在三个阶段各读取两个 GPU 权重页。成功回放时，状态为 `passed`，读取数为 6，`drained` 为 `true`，最终介质时钟与在线自检一致。每次录制请使用新的轨迹目录。

### 运行 Qwen3-0.6B F16

将指定的 GGUF 放在 `models/Qwen3-0.6B-F16.gguf`，也可以通过 `--model` 提供实际路径。下面的矩阵门控示例读取仓库自带的提示词，执行一次预填充和一次解码。[模型准备与 SHA-256](docs/checkpoint.md)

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

返回的 JSON 中，token ID 为 `[32, 6366]`，解码文本为 `A computer`。在 RTX 6000 Ada 上该示例单次耗时 37.6 秒。运行默认的全权重 PTX 路径时，省略 `--method`，使用 `--media-config configs/ptx.json`。添加 `--output <新目录>` 可保存 `result.json`。要记录模型的介质请求，添加 `--mode record --trace-scope media --trace-dir <新目录>`，随后用同一安装入口执行 `replay --trace <轨迹目录>`。[运行参数与计时口径](docs/usage.md)

## 平台实现

| 组成 | 职责 | 源码 |
| --- | --- | --- |
| 依赖准备与构建 | 获取锁定版本的 llama.cpp，校验补丁后的源码树，构建经过 PTX 改写的 CUDA 后端和原生 CUDA 后端。 | [依赖准备](scripts/prepare.py) · [llama.cpp 补丁](patches/llama-cuda.patch) · [CMake 目标](CMakeLists.txt) |
| PTX 改写 | 改写四个 CUDA 编译单元中受支持的全局加载指令，汇编设备代码，并核对生成的设备映像已嵌入主机目标文件。 | [编译启动器](ptx/compile_cuda.py) · [改写核心](ptx/rewrite_ptx.py) |
| 介质时序与回放 | HBF-EventLab 调度读取直至完成。PTX 回放重建时序后端，逐项核对记录的完成结果。矩阵门控和权重发布共用介质日志读写代码。 | [HBF-EventLab](third_party/hbf-eventlab) · [PTX 回放](src/ptx/media_trace.cpp) · [图适配器日志](src/common/media_log.hpp) |
| 安装与命令入口 | 安装时记录程序和动态库的哈希，运行或回放前选定适配器并校验产物。 | [安装配置](scripts/configure.ps1) · [命令分派](scripts/gpu-ra.ps1) |

## 验证结果

使用随附的 44-token 提示词生成一个 token，三种方法均返回 ID 32。每种方法的 151,936 个输出 logits 均与各自的原生 CUDA 参考逐字节一致。独立回放分别复现了 291,152 次 PTX 首次页读取、4,608 个矩阵子请求和 36,864 次发布读取。PTX 的完整序列化 KV 状态也与原生参考逐字节一致。[验证报告](docs/validation.md) · [Linux 验收 JSON](docs/linux-sm89-verification.json)

从仓库根目录使用新的输出目录，可复跑同一组检查。

```sh
pwsh -NoProfile -File scripts/verify.ps1 -Output ./runs/model-check -Model ./models/Qwen3-0.6B-F16.gguf
```

## 相关工作

HBF-EventLab 依据 OCP HBF 规范建立事务级离散事件模型，用于研究主机请求、设备资源和调度策略如何共同影响访存延迟。其论文也展示了如何结合真实 GPU 的计算活动与模拟的 HBF 访问延迟，估算首个 token 和后续 token 的生成时间。GPU_RA 沿用这一仿真后端，进一步把等待落实到推理执行中的具体权重访问。[HBF-EventLab 论文](https://arxiv.org/abs/2611.19861)

同一研究方向上的 HBFSim 将 HBF 时序、容量和热效应引入真实 GPU 推理，用于研究这些因素对工作负载的影响。GPU_RA 关注权重读取与 CUDA 计算之间的依赖，并提供可以独立回放的请求记录。[SlugLab/HBFSim](https://github.com/SlugLab/HBFSim) · [上游版本与许可证](THIRD_PARTY_NOTICES.md)
