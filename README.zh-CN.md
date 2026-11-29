# GPU_RA

[English](README.md)

GPU_RA 把真实 CUDA 推理中的权重读取接入高带宽闪存（HBF）时序仿真。llama.cpp 在 GPU 上执行 Qwen3。内核首次访问已登记的权重页时，改写后的 PTX 会等待 HBF-EventLab 完成读取，再使用该页上的数据。权重保存在 GPU 原分配中，KV 缓存使用原生 F16。

| 接入方法 | CUDA 计算何时继续 | 观测范围 |
| --- | --- | --- |
| `ptx`（默认） | 4 KiB 页的首次访问等待介质完成。同一次 prefill 或 decode 内的后续访问复用该页的完成状态。 | 支持图中的全部 311 个权重张量，覆盖类型转换、矩阵向量乘、广播和行索引四类内核。 |
| `matrix` | 一个矩阵的所有 4 KiB 子请求完成后，图回调放行原矩阵乘。 | 第 10 层 FFN 的 gate、up、down 三个投影。CUPTI 测量原生计算区间。 |
| `publish` | CUDA 按 warp 读取数据，组装出完整矩阵，发布回原 GPU 分配后放行消费者。 | 相同的三个投影，按 512 字节读取、4 KiB 成批处理。 |

## 快速开始

已验证的环境为 Windows x64、RTX 5070（SM120a）、带 CUPTI 的 CUDA Toolkit 13.0.2 和 Visual Studio 2022 C++ Build Tools。安装 VS 的 CMake 与 Ninja 工具、Git、PowerShell 7 和 Python 3.11 或更新版本。构建会获取固定版本的 llama.cpp，HBF-EventLab 的运行源码包含在项目内。

```powershell
git clone https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH
$gpu = './build/install/gpu-ra.ps1'
& $gpu capabilities
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

协议自检只需 GPU。它在三个阶段各做两次 F16 转换，在线与回放应得到相同的六次页读取和最终介质时钟。每次记录使用新目录。

## 运行模型

准备指定的 Qwen3-0.6B F16 GGUF，核对 SHA-256 后执行以下命令。仓库提供权重来源、转换命令和文件身份。[模型准备](docs/checkpoint.md)

```powershell
$model = './models/Qwen3-0.6B-F16.gguf'
& $gpu run --model $model --prompt-file ./examples/prompt.txt --max-new-tokens 1 --media-config ./configs/ptx.json --output ./runs/ptx-result
```

一个输出 token 对应一次 prefill。将生成上限改为两个 token，若首个输出未结束生成，还会执行一步 decode。单请求最多接受 256 个输入 token，上下文长度为 512。在上述配置上，全模型 PTX 运行可能需要数十分钟。

## 记录和回放

```powershell
& $gpu run --method matrix --model $model --prompt-file ./examples/prompt.txt --max-new-tokens 1 --media-config ./configs/matrix.ini --mode record --trace-scope media --trace-dir ./runs/matrix-trace
& $gpu replay --trace ./runs/matrix-trace
```

三种方法都支持介质回放。选择 `publish` 时使用 `configs/publish.json`，选择 `ptx` 时使用 `configs/ptx.json`。回放读取轨迹头、介质配置和分块数据，使用匹配的适配器重新计算完成结果，无需加载模型。[运行参数、时钟与诊断](docs/usage.md)

## 核验

```powershell
python -m unittest discover -s ptx -p 'test_*.py'
./scripts/verify.ps1 -Output ./runs/verification -Model $model
```

在随附的 44-token 提示词上，三种方法都生成了 token `32`，全部 151,936 个 logits 与各自原生参考逐字节一致。PTX 服务了 291,152 次首次页读取，矩阵门控完成 4,608 个子请求，只读权重发布完成 36,864 次 warp 读取。核验脚本还重放介质轨迹，并比较 PTX 的完整序列化 KV 状态。[核验结果与条件](docs/validation.md)

编译期改写位于 [ptx](ptx)。三个运行入口分别位于 [src/ptx](src/ptx)、[src/matrix](src/matrix) 和 [src/publish](src/publish)。介质配置位于 [configs](configs)，构建与运行脚本位于 [scripts](scripts)。上游版本和许可证见[第三方声明](THIRD_PARTY_NOTICES.md)。
