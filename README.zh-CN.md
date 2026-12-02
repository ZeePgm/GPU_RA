# GPU_RA 接入平台

[English](README.md)

GPU_RA 将高带宽闪存（High Bandwidth Flash，HBF）仿真接入模型推理中实际读取权重的 CUDA 操作。HBF-EventLab 调度每笔模拟读取并返回完成事件。在 `feat/Platform` 分支上，可以按名称选定一块权重，记录 CUDA 内核发起的读取，并追踪哪些计算必须等待读取完成。平台提供 llama.cpp 适配器，以及供 PyTorch 线性层使用的 C 接口。[HBF-EventLab](third_party/hbf-eventlab) · [C 接口](include/gpu_ra/platform_c.h)

## 双端验收范围

| 验收环境 | 覆盖范围 | 结果 |
| --- | --- | --- |
| Ubuntu，RTX 6000 Ada（SM89），CUDA 13.2 | P0 环境与参考检查 5 项，P1 权重选取与 CUDA 分派 4 项，P2 时钟与采集 6 项，P3 C ABI 与回放 5 项，P4 Qwen3-1.7B 与 PyTorch 6 项 | **26/26 通过** · [Linux 报告](reports/v1-platform-v2-linux-001/README.md) · [逐项判定](reports/v1-platform-v2-linux-001/linux-v2-erratum-1-results.json) |
| Windows x64，RTX 5070（SM120a），CUDA 13.0.2 | 选取 Qwen3-0.6B F16 的两块权重，验证下表中的三项机制 | **3/3 通过** · [Windows 报告](reports/v1-platform-v2-win-subset-001/README.md) · [逐项判定](reports/v1-platform-v2-win-subset-001/windows-case-matrix.json) |

Windows 三项均使用 44 个 token 的提示词完成预填充（prefill），再执行一个解码步（decode）。三项输出 token 均为 `[32, 6366]`，两个阶段的完整 logits 和最终 KV 缓存均与各自的本机原生 CUDA 执行逐字节一致。双端模型数值验收使用 `NVIDIA_TF32_OVERRIDE=0`。Windows 的两个目标时钟用例另固定 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。

| Windows 用例 | 选定权重 | 实际观测 |
| --- | --- | --- |
| `PLAT-P1-M0-W` · 在线按页读取 | `blk.10.ffn_gate.weight` | 首次访问选中的 4 KiB 页时等待读取完成。预填充和解码各服务 1,536 个不同页。 |
| `PLAT-P2-REGION-W` · 整区域读取 | `blk.10.ffn_gate.weight` | 两阶段各发出一次区域父读，合计覆盖 3,072 次下层读取，目标时间为 18.626507604 ms。 |
| `PLAT-P2-PTX-W` · 词嵌入行读取 | `token_embd.weight` | 1,440 个 tile 在预填充时首触 31 页，在解码时首触 1 页，合计复用已就绪页 1,408 次，目标时间为 20.030188104 ms。 |

目标时间等于 CUPTI 在原生 GPU 上测得的计算成本，加上计算实际需要等待的仿真存储时间。主机将每次就绪通知延迟 20 ms 后，Windows 的两个目标时钟用例均得到与各自基准组完全相同的目标时间。实际墙钟耗时在报告中单列。[Windows 时间与延迟对照](reports/v1-platform-v2-win-subset-001/README.md#目标时间与实际墙钟)

## 构建并运行首次检查

两端均需要 Git、Python 3.11 或更新版本、PowerShell 7、CMake 3.24 或更新版本，以及包含 CUPTI 的 CUDA Toolkit。Linux 使用 GCC 与 GNU Make，Windows 使用带 CMake 和 Ninja 的 Visual Studio 2022 C++ Build Tools。

```sh
git clone --branch feat/Platform --single-branch --config core.longpaths=true https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
```

**Linux**（Bash）

```bash
pwsh -NoProfile -File ./scripts/build.ps1 -CudaRoot /usr/local/cuda -PlatformV2 -PlatformTiles -PlatformHost
./build/install/gpu-ra capabilities
./build/install/gpu-ra check-protocol ./runs/protocol
./build/install/gpu-ra replay --trace ./runs/protocol
```

**Windows**（PowerShell 7，`CUDA_PATH` 指向 Toolkit 安装目录）

```powershell
./scripts/build.ps1 -CudaRoot $env:CUDA_PATH -PlatformV2 -PlatformTiles
$gpu = './build/install/gpu-ra.ps1'
& $gpu capabilities
& $gpu check-protocol ./runs/protocol
& $gpu replay --trace ./runs/protocol
```

协议检查无需模型，记录时使用新的轨迹目录。成功回放会返回 `passed`，并报告三个 epoch、六次已完成的读页请求以及后端请求已排空。

要查看 Qwen3-0.6B 的权重，先准备指定的 F16 检查点，再在任一平台执行以下命令。该检查点生成的 `inventory.json` 列出 311 个权重存储对象。[模型准备与 SHA-256](docs/checkpoint.md)

```sh
pwsh -NoProfile -File ./build/install/gpu-ra.ps1 inventory --model ./models/Qwen3-0.6B-F16.gguf --output ./runs/m0-inventory
```

## 复现指定权重的实验

目标时钟用例先对选定权重和输入执行 `native-audit`，用 `plan` 生成计划，再由 `calibrate` 采集原生计算成本。通过 `plan --compute-table` 绑定成本表后，执行 `run-plan`。验收入口串起这些步骤，核对完整输出、读取完成情况和目标时钟。[验收入口](scripts/verify-platform.ps1) · [用例清单](tests/platform/cases-v2.json) · [现行验收规则](tests/platform/cases-v2-erratum-1.json)

新运行先按对应平台填写一份本机配置，再用 `reproduction/experiment.py start` 登记命令。每份运行报告都指向实际执行的代码提交。Git 中保存报告、配置与 SHA-256 清单，模型、本机构建产物和已保留的原始输出存放在实验数据目录中。[Linux 配置模板](tests/platform/linux-sm89.example.json) · [Windows 配置模板](tests/platform/windows-sm120a.example.json) · [实验流程](reproduction/EXPERIMENTS.md) · [第三方来源与许可](THIRD_PARTY_NOTICES.md)
