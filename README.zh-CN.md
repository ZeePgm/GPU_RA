# GPU_RA 接入平台

[English](README.md) · [验收与证据索引](docs/platform-status.md)

GPU_RA 用来研究一次推理中哪些 GPU 计算必须等待读取权重页。真实 GPU 执行模型、专家路由和权重加载，产生 logits 和 KV 缓存。HBF-EventLab 调度选中范围内的模拟介质请求。平台记录每次读取完成、就绪信号（`READY`）与 GPU 消费之间的依赖，因而可以在 CPU 上独立回放这次请求的目标时钟。[HBF-EventLab](third_party/hbf-eventlab) · [公共回放器](src/core/replay.cpp)

在 Linux L20 上，OLMoE 的 32-token 预填充（Prefill）命中一次选定专家，触发 4 次冷页读取。随后一个解码步（Decode）自然绕开该专家，选区读取为 0。将 4 次就绪发布各延迟 20 ms 后，两次请求的实际墙钟分别为 **161.114479 ms** 和 **241.351316 ms**，各自的记录均重建出 **13.195628888 ms** 的目标时间。[路由选择](reports/platform-moe-001/l20/selection.json) · [正式回执](reports/platform-moe-001/l20/model-acceptance.json)

## 首次回放 OLMoE

使用版本标签 `platform-2026.12.06` 及配套的 `olmoe-l20-replay-v1.zip`（269,277 字节）。回放只用 CPU，需要 Git、Python 3.11+、PowerShell 7（`pwsh`）、CMake 3.24+、Ninja 和 C/C++17 工具链。Windows 使用 Visual Studio 2022 的 x64 Developer PowerShell。附件包含两份原始记录、冻结成本表、阶段读数和所需的第三方源文件。

前三条命令用于公开发布后获取标签和附件。已有同名标签的干净检出和本地附件时，将 ZIP 放在检出目录旁，直接执行最后一行。在 Linux 上，若 Python 入口名为 `python3`，相应替换 `python`。

```sh
git clone --config core.longpaths=true --branch platform-2026.12.06 https://github.com/ZeePgm/GPU_RA.git
cd GPU_RA
curl --fail --location --output ../olmoe-l20-replay-v1.zip https://github.com/ZeePgm/GPU_RA/releases/download/platform-2026.12.06/olmoe-l20-replay-v1.zip
python -B reproduction/replay_olmoe.py ../olmoe-l20-replay-v1.zip --output ../olmoe-replay-check
```

输出目录须为新目录。`replay-check.json` 给出每个阶段的读取计数，并将两次回放的终态和四类语义哈希分别与原回执核对。两次目标耗时均为 `13195628888 ps`，终点均为 `13199973692 ps`，待完成父读均为 `0`。负例在记录副本的 `header.json` 成本表中将 `1/prefix` 的成本从 `599074000` 改为 `599074001 ps`，重建容器摘要后，公共回放器返回 `PROFILE_BOUNDARY_MISMATCH`（退出码 8），目标值为空。[回放及负例](reports/platform-moe-001/l20/replay.json) · [Linux GPU 复跑命令、模型与资源](docs/olmoe/reproduce.md)

发布快照为 `23d69fe1722d0793e217bf215ebcb4cfaf2f20fa`。在 Windows x64 上从本地标签干净检出，用附件重新构建 Host 回放器后，两份记录和成本负例均通过核对。[干净检出的回放回执](provenance/platform-2026.12.06-replay.json)

## Linux 与 Windows 实测范围

表中的「权重范围」指实际受控的存储或子区间。tile 是 CUDA 消费者处理的一个权重分块。Prefill 处理整段输入，Decode 使用本次请求生成的第一个 token 继续推理。

| 框架与模型 | 系统与 GPU | 权重范围与消费者 | 阶段和实测结果 |
|---|---|---|---|
| vLLM 0.11.2 · TinyLlama-1.1B-Chat-v1.0 | Linux · RTX 6000 Ada | 完整 `model.embed_tokens.weight`，131,072,000 B，由 worker 内的 FP16 embedding 分块读取 | Prefill / Decode 为 2,048 / 64 个 tile、16 / 1 个冷页。目标 **8.578403774 ms**。12/12 个用例、50/50 个子项通过。[Linux 回执](reports/platform-vllm-001/README.md) |
| vLLM 0.21.0+cu132 · 同一 TinyLlama | Windows x64 · RTX 5070 | 同一完整 embedding，Windows 配对 CUDA DLL，FlashAttention 2 | 同样完成 67,584 次源读取，复用已就绪页 2,095 次。目标 **10.561343774 ms**。12/12 个用例、50/50 个子项通过。[Windows 回执](reports/platform-vllm-win-001/README.md) |
| vLLM 0.11.2 · OLMoE-1B-7B-0924 | Linux · L20 | 第 0 层专家 30 的 W2 前 8 行，16 KiB。受控模块计算选区投影，Triton 执行相离的补集 | Prefill 路由命中 1 次，256 个 tile、8,192 次源读取、4 次冷读、252 次复用。Decode 选区读取为 0。10/10 个用例、47/47 个子项通过。[L20 回执](reports/platform-moe-001/README.md) |
| llama.cpp · Qwen3-0.6B / 1.7B F16 | Linux · RTX 6000 Ada | 按名选择整个存储。0.6B 覆盖 conversion、MMVF、binbcast、getrows，另测 embedding 分块与第 3 层 FFN down 区域读取 | 两个模型均跑 Prefill / Decode。1.7B 在线路径分别服务 6,176 / 6,145 页，embedding 首触 33 页，区域路径有 2 个父读。[Linux 分项判定](reports/v1-platform-v2-linux-001/README.md) |
| llama.cpp · Qwen3-0.6B F16 | Windows x64 · RTX 5070 | `blk.10.ffn_gate.weight` 按页或按区域，`token_embd.weight` 由 getrows 分块读取 | 两阶段按页各服务 1,536 页。区域合计 2 个父读、目标 18.626507604 ms。embedding 首触 32 页、目标 20.030188104 ms。两块权重子集 **3/3** 通过。[Windows 分项判定](reports/v1-platform-v2-win-subset-001/README.md) |
| PyTorch 2.9.1 · F1 公共 C 接口回归 | Linux · RTX 6000 Ada | 从 Qwen3-0.6B 导出的整块 gate 权重，6,291,456 B，由无偏置的 eager `F.linear` 读取 | Batch 1 两轮目标 338,302,604 ps，batch 8 单轮 169,359,302 ps。直接或经别名无票据读取均在首个矩阵乘转发前被拒绝。[F1 回执](reports/v1-platform-v2-linux-001/p4-release-002.cases.json) |

Linux 的 llama.cpp、PyTorch 及公共平台检查合计 **26/26**。现行规则按各自的 TF32 配置核对数值。两种配置的输出关系为 `DIFFERENT`，固定 TF32=0 的 P1–P4 共 21 项通过。该判定复用了原始记录。Windows 的 F1 兼容性检查引用 Linux 回执，Windows 的模型实测范围见上表。[现行 26 项判定](reports/v1-platform-v2-linux-001/linux-v2-erratum-1-results.json) · [Windows 回归来源](reports/platform-vllm-win-001/capability-status.json)

两端 TinyLlama 均产生 `[0, 29874]`。stock、分块原生、base 和 hold 的 embedding、完整 logits 和有效 KV 在各自端点逐字节相同。OLMoE 产生 `[187, 187]`，选中投影、归并、完整 logits 和有效 KV 匹配同配置的分拆原生参考。三组 vLLM 数值均来自单请求、FP16、TF32=0、eager、TP=PP=1 的受控分段调度。两张 TinyLlama 成本表分别在各自的软件栈和 GPU 上采得。[TinyLlama Linux](reports/platform-vllm-001/capability-status.json) · [TinyLlama Windows](reports/platform-vllm-win-001/capability-status.json) · [OLMoE 比较](reports/platform-moe-001/l20/numeric-comparison.json)

## 一次冷读如何进入目标时钟

以 OLMoE base 的第一个冷页为例。Prefill 的 token 19、top-8 路由槽 7 选择了专家 30。事件 6–7 记录设备首触和父读提交，目标时刻为 603,418,804 ps。事件 8–11 记录 EventLab 完成读取、主机发布 READY、GPU 满足该页依赖和 tile 完成，目标时刻为 603,636,026 ps。这次读取暴露了 217,222 ps 等待。在 hold 中，4 个冷页都在 READY 放行前实际观察到 CUDA `NotReady`。[范围与地址](reports/platform-moe-001/l20/selection.json) · [base 记录清单](evidence/platform-moe-001/ali-base-002/manifest.json) · [hold 记录清单](evidence/platform-moe-001/ali-hold-002/manifest.json)

**目标耗时 = 冻结的原生 GPU 计算 + 暴露的介质等待。** 四页初始化完成后开始计时。计算成本按窗口取三次 CUPTI 采样的中位数，再将各窗口相加。三次采样各自的计算合计为 13.205525、13.197952、13.185290 ms。下表的计算、等待与目标值在 base 和 hold 中相同。墙钟列是每组一次实测，阶段列取 worker 的 `wall_ns`，整次请求列取引擎的 `request_wall_ns`，后者还包括阶段边界外的开销。[冻结窗口](reports/platform-moe-001/l20/compute-profile.json) · [阶段、墙钟与哈希](reports/platform-moe-001/l20/model-acceptance.json)

| OLMoE L20 | 冻结 GPU 计算（ms） | 暴露等待（µs） | 目标耗时（ms） | base 墙钟（ms） | hold 墙钟（ms） |
|---|---:|---:|---:|---:|---:|
| Prefill | 9.030486 | 0.868888 | 9.031354888 | 127.360942 | 207.609437 |
| Decode | 4.164274 | 0 | 4.164274000 | 28.248659 | 28.029768 |
| 整次请求 | 13.194760 | 0.868888 | **13.195628888** | **161.114479** | **241.351316** |

四次延迟发布实际累计 80.157956 ms。附件的 `base/request-0/witness.json` 和 `hold/request-0/witness.json` 保留逐阶段墙钟，各自的 `engine-result.json` 保留整次请求墙钟。[逐页延迟观测](reports/platform-moe-001/l20/model-acceptance.json)

## 从结果追到具体执行

A 是 GPU 实际运行的提交，B 是保存该次报告的提交。「汇总」给出逐项验收的归档提交。各行使用同一发布快照，运行 `git rev-parse 'platform-2026.12.06^{commit}'` 可取得完整发布提交。用 `git show <提交>` 可查看历史执行版本。表中 SHA-256 显示前 12 位，链接内保留全值。

| 代表案例 | A / B / 汇总 | 模型 revision | 加载模块、成本表与记录 |
|---|---|---|---|
| TinyLlama · Linux | `05629f8` / `ff16573` / `248476e` | `fe8a4ea1ffed` | native / PTX 模块 `f5754c83e48e` / `a972c2707a58`，成本表 `5f6ac277f7d5`。[模块与成本](reports/platform-vllm-001/capability-status.json) · [base](evidence/platform-vllm-001/base-sm89-002/manifest.json) · [hold](evidence/platform-vllm-001/hold-sm89-002/manifest.json) · [回放](reports/platform-vllm-001/replay-sm89-001.json) |
| TinyLlama · Windows | `d97b845` / `42a33ad` / `5ce17ec` | `fe8a4ea1ffed` | native / PTX DLL `e1c92d8dfbc3` / `9d444c184780`，成本表 `89c4d3cbc31b`。[模块与成本](reports/platform-vllm-win-001/capability-status.json) · [base](evidence/platform-vllm-win-001/base-sm120a-004/manifest.json) · [hold](evidence/platform-vllm-win-001/hold-sm120a-004/manifest.json) · [回放](reports/platform-vllm-win-001/replay-sm120a-004.json) |
| OLMoE · Linux | `f2c1f65` / `f6e6ccf` / `9aa827c` | `6d84c48581ec` | native / PTX 模块 `fe02f7774010` / `ab81d983fa1f`，成本表 `3179e2c0e941`。[模块](reports/platform-moe-001/l20/model-acceptance.json) · [成本](reports/platform-moe-001/l20/compute-profile.json) · [base](reports/platform-moe-001/ali-base-002.json) · [hold](reports/platform-moe-001/ali-hold-002.json) · [回放与负例](reports/platform-moe-001/l20/replay.json) |
| Qwen3-0.6B · Linux P3 记录与回放 | `d2ab60d` / `e66c923` / `c9fe3fa` | `c1899de289a0` | [实际 CUDA 模块](reports/v1-platform-v2-linux-001/linux-build-identities.json) · [在线、embedding 和区域记录、成本与回放](reports/v1-platform-v2-linux-001/p3-release-003.cases.json) |
| Qwen3-1.7B · Linux P4 | `e66c923` / `08df23f` / `c9fe3fa` | GGUF `daeb8e2d528a` | [CUDA 模块](reports/v1-platform-v2-linux-001/linux-build-identities.json) · [三条路径的成本与数值](reports/v1-platform-v2-linux-001/p4-release-002.cases.json) |
| PyTorch F1 · Linux P4 | `e66c923` / `08df23f` / `c9fe3fa` | Qwen3-0.6B `c1899de289a0` | [PyTorch 与加载产物](reports/v1-platform-v2-linux-001/linux-build-identities.json) · [两种 batch 的成本表和 batch 1 回放记录清单](evidence/v1-platform-v2-linux-001/p4-release-002/manifest.json) |
| Qwen3-0.6B · Windows 两块权重 | `f3858d6` / `1cf1e5f` / `ac2a354` | `c1899de289a0` | [DLL、两份本机成本表和 base/延迟对照](reports/v1-platform-v2-win-subset-001/windows-case-matrix.json)。该子集验收在线读取和延迟对照。[逐次核验](reports/v1-platform-v2-win-subset-001/windows-verification.json) |

OLMoE 的 RTX 6000 Ada 预备阶段完成短用例。完整模型的 stock 路由取自 L20 的 `f7a13fb`。L20 的分拆原生、校准、base、hold 均使用 `f2c1f65` 和环境锁 `ada1fc44ed76`。原生与校准加载同一 native 模块，两个正式请求加载同一受控模块并绑定同一成本表。TinyLlama 的历史记录头只提供 EventLab 介质配置。成本加 1 ps 的公共回放补测单独归档于 B `08489b8`。[预备阶段](reports/platform-moe-001/preparation-report.md) · [原生](reports/platform-moe-001/ali-native-002.json) · [校准](reports/platform-moe-001/ali-calibration-002.json) · [环境](reports/platform-moe-001/l20/environment.json) · [补测](reports/platform-moe-001/ali-cost-replay-002.json)

## 扩展一个用例

| 想改什么 | 从哪里入手 | 对照案例 |
|---|---|---|
| 权重名称或范围 | 先运行库存与范围审计，绑定存储、形状、别名和代次。已有消费者可沿用其分派接入，再由新输入重建页集合、tile、成本和数值参考。 | [Qwen 范围配置](tests/platform/cases-v2.json) · [从 0.6B 到 1.7B](reports/v1-platform-v2-linux-001/p4-release-002.cases.json) |
| GPU 或软件栈 | 登记实际设备、驱动、加载模块与算术设置。用本机原生参考预热一次、采样三次，再为 base 和 hold 绑定这张表。 | [TinyLlama 的 Windows 适配](reports/platform-vllm-win-001/README.md) · [L20 复跑](docs/olmoe/reproduce.md) |
| 消费者或算子 | 在真实分派点接入，为选中 load 提供地址和完成证据。若保留原生补集，核对加载的 PTX、实参和边界处分派，再比较完整模型输出。 | [OLMoE W2 分派审计](reports/platform-moe-001/l20/hook-review.md) · [原生补集证明](reports/platform-moe-001/l20/native-exclusion-proof.json) |

llama.cpp 的构建入口接受 `-CudaRoot <Toolkit目录> -PlatformV2 -PlatformTiles -PlatformHost`。构建后，可在任一平台的 PowerShell 7 中运行下列命令。协议检查使用新目录。最后一行需要按固定 revision 准备的 Qwen3-0.6B F16 模型。[构建脚本](scripts/build.ps1) · [Qwen 模型准备](docs/checkpoint.md) · [Linux 配置模板](tests/platform/linux-sm89.example.json) · [Windows 配置模板](tests/platform/windows-sm120a.example.json)

```powershell
./build/install/gpu-ra.ps1 capabilities
./build/install/gpu-ra.ps1 check-protocol ./runs/protocol
./build/install/gpu-ra.ps1 replay --trace ./runs/protocol
./build/install/gpu-ra.ps1 inventory --model ./models/Qwen3-0.6B-F16.gguf --output ./runs/m0-inventory
```

GPU_RA 自有代码的许可待权利人确定。各上游组件与模型的来源分别登记。[第三方声明](THIRD_PARTY_NOTICES.md)
