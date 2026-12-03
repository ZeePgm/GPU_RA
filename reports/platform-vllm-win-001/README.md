# Windows vLLM 平台接入验收 r1

2026-12-03，在本机 Windows x64 / RTX 5070（SM120a）完成验收。**12 项用例、50 个子项全部通过。** TinyLlama 的真实单请求包含一次 Prefill 和一次 Decode。选中 embedding 的 67,584 次设备源读取覆盖 17 个冷页，正式 base、hold 和两份公共回放得到同一目标时间 **10.561343774 ms**。现有 21 份运行记录均已全量核验。[逐项证据](case-matrix.json) · [能力、成本和计时结果](capability-status.json) · [逐运行核验](experiment-verify.json)

## 执行配置

沿用 r1 的模型、输入、两步请求、逐字节数值比较、页门控和回放判据。原计划指定 Linux / SM89，本次按用户要求在 Windows / SM120a 建立本机参考和成本。使用 Python 3.12.10、Windows vLLM 0.21.0+cu132、PyTorch 2.11.0+cu130、FlashAttention 2、驱动 616.56。CUDA bridge 和设备模块由 CUDA Toolkit 13.0.2 构建，采集使用 CUPTI 2025.3.1。固定 TF32=0、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、eager、TP=PP=1。单机 worker 通过回环地址初始化，显存预留比例为 0.75，KV 缓存为 64 MiB。Windows wheel SHA-256 为 `091c42af6f8126db4b243c382e1c92449fe70cadaabc54ab9cde3ff4fa7ee616`，其原生加载依赖使用 xgrammar 0.2.0 和 apache-tvm-ffi 0.1.9。[Windows 上游构建](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.21.0) · [本机配置](../../experiments/platform-vllm-win-001/config.json)

模型为 TinyLlama/TinyLlama-1.1B-Chat-v1.0，revision 为 `fe8a4ea1ffedaf415f4da2f062534de366a451e6`。从 BF16 checkpoint 装载 FP16 权重，完整选中存储为 `model.embed_tokens.weight`，形状为 32,000 × 2,048，占 131,072,000 字节。输入是 100 至 115 的 token ID 序列重复两次，贪心生成两步。stock 路径执行原生 ATen embedding。受控路径在相同 vLLM worker 内，对这一权重调用经登记的专用 embedding 内核。范围覆盖选中存储的 ATen 分派和已登记 bridge 入口；外部 CUDA 扩展直接通过裸指针读取的路径在本次范围之外。[执行范围及绑定](capability-status.json)

## 逐项判定

| 用例 | 结果 | Windows 证据 |
|---|---|---|
| C01 基线、入口与环境 | 4/4 通过 | `feat/Platform` 的登记流程、默认 llama 路由、vLLM 路由和错误拒绝通过。正式链路关联同一环境锁。 |
| C02 权重来源与绑定 | 4/4 通过 | 核对 checkpoint 转换、运行时存储、设备地址及代次。完整存储初始化 32,000 页，`lm_head.weight` 独立。 |
| C03 成对设备模块 | 4/4 通过 | 从编译器 PTX 重建唯一的 F16 权重 load 改写，提取并核对两份最终 PE DLL 的设备映像。真实 worker 中的函数、加载路径、SHA-256 和 SM120 匹配。 |
| C04 两行 GPU fixture | 4/4 通过 | 192 个 tile、6,144 次源读取、2 次冷页读取、190 次复用。输出与独立 gather 逐字节相同，两个冷页均观测到 CUDA NotReady。 |
| C05 真实 worker 与原生参考 | 5/5 通过 | 两阶段原始 ATen 消费者分别触发 `vectorized_gather_kernel`、`indexSelectSmallIndex`。实测 I32→I64 转换。stock 与 native-tiled 的六份张量逐字节相同。 |
| C06 本机原生成本 | 4/4 通过 | 关闭采集预热一次，开启 CUPTI 采样三次。每次有 2,112 个 tile 和 8 个其他窗口。代表样本核对 2,658 条 GPU 活动，四次输出均与 native-tiled 匹配。 |
| C07 base 记录 | 5/5 通过 | Prefill/Decode 分别执行 2,048/64 个 tile、65,536/2,048 次源读取、16/1 次冷页读取、2,032/63 次复用，所有完成与时钟分量对账。 |
| C08 hold 记录 | 4/4 通过 | 17 个冷页各请求延迟 READY 20 ms，17/17 均观测到 NotReady，2,112 个 tile 全部完成。base/hold 的数值、语义哈希及目标时间一致。 |
| C09 准入与拒绝 | 4/4 通过 | 未授权的直接读取和别名读取均被拒绝，普通 lm_head 读取通过。错误存储、过期代次、错误索引三种试验的有效源读取均为 0。 |
| C10 公共回放 | 4/4 通过 | 公共入口回放两份正式记录并复现目标及哈希。篡改头部触发 `TRACE_ARTIFACT_MISMATCH`，删除完成事件触发 `MISSING_COMPLETION`，两者的目标均为空。 |
| C11 旧路径回归 | 4/4 通过 | 对既有 Windows llama 短 tile 重测 base、hold 和错误索引，并用原、新 Host DLL 实测 C ABI v1。六条继承路由的产品身份匹配。F1 引用原 Linux 回执，保留其执行端点。 |
| C12 交付与核验 | 4/4 通过 | 21 份运行报告均关联实际候选提交，提交后完整核验 620 个文件。阶段失败和最终判定均可追溯。 |

## 数值与计时

stock、native-tiled、base 和 hold 的输出 token 均为 `[0, 29874]`。每种执行均比较 Prefill/Decode 的完整 embedding（131,072/4,096 字节）、完整 32,000 维 logits（每步 64,000 字节）和有效 KV（720,896/743,424 字节）。KV 覆盖 22 层、两类 K/V、32/33 个有效位置、4 个头、每头 64 个 FP16 元素。三次采样与预热也通过同一逐字节比较。[逐张量身份](capability-status.json) · [原生参考](native-sm120a-004.json)

| 指标 | base | hold |
|---|---:|---:|
| 冻结 GPU 计算时间 | 10.557651000 ms | 10.557651000 ms |
| 暴露的介质等待 | 0.003692774 ms | 0.003692774 ms |
| GPU＋介质目标时间 | **10.561343774 ms** | **10.561343774 ms** |
| 实际请求墙钟，含初始化与诊断 | 3.640 s | 3.719 s |
| 其中初始化墙钟 | 2.766 s | 2.297 s |

hold 的 17 次实际延迟合计 475.6376 ms。请求墙钟每种模式各观测一次。Python 墙钟的分辨率为 15.625 ms，base/hold 的诊断分量分别记录为 0.000 s、0.015 s。设备活动窗口与目标时钟使用各自的采集记录。正式主模型请求总计 8 次，分别为 stock 1 次、native-tiled 1 次、校准 4 次、base 1 次、hold 1 次。[base 记录](base-sm120a-004.json) · [hold 记录](hold-sm120a-004.json) · [公共回放](replay-sm120a-004.json)

## 运行版本与失败记录

平台基线为 `248476ef549f8982c10aef41f8c097f65f76ea19`。正式模型执行候选 A 为 `d97b84550035514c96a1688a87375eec52aaf928`，离线逐项验收使用 `a825a9699c6b90a38c6b9b9f0d4c55d51430828e`。报告提交 B 为 `42a33adb30e48321d90f9f35e958ff25c74350c5`。21 份运行记录中 16 份通过、5 份失败，全部记录均显示 `report_committed=true`、`mode=full`。主模型成功请求采用同一候选与同一环境锁。[21 份回执和清单](experiment-verify.json)

| 早期运行 | 实际停止位置 | 已验证的处置 |
|---|---|---|
| [short-001](short-sm120a-001.json) | 查询 CUDA 内核属性时返回 invalid resource handle | 在注册该内核的 DLL 内查询，继续核对加载地址、文件哈希和设备架构。 |
| [stock-001](stock-sm120a-001.json) | xgrammar 的原生 DLL 无法装入 | 在隔离环境固定与 TVM FFI 0.1.9 匹配的 xgrammar 0.2.0。 |
| [stock-002](stock-sm120a-002.json) | TCPStore 连接虚拟网卡地址失败，持续重试 | 结束当次子进程，单机通信固定到 127.0.0.1。 |
| [stock-003](stock-sm120a-003.json) | 默认显存预留 10.96 GiB，高于当时空闲的 10.78 GiB | 将预留比例显式设为 0.75，沿用 64 MiB KV、原模型和数值配置。 |
| [legacy-004](legacy-sm120a-004.json) | 旧、新 Host 语义比较误将两次实测初始化墙钟也要求相等 | 两侧保留独立墙钟，对全部确定性结果、导出接口和错误返回作相等检查。[通过的回归](legacy-sm120a-005.json) |

旧 Windows P1、P2 的两个发布回执另行全量复核，均关联旧报告提交 `1cf1e5fb`。原有 Linux F1 的执行及报告身份单列于回归证据。本机 Host 回归实际打开并调用了原 DLL 和重建 DLL。[回归证据关联](capability-status.json)

## 证据保留

21 份回执当前覆盖 76,712,250 字节运行文件。完整张量、模块身份、冻结计划与成本、可回放的 base/hold 轨迹、故障与失败记录均保留。可另行清理两份成功运行的逐区间预算文件 `data/request-0/budget-intervals.jsonl`，base 为 11,124,680 字节，hold 为 11,119,795 字节，合计 22,244,475 字节。当前全部原始运行文件仍在。[保留清单](capability-status.json)
