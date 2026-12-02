# Linux vLLM 平台接入验收 r1

2026-12-02 在 `biglittle2` 的 RTX 6000 Ada（SM89）完成。按 r1 清单，**12/12 项、50/50 个子项通过**。TinyLlama 的真实 `LLM.generate` 请求在 Prefill 和 Decode 都通过了选中 embedding 的受控 CUDA 模块。两阶段选中权重的 GPU 读取、EventLab 完成约束、数值输出、目标时钟和公共回放均有实测回执。[50 个子项及证据](case-matrix.json) · [能力与计时数据](capability-status.json) · [全量核验](experiment-verify.json)

## 执行配置与范围

模型为 `TinyLlama/TinyLlama-1.1B-Chat-v1.0`，HF revision 为 `fe8a4ea1ffedaf415f4da2f062534de366a451e6`。vLLM 0.11.2 的已装 wheel 标记为 `g275de3417`，官方 v0.11.2 标签指向 `275de34170654274616082721348b7edd9741d32`。推理环境为 PyTorch 2.9.0+cu128、FlashAttention、FP16 权重及 KV、TF32=0。设备驱动为 595.99.02，配对模块使用本机 CUDA Toolkit 13.2 构建。TP=PP=1，eager，单请求，关闭图、异步调度、前缀缓存、chunked prefill 和推测解码。[环境与组件身份](capability-status.json) · [上游版本](https://github.com/vllm-project/vllm/commit/275de34170654274616082721348b7edd9741d32)

选中整个 `model.embed_tokens.weight`，32,000 × 2,048 个 FP16 元素，131,072,000 字节，32,000 页。checkpoint SHA-256 为 `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933`，转换后选中权重 SHA-256 为 `9a111cb9b6418f368b8905ab91eac077732d6ce2a54516acef6b9d060b921e23`。worker 查验了实际存储和别名，输出头使用独立存储。验证域包括实际 worker 的选中存储 ATen 分派及登记的原始 CUDA bridge。未登记扩展持裸指针直接发起的外部访问在覆盖域之外。[存储与绑定](case-matrix.json)

## 逐项判定

| r1 用例 | 判定 | 实测结果 |
|---|---|---|
| VLLM-C01 平台与入口 | 通过 | Linux 治理样例验证四条版本线。统一入口分派 vLLM 和旧 llama，拒绝框架冲突与变更的产品，运行登记绑定环境快照。 |
| VLLM-C02 权重与绑定 | 通过 | 已关联 checkpoint、加载后的 FP16、实际 GPU 地址、generation 与逻辑页。Prefill 的独立页预期为 100–115，Decode 为本次输出的 0。 |
| VLLM-C03 PTX 模块对 | 通过 | 原始和改写模块同源，重建改写文本并从两个已加载 ELF 分别核对内嵌 fatbin。唯一受管站点为 131072，索引 I64、源和输出 FP16。 |
| VLLM-C04 短 GPU 用例 | 通过 | 两行权重、索引 [0,0,1]。192 个 tile、6,144 次源读取、2 次冷页和 190 次复用。native、base、hold 与独立逐元素结果逐字节相同。 |
| VLLM-C05 真实 worker | 通过 | 同一 stock ATen embedding 在 Prefill 使用 vectorized_gather_kernel，Decode 使用 indexSelectSmallIndex。两次读取分别与 1/embedding、2/embedding 对账。真实 I32 输入经原生转换到 I64。 |
| VLLM-C06 原生成本 | 通过 | 1 次预热、3 次 CUPTI 采样，每次 2,112 个 tile 窗口及 8 个其他窗口。代表样本的 2,708 条活动逐窗口核验，全部 tile 在同一设备、context 和 stream。 |
| VLLM-C07 正式 base | 通过 | 共 2,112 个 tile、67,584 次受管源读取。两个阶段的 embedding、全词表 logits 和全部有效 KV 与匹配 native 逐字节相同。 |
| VLLM-C08 正式 hold | 通过 | 全部 17 个冷页各延迟发布 20 ms，17 次均在发布前测得 CUDA NotReady。释放后 2,112 个 tile 完成事件全部到达。目标、语义哈希和数值输出与 base 相同。 |
| VLLM-C09 范围与拒绝 | 通过 | 真实 worker 拒绝缺许可的直接读取和经 view 绕行，未选输出头正常。bridge 的错误 storage/generation 均为零发射。首 tile 错索引触发设备故障，整个消费者实际源读取为 0。 |
| VLLM-C10 公共回放 | 通过 | base/hold 各自回放还原同一目标、终态和哈希。错配 profile 触发 TRACE_ARTIFACT_MISMATCH；封套合法的缺完成记录触发 MISSING_COMPLETION。 |
| VLLM-C11 旧接口回归 | 通过 | 用候选公共组件重链接旧 llama 短 tile，检查 native/base/hold 和错索引。原 PyTorch 2.9.1+cu130 的 F1 B8 小回归通过。两份历史记录在原时钟合同下完整复现。 |
| VLLM-C12 交付核验 | 通过 | 21 份运行报告均引用真实执行 A，21 份清单均有外部封存锚点。报告提交后，Linux 全量 verify 核对 540 个文件、95,839,754 字节。 |

[正式 base 回执](base-sm89-002.json) · [正式 hold 回执](hold-sm89-002.json) · [两份回放与拒绝用例](replay-sm89-001.json) · [旧接口的离线复核](legacy-offline-001.json)

## 模型输出与目标时钟

固定输入为 100–115 顺序重复两遍，无额外 BOS。Prefill 产生 token 0，调度器将它送入 Decode，随后产生 token 29874。stock、未插桩分块模块、PTX base、PTX hold 均产生 `[0, 29874]`。每阶段逐字节比较 32,000 个 logits。有效 KV 覆盖 22 层、K/V、四个 KV 头、每头 64 维，Prefill 32 个位置、Decode 33 个位置。两个阶段实际比较的 embedding/logits/KV 字节数分别为 131,072/64,000/720,896 和 4,096/64,000/743,424。[数值比较回执](acceptance-offline-002.json)

| 阶段 | tile | 源读取 | 冷页父读 | 同阶段复用 | 冻结计算 ms | 暴露等待 ms | 目标 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill | 2,048 | 65,536 | 16 | 2,032 | 5.650931 | 0.003475552 | 5.654406552 |
| Decode | 64 | 2,048 | 1 | 63 | 2.923780 | 0.000217222 | 2.923997222 |
| 合计 | 2,112 | 67,584 | 17 | 2,095 | **8.574711** | **0.003692774** | **8.578403774** |

以上是指定 vLLM 受控分段配置下的 GPU＋介质目标时间。每个窗口对三次未插桩样本取中位数后冻结。三次单独采样的 GPU 活动总量分别为 8.585824、8.561271、8.583526 ms。两次正式记录结束时均无待完成父读。每次正式运行在目标区间前初始化 32,000 个页写，执行 591,999 个初始化内部事件。整个运行累计 610,087 个内部事件，实测单区间最多 1,064 个事件，单 tick 峰值为 67 个事件和 4 轮。[冻结表身份、窗口与预算](capability-status.json)

| 正式请求 | 模型加载 s | 请求墙钟 s | 其中 bridge 初始化 s | 其中诊断读回 s | 实际累计延迟发布 ms |
|---|---:|---:|---:|---:|---:|
| base | 2.579948 | 1.704475 | 1.384605 | 0.007279 | 0 |
| hold | 2.604687 | 2.075043 | 1.382613 | 0.007508 | 340.820499 |

请求墙钟包含初始化及诊断，两列是该请求的子计时。校准加载用时 2.605791 s，预热请求为 0.053015 s，三次采样请求分别为 0.323845、0.258935、0.256384 s。墙钟为单次观测。目标时钟使用冻结 GPU 窗口和公共 EventLab/TargetClock。[墙钟与运行数据](capability-status.json)

## 来源、异常和保留

审查基线 `1893f524`，治理提交 G 为 `372ccbe5`，正式 GPU 候选 A 为 `05629f8957a7901deb8c15937365fa8a203bdec8`，逐项离线核验候选为 `256df796`。21 份逐运行报告的提交 B 为 `ff16573da928fbbcf2ad8b90e2bc1836fc75f8de`。最终候选按预算完成 8 次正式链路的主模型请求，分别为 stock 1、tiled-native 1、校准 4、base 1、hold 1。前一候选另完成 6 次原生/校准请求，并在首次正式 base 进入 tile 前失败。下表记录所有失败运行。[逐运行提交、判定与清单](experiment-verify.json)

| 保留的失败运行 | 当时观察与处置 |
|---|---|
| [base-sm89-001](base-sm89-001.json) | 首次主模型 base 的计划含非规范数字类型，公共接口在第一条 tile 发射前拒绝。修复序列化后按新候选执行整套配对。 |
| [legacy-sm89-001](legacy-sm89-001.json) | 重链接旧回归入口时缺 Linux SONAME 定义。后续读取发布库的实际 SONAME 后编译成功。 |
| [legacy-sm89-002](legacy-sm89-002.json) | 旧短 tile 和 F1 在 GPU 上完成，末尾的离线检查曾要求历史 live PTX 记录给出目标时间。按原始历史回执逐字段复核，使用该次已保存的 GPU 输出。 |
| [acceptance-offline-001](acceptance-offline-001.json) | 首版核验器假设两个阶段使用同一 stock kernel。按原始 worker 记录分别核对 Prefill 和 Decode 的真实内核，新离线运行通过。 |

原始 GPU 记录、数值文件、成本表、失败输出和全部外部 seals 均已保留。可单独清理 base、hold 成功记录的两份 `request-0/budget-intervals.jsonl`，合计 22,238,215 字节（21.21 MiB），等待用户决定。保留范围包括可直接回放的正式记录、完整 logits/KV、校准活动、摘要、模型和共享输入。[保留清单](capability-status.json)
