# OLMoE Linux 预备阶段报告

2026-12-05，`biglittle2` 的 NVIDIA RTX 6000 Ada 已完成模型准备、模块编译、短 GPU 用例和离线核对。按用户要求已撤下完整模型队列。完整 OLMoE 请求共 **0 次**。暂停时显存共 49,140 MiB，空闲 8,468 MiB。完整模型的 FP16 参数约 12.89 GiB，固定 KV 预算另需 512 MiB。

## 逐项判定

| 用例 | 本阶段判定 | 依据 |
|---|---|---|
| MOE-C01 | 通过 | biglittle2 的 SM89、vLLM 0.11.2、Torch 2.9.0、Triton 3.5.0、固定的 OLMoE 三个分片和现有 EventLab 配置均已核对。 |
| MOE-C02 | 部分完成 | CPU 已核对 64 个专家的子区间、32,768 个 tile 坐标及旧别名规则。真实模型的 Prefill 路由、专家选择和 Decode 命中数尚待 stock 请求。 |
| MOE-C03 | 短用例通过 | 短用例覆盖 49,152 个 cache3 元素、16 个选中输出和 6,144 个归并输出，均满足预设 FP64 误差界。实载的 body/head PTX 权重读取已分类，专家描述为 −1 的分支在读取 W2 前返回。 |
| MOE-C04 | 短用例通过 | 短用例独立执行 1 次预热和 3 次校准。受控执行完成 512 个 tile、16,384 次选中读取、4 次冷页读取和 508 次 READY 复用。base、hold 与匹配原生输出逐位一致，4 次 hold 均观察到 CUDA NotReady。 |
| MOE-C05 | 未运行 | 真实 worker 的 native-partitioned 参考、模型成本表和 READY 计划尚未生成。 |
| MOE-C06 | 未运行 | 完整模型 base 请求未启动，模型 logits、有效 KV 和完整请求目标时间尚无结果。 |
| MOE-C07 | 未运行 | 完整模型 hold 请求未启动，完整请求的 base/hold 数值与目标时间尚无配对结果。 |
| MOE-C08 | 短用例通过 | 别名读取、错误 storage/generation 和重叠的 body/head 均被拒绝。首 tile 的错误路由触发设备拒绝，选中读取为 0。相邻第 8 行可读，无命中时为 0 个 tile、0 次冷页读取。 |
| MOE-C09 | 未运行 | 尚无本轮完整模型的 base/hold 记录，未执行这两份记录的公共回放及损坏副本检查。 |
| MOE-C10 | 部分完成 | 候选 bridge 通过旧 embedding 短回归，公共回放器重现旧 Linux 记录。F1 引用原回执。本轮完整模型的交付验收待续。 |

C03、C04、C08 均取得计划要求的短用例证据。原清单的 C02 前置条件仍待真实路由确认，完整平台验收保持待续。[原用例清单](../../tests/olmoe/cases-v1.json) · [逐项判定与运行 ID](case-matrix.json)

## 运行身份和核验

集成基线为 `5ce17ec6b9904e0a86e0b48a93085ae29c6846f3`，包含已交付的 `248476e`。模型固定为 `allenai/OLMoE-1B-7B-0924` 的 `6d84c48581ece794365f2b8e9cfb043c68ade9c5`。模块用 CUDA 13.2 构建。环境登记使用 `57a792b`，最终短用例使用 `96c81a2`。模型权重、二进制和原始轨迹保存在服务器外部数据目录。[本轮实验定义](../../experiments/platform-moe-001/experiment.json) · [阶段证据](preparation-evidence.json)

短用例使用固定专家 7、3 个 token 和 2 个实际命中位置。全部 cache3 输出与舍入后的 FP64 参考最多相差 1 ULP。选中投影、完整 cache3、原生归并的最大误差与各自预设界之比分别为 0.4695、0.2670、0.4998。短用例在 GPU 与既有作业共享期间执行，成本表仅用于同一短用例。模型专用成本表尚待采集。[数学回执](math-001.json) · [原生权重读取审阅](native-exclusion-proof.json) · [PTX 短用例回执](short-001.json)

共登记 6 次运行，5 次通过，1 次失败。`cpu-001` 的测试样本缺少来源字段 `checkpoint_identity`，公共 inventory 拒绝了该样本。补齐字段后以新 ID `cpu-002` 重跑通过，两份记录均保留。实验分支为 `codex/exp-platform-moe-001`。恢复工作从 C02 的真实 stock 请求和专家选择继续。[首次 CPU 核对](cpu-001.json) · [修正后的 CPU 核对](cpu-002.json) · [旧 embedding 回归](old-embedding-001.json)
