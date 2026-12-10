# 平台验收与证据 / Platform acceptance and evidence

[中文首页](../README.zh-CN.md) · [English overview](../README.md) · [版本与基线](../VERSION_MAP.md) · [实验工作流](../reproduction/EXPERIMENTS.md)

## 验收判定 / Verdicts

| 实验 / Experiment | 端点 / Endpoint | 判定 / Verdict | 报告 / Report |
| --- | --- | --- | --- |
| llama.cpp Qwen3 与 PyTorch F1 · 双平台 V2 | Linux · RTX 6000 Ada | 26/26，按勘误离线重评 | [实验报告](../reports/v1-platform-v2-linux-001/README.md) · [重评结果](../reports/v1-platform-v2-linux-001/linux-v2-erratum-1-results.json) |
| llama.cpp Qwen3 · Windows 权重子集 | Windows · RTX 5070 | 3/3，按页门控、区域就绪和 embedding | [实验报告](../reports/v1-platform-v2-win-subset-001/README.md) · [逐项矩阵](../reports/v1-platform-v2-win-subset-001/windows-case-matrix.json) |
| vLLM TinyLlama embedding r1 | Linux · RTX 6000 Ada | 12/12，50/50 checks | [实验报告](../reports/platform-vllm-001/README.md) · [逐项矩阵](../reports/platform-vllm-001/case-matrix.json) |
| vLLM TinyLlama embedding r1 | Windows · RTX 5070 | 12/12，50/50 checks | [实验报告](../reports/platform-vllm-win-001/README.md) · [逐项矩阵](../reports/platform-vllm-win-001/case-matrix.json) |
| vLLM OLMoE 专家 W2 | Linux · L20 | 10/10，47/47 checks | [实验报告](../reports/platform-moe-001/README.md) · [逐项矩阵](../reports/platform-moe-001/l20/case-matrix.json) |

双平台 V2 清单共 29 项，其中 26 项适用于 Linux。Windows 的 3/3 对应单独验收的权重子集。早期矩阵门控另有运行报告。[冻结用例清单](../tests/platform/cases-v2.json) · [Windows 子集范围](../reports/v1-platform-v2-win-subset-001/windows-case-matrix.json) · [早期矩阵门控报告](../reports/v1-platform-matrix-001/README.md)

## 公开回放与证据保留 / Replay and retention

`platform-2026.12.06` 的 Release 附件包含 OLMoE L20 的 base、hold 原始回放记录及配套成本表。两条记录均可按首页在 CPU 上回放。Linux GPU 复跑说明列出获取模型、构建、校准和运行的步骤。[Release 与附件](https://github.com/ZeePgm/GPU_RA/releases/tag/platform-2026.12.06) · [CPU replay](../README.md#replay-the-olmoe-request) · [CPU 回放](../README.zh-CN.md#首次回放-olmoe) · [Linux GPU 复跑](olmoe/reproduce.md)

公开仓库提供报告、配置和文件身份清单。完整 logits、KV、逐次运行的 `run.json`、外部 `seals` 以及其他用例的完整原始轨迹来自各自的外置归档。[外置数据目录 / Sealed external data](../reproduction/EXPERIMENTS.md#版本与目录)

| 实验 / Experiment | 报告中的核验状态 / Verification | 逐区间预算日志 / Budget logs | 回执 / Record |
| --- | --- | --- | --- |
| 双平台 V2 · Linux | 10 次 `retained`，其余 12 次 `full` | 已清理 23 个文件，513,409,153 字节 | [清理核验](../reports/v1-platform-v2-linux-001/linux-retention-verification.json) |
| 双平台 V2 · Windows 子集 | `full` | 待批准 4 个文件，54,148,125 字节 | [核验与候选](../reports/v1-platform-v2-win-subset-001/windows-verification.json) |
| TinyLlama r1 · Linux | `full` | 待批准 2 个文件，22,238,215 字节 | [保留记录](../reports/platform-vllm-001/capability-status.json) |
| TinyLlama r1 · Windows | `full` | 待批准 2 个文件，22,244,475 字节 | [保留记录](../reports/platform-vllm-win-001/capability-status.json) |
| OLMoE · L20 | `full` | 待批准每套副本 2 个文件，6,720 字节 | [归档与候选](../reports/platform-moe-001/l20/artifact-inventory.json) · [封存核验](../reports/platform-moe-001/l20/final-verify.json) |

Linux V2 已清理的 10 次运行均记录 `report_committed=true` 和 `retention_committed=true`。由原始预算日志逐区间复算的部分已无法重做，回放记录、完整 logits、KV 和成本表可按保留清单核验。候选日志的实际清理需要按文件路径、字节数和 SHA-256 单独批准。[Linux V2 保留说明](../reports/v1-platform-v2-linux-001/README.md) · [日志保留流程](../reproduction/EXPERIMENTS.md#验收后的日志保留)

## 立项档案 / Registration records

原计划、立项台账和用例清单记录当时的设计状态。`DESIGN_INPUT_FOR_RUNNER_TO_BE_IMPLEMENTED`、`PROPOSED_NOT_IMPLEMENTED` 与 `planned_not_executed` 是冻结文件中的立项状态。当前判定见验收表，实验登记版本及固定基线见[版本与分支](../VERSION_MAP.md#平台实验的登记与发布)。

| 历史材料 / Historical source | 公开入口 / Published location |
| --- | --- |
| 工作区路线图及立项台账 | [路线图入口](platform-v2/GPU_RA_Platform_Roadmap.md) · [旧路径对应位置](platform-v2/GPU_RA_Platform_Roadmap_Revised.md#立项引用的公开位置) |
| 双平台 Plan v2 与 `GPU_RA_Platform_V2_Cases.json` | [冻结计划](platform-v2/GPU_RA_Dual_Platform_Plan_v2.md) · [冻结用例清单](../tests/platform/cases-v2.json) · [验收勘误](../tests/platform/cases-v2-erratum-1.json) |
| vLLM r1 与 `GPU_RA_vLLM_Acceptance_Cases_r1.json` | [冻结计划](vllm/implementation-r1.md) · [冻结用例清单](../tests/vllm/cases-r1.json) |
| 2026-11-04 后端基线 | [基线摘要](history/baseline-2026-11-04.md) · [基线说明](BASELINE_20261104.md) · [验证 JSON](validation/baseline-20261104.json) |

11 月 4 日基线的说明与验证 JSON 来自公开提交 `21568c8`，其中的命令和本机路径记录的是当时的工作环境。[历史原件](https://github.com/ZeePgm/GPU_RA/tree/21568c83074a3edaf273ff798187ab5ba7c8ec0b/docs)
