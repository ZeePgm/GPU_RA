# GPU_RA 平台修订版路线图的公开索引

本页承接立项台账与 Plan v2 中的修订版路线图链接。P1–P7 沿用立项编号，双平台 V2 用例使用 `PLAT-P0` 至 `PLAT-P4`。原始设计及依赖关系见[冻结立项快照](roadmap-at-registration.md)和[双平台 Plan v2](GPU_RA_Dual_Platform_Plan_v2.md)。

## 5. 交付状态与简要记录

- 原路线图 P1–P4 定义了结果模式、PTX 核心、记录回放和统一入口。双平台 V2 的报告按各自的用例编号登记结果。[Linux 交付报告](../../reports/v1-platform-v2-linux-001/README.md) · [Windows 子集](../../reports/v1-platform-v2-win-subset-001/README.md)
- P5 保留原路线图中的开销测量与优化顺序。P6/P7 的 Linux CUDA 三法功能验收有独立回执。[立项定义](roadmap-at-registration.md#p5--根据实测开销选择优化) · [Linux SM89 验收](../linux-sm89-verification.json)
- 后续 TinyLlama 双端接入、OLMoE L20、发布回放及证据保留状态见[平台验收与证据索引](../platform-status.md)。

## 立项引用的公开位置

| 快照中的引用 | 可查阅的位置 |
| --- | --- |
| `GPU_RA_Platform_V2_Cases.json` 与平台 Linux 台账 | [冻结用例清单](../../tests/platform/cases-v2.json) · [Linux 实验报告](../../reports/v1-platform-v2-linux-001/README.md) |
| `repository-prep/GPU_RA/main` 的矩阵门控与实验工作流 | [冻结 V1 起点的矩阵门控](https://github.com/ZeePgm/GPU_RA/blob/21568c83074a3edaf273ff798187ab5ba7c8ec0b/experiments/gpu_ffn/README.md) · [实验工作流](../../reproduction/EXPERIMENTS.md) · [平台分支规范](../../AGENTS.md) |
| V2 的读取与发布、V3 的 PTX 改写 | [V2 公开源码快照](https://github.com/ZeePgm/GPU_RA/tree/v2-r3-readonly-20261115) · [V3 公开源码快照](https://github.com/ZeePgm/GPU_RA/tree/v3-joint-source-20261115)。立项快照引用的 `7276518`、`6a7ca26` 与后续 V2、V3 实验属于工作区历史。 |
| `GPU_RA_Independent_Development_Experiment_Plan.md`、`GPU_RA_Experiment_Revision_Solution.md`、独立交付复核与 `v2-exp1-qwen-hostram-001` | 工作区计划与报告，未随平台分支发布。 |
| `repository-prep/GPU_RA/linux-sm89-public` 的验收结果 | [当前分支中的 Linux SM89 回执](../linux-sm89-verification.json) |
