# GPU_RA 的版本与分支

GPU_RA 将真实 GPU 上的权重和 KV 访问接入 HBF 介质仿真。各版本及平台分支分别维护自己的构建入口、适用范围与验收记录。

| 分支 | 实现与已验证能力 |
|---|---|
| `main` | FFN 权重访问计时。使用原生 F16 KV，支持单层、选定四层和全部 28 层的复现配置。 |
| `codex/v2-readonly` | 完整 FFN 权重读取与发布。使用原生 F16 KV，提供原生对照、GPU 轨迹采集和在线读取。 |
| `codex/v3-joint` | 两条已验证路径。按实际 GPU 地址对 311 个权重在线计时，使用原生 KV。选定 FFN 权重和分页 KV 也可共用一个介质服务。 |
| `feat/Platform` | 以 `--version platform` 管理推理框架接入、统一入口和公共时钟的实验。 |

从所在分支的 [README](README.md) 进入构建和最小运行。V3 实现位于 `joint/source/`。窗口读取、KV 舍入误差溯源等名称描述各自的用途。原实验 ID 和阶段参数保留在 [实验工作流](reproduction/EXPERIMENTS.md) 对应的历史配置中。

## 平台实验的登记与发布

实验定义中的 `version` 和 `base_ref` 记录立项时使用的登记版本和基线分支，`base_commit` 固定当时的基线提交。发布分支汇集已交付的实现和报告。复现一份既有运行时，用该次报告中的执行提交和报告提交定位材料。Plan v2 是双平台方案的修订号。

| 实验 | 登记版本 | 登记时的基线分支 | 固定基线提交 | 发布分支 |
| --- | --- | --- | --- | --- |
| [矩阵门控](experiments/v1-platform-matrix-001/experiment.json) | `v1` | `main` | `21568c8` | `feat/Platform` |
| 双平台 V2 [Linux](experiments/v1-platform-v2-linux-001/experiment.json) / [Windows 权重子集](experiments/v1-platform-v2-win-subset-001/experiment.json) | `v1` | `main` | `082e41b` | `feat/Platform` |
| [TinyLlama · Linux](experiments/platform-vllm-001/experiment.json) | `platform` | `feat/Platform` | `372ccbe` | `feat/Platform` |
| [TinyLlama · Windows](experiments/platform-vllm-win-001/experiment.json) | `platform` | `feat/Platform` | `248476e` | `feat/Platform` |
| [OLMoE · Linux](experiments/platform-moe-001/experiment.json) | `platform` | `feat/Platform` | `5ce17ec` | `feat/Platform` |

双平台 V2 的 `082e41b` 可从 `feat/Platform` 的 Git 历史取得。报告、清单和保留核验的入口见[平台验收与证据索引](docs/platform-status.md)。

## 历史复现

| 版本 | 历史交付快照 |
|---|---|
| V1 | `70d0787fa749a292dd196bb587994f5a9eb0bf83` |
| V2 | `e890debd0d9d2c064bd4da9c715547f8d269e03c` |
| V3 | `f4b754c8e228064364bc25877dbb39c698a2c167` |

在持有相应历史提交的仓库中检出交付快照，使用该快照的 `reproduction/verify_checkout.py` 核对配套清单。各次实验的执行提交和报告提交分别见对应运行报告。

模型与归档载荷放在外置数据目录。使用 [数据索引](DATASETS.json) 和 [实验工作流](reproduction/EXPERIMENTS.md) 中的数据根配置恢复或核验。早期工程记录见 [2026-11-04 基线](docs/history/baseline-2026-11-04.md) 和 [KV 舍入误差溯源](https://github.com/ZeePgm/GPU_RA/blob/21568c83074a3edaf273ff798187ab5ba7c8ec0b/docs/numerics/kv-rounding-diagnosis.md)。
