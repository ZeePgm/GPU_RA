# 工作区回答准则

本项目的实验对象是真实 GPU 接入的 HBF 仿真。当前没有 HBF 硬件，这是工作区的默认背景。

所有面向用户的回答（含进度更新和最终回复）都直接使用这一背景陈述结果。省略「不代表硬件收益」「需要硬件校准」及同类防御性说明，也无需在每次回答中重申默认背景。仅在用户明确询问相关硬件问题时展开。报告实验时，照常说明影响当前结论的具体条件、测量不确定性与判定结果。

## 后续 GPU_RA 实验

- 平台接入与优化实验遵循 [GPU_RA 接入平台与分阶段优化实验](GPU_RA_Platform_Roadmap.md)。从文末台账的当前条目续接，每轮将实际报告、判定和下一步回填同一文档。
- 新实验在独立 `GPU_RA` 仓库及工作树中进行；当前根目录保留历史现场和总账。统一使用 `python reproduction/experiment.py new/start/finish/verify` 管理实验，完整步骤见 `repository-prep/GPU_RA/main/reproduction/EXPERIMENTS.md`。
- 每个实验使用唯一 ID，运行 ID 不复用；从所属版本基线派生 `codex/exp-ID` 分支及独立工作树，默认位置为 `GPU_RA/experiments/ID`。版本基线分别为 v1=`main`、v2=`codex/v2-readonly`、v3=`codex/v3-joint`。V3 的实现修改位于 `joint/source`，不能用继承自第一版的根目录 `src` 代替。
- Git 保存 `experiments/ID/{experiment.json,config.json}`、`reports/ID/RUN.{json,md}` 及 `evidence/ID/RUN/manifest.json`。外部运行根为 `GPU_RA-local-data/runs/ID/RUN`，保存 `run.json`、配置快照、生成的启动脚本和日志，模型输出位于其 `data/` 子目录；runs 与配置的数据根目录 `GPU_RA-local-data/bundles` 同级。归档载荷也留在外部 bundles 中，不上传 raw、模型、构建产物或缓存；`data.local.json` 等本机路径配置必须被忽略。
- `--input` 的输入快照保存在外部共享 `inputs/<sha256>`，运行 `run.json` 记录哈希和大小。`finish` 同时登记 `DATASETS.json` 的 `experiment_runs` 索引及一次写入的外部 seals 封存锚点；入口不自动提交或推送。
- 先将源码、脚本、配置及实验定义提交为 A，并保持工作树干净，再执行 `start --id ID --run RUN [--input FILE ...] -- 实际命令`。`start` 只冻结代码、输入和参数并生成外部运行根下的 `launch.ps1`，随后退出；下一步用 PowerShell 7 直接执行 `pwsh -NoProfile -File <launch.ps1路径>`，不手写第二套启动脚本。
- `start` 支持整参数占位符 `{run_dir}`（外部运行根下尚不存在的 `data/`）、`{resource_root}`（完整扫描根）、`{config}`（已提交配置），登记时解析并记录模板和实际 argv。调用原科学 runner 时直接登记其命令，例如 `-- python path/to/actual_runner.py --output "{run_dir}" --resource-root "{resource_root}"`，参数按实际 runner 支持填写；不额外编写长期驻留的 Python 包装器。
- 生成脚本还提供 `GPU_RA_RUN_DIR` 和 `GPU_RA_RESOURCE_ROOT`；自定义科学程序可在运行时读取环境并创建输出目录，不要提前创建 `data/` 或让父 PowerShell 提前展开变量。模型前预检、模型后身份收尾，计时期间不保留额外 Python 控制包装器，不改原科学资源守卫。失败及中断记录保留，不复用目录替换样本。
- 完整资源根优先使用外层原工作区 Git 根，否则使用共同工作树管理根。实验工作树会改变旧 V3 runner 的默认扫描根；直接登记该 runner 时必须显式传 `--resource-root "{resource_root}"`。不得缩小范围、修改原守卫，或利用目录迁移漏检其他实验进程。
- 用 `finish --id ID --run RUN --verdict passed|failed|inconclusive --conclusion TEXT` 形成数据清单和报告，再提交报告 B。B 引用实际运行的 A，不伪造自指提交。代码或运行条件变化后使用新提交和新运行，不混合样本。
- `verify` 检查可追溯性和文件身份；哈希一致不能替代科学验收。不得由入口自动批准科学结论或修改数值、资源和统计阈值。完成验证后通过 merge/PR 合回所属版本；第二、三版不合入 `main`。
- 历史 manifest、冻结验收器及原运行脚本的身份校验继续保持；不得为新源码变化重写历史清单或放宽验收。改实现的实验应建立自己的候选源码/构建身份及验收入口。

- 最终交付前，`verify` 必须显示 `report_committed=true` 并给出报告提交 B；未提交报告的核验仅作预检。

## 实验日志保留与清理

- 默认长期保留代码、脚本、配置、输入身份、报告及必要参考结果（如完整logits、KV状态/哈希/版本和生命周期结果）；逐lane时间、逐请求、GPU活动、逐块明细等大体积原始轨迹仅作短期验收证据，不默认长期保留几十GiB。
- 每次实验结束并完成验收、提交报告B及完整核验后，必须主动向用户说明拟清理范围、大小和保留项，询问是否清理日志。只有用户明确批准后才能执行；未回复或拒绝均不得自动清理。本次批准不作为后续实验的自动批准。
- 失败、中断和未完成验收的记录默认保留，不能借清理覆盖失败样本。清理不能降低运行时的数值、资源、依赖或统计验收标准。
- 删除前记录用户批准、精确文件路径/字节/SHA-256及完整核验结果，将清理计划提交后再逐文件执行；保留清理结果和外部锚点。不得删除代码、配置、报告、必要参考结果、共享输入/CAS或模型，不得重写原manifest、报告和seals来掩盖缺失。
- 清理后普通完整verify仍保持严格；使用显式 `python reproduction/experiment.py verify --id ID --run RUN --retained` 核验保留证据及批准清单之外的所有文件。必须明确报告全量原始轨迹已删除、不能重新逐条复算，不能将保留证据核验表述为原始数据仍完整。交付时 `report_committed=true` 且 `retention_committed=true`。
