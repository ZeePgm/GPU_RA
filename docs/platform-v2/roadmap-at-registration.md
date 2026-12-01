# GPU_RA 接入平台与分阶段优化实验

**当前实施状态见[修订版路线图及滚动台账](GPU_RA_Platform_Roadmap_Revised.md)。本文件保留 2026-11-28 初版设计。**

平台交付给运行模型的人。用户选择模型、输入和介质配置，默认通过 PTX 改写接入真实 GPU 计算，直接得到模型输出、耗时和运行状态。需要解释一次等待或数值异常时，可以指定记录范围，再离线检查这次运行。矩阵门控和显式读取发布继续作为可选择的方法。

**下一项工作是 P1。** 在 V3 的 Windows/NVIDIA 全权重路径上，让一次默认运行从源头省掉逐访问审计和快照，又能在请求失败或未排空时报告错误。P2 的 PTX 改写核心可同步提取，两者共用一次代表模型验证。此后依次交付可回放的记录和三种方法的统一入口。Linux 移植有独立排期，性能实验按测量结果选择。

本文维护平台的开发顺序和实验决定。原有外部只读载荷、G0–G6 和预算复核仍由各自的计划、报告追踪。其中可复用的结果直接引用，旧计划的 42 个性能样本用于它原先定义的比较。[独立开发计划](GPU_RA_Independent_Development_Experiment_Plan.md) · [预算修订](GPU_RA_Experiment_Revision_Solution.md) · [本地离线复核](repository-prep/GPU_RA/experiments/v3-independent-delivery-001/reports/independent/revision-20261128/README.md)

## 1. 从已有能力出发

| 平台方法（拟用名称） | 谁发请求，GPU 何时继续 | 可复用的起点 |
|---|---|---|
| `matrix` · V1 矩阵门控 | llama.cpp 即将消费指定 FFN 矩阵时，按矩阵发起介质读取。子请求全部完成后，放行原 GPU 算子。权重驻留显存，计算时长来自适配该负载的原生 CUPTI 计算表。 | `main@21568c8`。沿用 `OnlineAudit` 在线检查、完成后释放片段的做法，按构建和负载身份复用计算表。[矩阵门控实现与短例](repository-prep/GPU_RA/main/experiments/gpu_ffn/README.md) |
| `publish` · V2 显式读取与发布 | CUDA 读取核按批读选定矩阵，经等待、临时块、镜像矩阵，完整发布回框架原分配后，原算子消费。 | `codex/v2-readonly@7276518`。两种观测模式都应走在线 `live` 协议。历史入口的 `capture` 会设置 `bypass`。[读取与发布](repository-prep/GPU_RA/v2/experiments/readonly_f_compare/candidate.cpp) · [现有入口](repository-prep/GPU_RA/v2/reproduction/run_readonly_weights.py) |
| `ptx` · V3 原计算指令改写，主线 | 原计算的 load 以实际 GPU 地址匹配注册权重。全权重路径每阶段首次触达一个 4 KiB 页时请求服务，收到回执且到达截止时间后，原指令从原显存读取。 | 本地 `codex/v3-joint@6a7ca26`，实现位于 `joint/source`。固定短例已验证 311 个权重范围，KV 走原生路径。另有**选定 FFN + 分页 KV** 共用服务的独立结果，涵盖 KV 的读、写回、提交和回收。[V3 已验证范围](repository-prep/GPU_RA/v3/README.md) |

V1/V2/V3 指三种接入方法。引用旧实验时保留其原名和配置，包括 M1/M2/M3。能力表分别登记“全权重 + 原生 KV”和“选定 FFN + 分页 KV”，全权重与分页 KV 的统一容量管理待另行实现。

**V3 的两份起点证据各回答一个问题。** 正式短例使用 Qwen3-0.6B F16、44-token 预填充和一次单 token 解码，两个阶段分别服务 291,152 和 291,122 页。622 个算子输出摘要、两步完整 logits、KV 和输出 token 对齐同构建原生运行。运行提交 A 为 `bd8f77d0`，报告提交 B 为 `b85d46c7`。这些数值可作该短例的回归参考。[全权重正式报告](repository-prep/GPU_RA/v3/reports/v3-all-timed-001/README.md)

较晚的独立交付分支 `codex/exp-v3-independent-delivery-001@9ff31df` 复核了 `release-m3-preflight-002`。这对进程的 Native / timed 墙钟为 2.672 / 2,711.172 秒，其中介质初始化 33.649 秒，两段在线执行为 1,407.553 和 1,267.593 秒。原运行因两份覆盖文件超过旧文件上限判为 `failed`，离线复核确认其覆盖、数值和终态内容。在线区间内 GPU、Host 服务和等待重叠。各自占比以及关掉观测能省多少，需用新对照测量。该分支提供历史依据，新实验仍从所属版本基线派生。[原运行报告](repository-prep/GPU_RA/experiments/v3-independent-delivery-001/reports/v3-independent-delivery-001/release-m3-preflight-002.md) · [时间端点与复核结论](repository-prep/GPU_RA/experiments/v3-independent-delivery-001/reports/independent/revision-20261128/README.md)

## 2. 用户怎样使用平台

以下是**待实现的接口示例**。`run` 的默认选择为 `ptx` 和 `result`。方法、观测模式、数据管理路径和介质时序配置分别登记到有效配置中。已安装方法、支持的模型布局、dtype、内核、读写和 KV 路径可以查询。不支持的组合在运行前说明原因，运行时遇到意外模块或访问也要显式报告。

```text
gpu-ra run --model <model.gguf> --prompt <text> --max-new-tokens <n> --media-config <config>
gpu-ra run --method publish --model <model.gguf> --prompt <text> --max-new-tokens <n> --media-config <config>
gpu-ra run --method ptx --mode record --trace-scope media --trace-dir <dir> --model <model.gguf> --prompt <text> --max-new-tokens <n> --media-config <config>
gpu-ra replay --trace <dir>
```

| 模式 | 用户得到什么 | 始终执行什么 |
|---|---|---|
| `result`（默认） | 生成的文本或 token、耗时、必要的服务计数、成功或具体错误。可选保存小型结果和有效配置。 | 地址与边界检查、请求所有权、完成发布与可见性、消费前等待、错误唤醒、阶段与退出排空。 |
| `record`（显式开启） | 同一结果，再加所选范围的追踪目录、完整性状态和可回放范围。介质层记录请求、接纳、完成、依赖和错误。访问级细节按内核或张量选择，中间数值单独选择。 | 复用同一请求协议、数据路径、在线时序后端和错误处理。观测可改变墙钟和调度，记录范围应可识别。 |

普通 `run` 直接调用平台。实验登记器供开发者冻结对照和发布证据使用。把固定提示、历史参考文件和两个输出步骤放进复现配置。平台参数接收用户选择的输入和长度，并报告方法实际支持的范围。HBFSim 可参考的是改写、数据管理、时序后端和观测开关各自独立的设计。GPU 本地近似时序若以后加入，使用独立的后端名称与适用范围。[HBFSim 设计参考，固定提交](https://github.com/SlugLab/HBFSim/blob/696cc8418e2d2375cdfd249ca5833dfd97e1e0f2/README.md)

## 3. 实验顺序与交付条件

P1–P7 是路线图条目。正式实验 ID 和 RUN 在工作树创建与登记时分配，填入第 5 节。一项可拆成所属版本不同或研究变量不同的多个实验。

### P1 · Windows 上的 PTX 默认结果模式

**交付。** 先打通 `run` 的一条完整路径。现有 `HBFLAB_SAMPLED_AUDIT=summary` 只覆盖部分旧路线。全权重改写仍在 load 上更新时间、次数、位图或站点计数，页面服务为此分配、清零和下载数组，模型入口还导出完整 logits 和 KV 快照。在同一改写逻辑中生成 `result` 与带观测的变体，令结果变体从指令、内存、传输到文件四处都省去未选观测。逐项检查 Host 完成历史的用途，保留所有权和判重所需状态。把 `dump()` 内的设备错误、队列尾与已服务数一致、后端排空等检查移入两模式必经的阶段收尾。消费前的回执、地址与截止时间检查仍在访问路径执行。[全权重改写](repository-prep/GPU_RA/v3/experiments/v3-all-timed-001/rewrite_ptx.py) · [基础 load 探针](repository-prep/GPU_RA/v3/experiments/v3-five-timed-001/rewrite_ptx.py) · [页面服务](repository-prep/GPU_RA/v3/joint/source/adapters/llama_cpp/weight_page_service.cu) · [模型输出入口](repository-prep/GPU_RA/v3/joint/source/adapters/llama_cpp/weight_access_model.cpp)

**对照。** 用第 1 节的 V3 短例，同一候选源码、工具链、模型、输入、介质配置、KV 路径和阶段划分，比较原生、在线 `result`、同协议的详细观测变体。原生臂提供数值参考，两条在线臂用于衡量观测开销。首次验证用独立比较入口核对完整 logits、KV、输出 token 和实际服务页，沿用该短例的原数值判据。需额外采集的数值或页明细单列为验证运行。另以实际默认二进制、不带诊断选项测量用户路径。

**判定与下一步。** 对照生成的 PTX、分配/复制记录和输出目录，核实结果模式的详细审计指令、专用数组、对应的设备至主机传输字节和明细文件均为零。逐臂给出进程墙钟、预填充/解码耗时、观测专用显存、传输及写盘字节。两条在线路径通过相同的请求守恒、等待、失败传播和排空检查。用一个错误回执或未排空的定向用例验证关闭记录时仍报错。另用受支持的不同输入或输出长度跑通默认入口。功能成立即交付 Windows 结果模式，报告实测耗时差与不确定性。若仍慢，用 P5 定位。

### P2 · 提取可复用的 PTX 改写核心

**交付。** 将 PTX 改写核心从当前实验脚本中提取出来。核心输出改写后的 PTX 和位点清单，设备运行时负责范围查询、发起请求与等待，Windows 和 Linux 适配层各自负责构建与模块加载。先接源码可控的 llama.cpp 编译期路径。P1 的两种变体共用同一套解析和协议生成。

**对照与判定。** 对相同 PTX 用独立夹具检查普通及谓词 load（含谓词为假）、地址偏移、访问宽度、向量、范围首尾和跨页情形。按实际能力测试正确处理或明确拒绝。为不受支持的 store、原子、异步复制和无法改写的模块给出诊断。再用 P1 模型检查四个实际编译单元，分别报告“静态位置已改写”“实际加载了哪个产物”“代表负载动态命中哪些范围”。注册成功本身无法回答后两项。改写后的原指令、数值、页面所有权和错误行为通过对照后，对外提供独立 pass 和可查询的支持表。动态模块接入可复用此核心，另行排期。[全权重构建入口](repository-prep/GPU_RA/v3/joint/reproduction/full_weight_timing/build.ps1) · [现有 Windows PTX 编译适配](repository-prep/GPU_RA/v3/experiments/v3-q-auto-001/compile_ptx.py)

### P3 · 可选记录与离线回放

**交付。** 先实现 `--trace-scope media` 和 `replay`，随后按诊断需要加内核、张量和数值选项。轨迹头注明版本、方法、范围、输入、有效配置和时钟单位。对选定范围流式分块写出，保存可关联的请求 ID、阶段、依赖、接纳、完成、错误和终态。若跨越筛选边界，补齐因果前提或标记该范围只能查看。模型运行结果和轨迹完整性分别返回。

**对照与判定。** 用同一在线配置记录一个包含请求与完成的短例。离线用记录的输入驱动同版本介质后端，比较接纳/完成对应关系、模型时间、依赖与排空终态。在轨迹副本中删块、截断或改动一条依赖，验证能定位缺口并拒绝完整回放。模拟记录写满，检查运行状态与记录状态均可见，且 `result` 可在无追踪目录时独立运行。可复用已有 19 个 LOCAL 会话各两次的 CPU 回放与变异用例。介质轨迹能解释当次请求的处理过程。追查提前消费需要相关访问记录。改变容量、时延或调度策略若会反馈到 GPU 访问，应重新执行工作负载。[已有 CPU 回放与证据范围](repository-prep/GPU_RA/experiments/v3-independent-delivery-001/reports/independent/revision-20261128/README.md)

### P4 · 三种方法共用一个入口

**交付。** V1、V2 适配 P1 的参数和结果格式及 P3 的记录协议。共用配置解析、请求生命周期接口、介质服务、错误和结果格式，保留各方法的请求粒度及放行点。平台入口按方法选择带版本与构建身份的适配器，列明当前安装和支持的组合。适配器分别在各自基线开发、验证和合回，集成配置锁定三方构建身份。

**对照与判定。** V1/V2 先用 Qwen3-0.6B F16 的单层 FFN gate/up/down 短例，在各方法内比较同构建原生、结果和记录。V1 检查矩阵全部子请求完成后才放行，V2 检查分批读取、原分配可见完整发布后才消费。V3 复用 P1 与 P3 已匹配的构建及短例。再从同一用户入口分别选择三法，实际取得模型结果和可回放的介质记录。向任一方法传不支持的配置，须指出具体方法和限制。验收按各方法的数值和服务单位，对外同时给出运行示例及支持表。

### P5 · 根据实测开销选择优化

先做阶段计时，可从 P1 开始。记录进程端到端墙钟、模型加载、介质初始化、预填充/解码、Host 服务活跃区间、GPU 执行与等待、观测下载、快照和写盘。分列 Host 单调钟、GPU 时间和介质模型 tick，标记并发区间及无法拆分的部分。必要时只给一个代表阶段加诊断端点。以未加诊断的默认路径衡量最终收益。

| 何时值得做 | 一次只改变什么 | 如何决定保留 |
|---|---|---|
| GPU 热路径显示同 warp 对同页重复查找或争抢 | 对照现有逐 lane 路径与按活跃掩码、范围和页面选 leader 的路径，包含分歧、谓词为假、跨页、多 warp 同页用例。 | 同一阶段全局首次触页所有权、唯一服务、回执和各 lane 的等待/消费均正确。按同页集中和分散负载报告开销，再看代表模型的净变化。 |
| 队列有待处理页和空闲名额，同时观察到等待当前批排空 | 现行最多 16 请求一批，批内完成可提前发布。对照同一并发上限的持续补入，显式约定 FIFO、接纳 tick、同时到达与完成的先后。 | 定向用例验证无重复、遗漏或超前消费，报告在途数、排队、模拟完成时间及墙钟。改变到达时序或调度含义时，登记为独立策略，按策略结果解释。 |
| 重复扫描、改写或编译占用明显的启动时间 | 先测冷启动和相同输入的热启动，再分别启用布局、PTX 或编译产物缓存。键绑定相关输入内容、pass/设备运行时、观测变体、目标架构、工具链及构建选项。 | 热缓存产物身份和值与冷构建一致。改变模型布局、模式或目标架构时，相关项失效。报告准备时间、缺失代价和完整运行耗时。 |

每个候选在运行前写清目标负载、主指标、可接受的回退、配对次数与判定规则。固定工具链、模型输入、并发资源和后端配置，区分冷/热，在相近条件下交错运行基线和候选。报告每对差值或比值、重复数、中心值和波动区间。只做一次的结构或功能对照可证明已省去哪项工作。稳定提速需独立重复。若收益小于波动或语义失败，登记不确定或失败并保留基线。P5 候选互相独立，Linux 交付无需等待三个候选全部完成。

### P6 · Windows 与 Linux x86_64 的 NVIDIA 路径

**交付。** 以 P1–P4 已交付的 Windows 入口作为对照，将 P2 同一改写核心接到 Linux 编译、主机绑定、链接与模块加载。现行脚本依赖 `CommandLineToArgvW` 和 `ptxas → fatbinary → cl` 的步骤，需要独立 Linux 适配。若选用 PTX Compiler API，可用它编译或缓存设备代码，框架绑定和加载仍由适配层完成。[现有编译脚本](repository-prep/GPU_RA/v3/experiments/v3-q-auto-001/compile_ptx.py) · [NVIDIA PTX Compiler API](https://docs.nvidia.com/cuda/ptx-compiler-api/index.html)

**对照与判定。** 每个系统先验证目标模块实际执行，再按所用内存类别、对齐、原子范围和发布/获取顺序检验双向可见性。用边界地址、延迟完成和失败唤醒检查等待与回收。每个平台分别与同平台、同构建的原生结果比对，通过代表 PTX 模型的结果模式、记录与回放。对宣称支持的 V1/V2 运行 P4 选层短例。登记 OS、工具链、驱动、GPU/SM 和已通过的方法。第二个平台通过实机代表模型后更新支持表，墙钟与调度顺序分别报告。

正式 Linux 实验还需要适配登记器。当前生成的 `launch.ps1` 会检查 Windows x64。先为同一 `new/start/finish/verify` 工作流补 Linux 执行适配，保留生成脚本、完整资源扫描、进程树收尾和运行身份，再登记实机运行。这个依赖属于开发者的实验流程，普通用户仍直接调用 `gpu-ra run`。[当前启动脚本生成器](repository-prep/GPU_RA/v3/reproduction/experiment.py)

### P7 · 第二种 NVIDIA 架构与后续覆盖

有第二种实际可用的 NVIDIA 架构后，为该目标重建产物，验证选择正确模块、运行时真实命中、Host/GPU 协议和本机原生数值参考，随后在支持表加入对应 SM。扩展其他模型、dtype 或内核时，一次增加一种明确范围，先检查实际编译/加载覆盖，再跑最小代表模型。动态注入、GPU 本地近似时序、全权重与分页 KV 的统一容量路径各自需要独立设计和实验证据。

## 4. 实验如何登记

正式开发实验按[工作区准则](AGENTS.md)和[GPU_RA 实验规程](repository-prep/GPU_RA/main/reproduction/EXPERIMENTS.md)执行。每一轮在 `experiments/ID/config.json` 中先定研究问题、唯一改动、对照、输入、计时端点、数值/协议判据与统计规则。实施改动时建立候选自己的源码、构建身份和验收入口，历史清单继续绑定原提交。

1. 用 `python reproduction/experiment.py new` 从所属基线建唯一实验 ID、`codex/exp-ID` 和独立工作树。V1 回 `main`，V2 回 `codex/v2-readonly`，V3 回 `codex/v3-joint`。V3 实现改在 `joint/source`，改写器与构建入口沿本版实际引用定位。
2. 提交代码、实验定义与配置为 A，确认工作树干净。用 `start --id ID --run RUN` 登记实际 runner 和输入，冻结模型/输入身份。按 runner 支持使用整参数占位符。旧 V3 runner 显式传 `--resource-root "{resource_root}"`。由 PowerShell 7 直接运行生成的 `launch.ps1`。资源扫描覆盖完整工作区，计时期间只保留原科学运行所需进程。
3. 按实际结果 `finish --verdict passed|failed|inconclusive --conclusion …`，提交报告、索引与 manifest 为 B。`verify --id ID --run RUN` 返回 `report_committed=true` 和 B 后回填台账，合回所属版本。失败、中断与未决结果保留原记录，修改条件后分配新 RUN。
4. 结果模式默认只产生必要结果。记录模式的大轨迹留在外部运行根。代码、配置、模型/输入身份、报告及必要数值参考长期保留。完成验收、B 和全量核验后，列明拟清理路径范围、字节数和保留项，询问当次批准。获准后按规程先提交精确清单，再逐文件清理并 `verify --retained`。台账写明完整原始轨迹已删、无法逐条复算，记录 `report_committed=true`、`retention_committed=true` 及外部锚点。

## 5. 持续维护台账

2026-11-29 起，P1–P5 的实际交付状态、实验判定和下一步集中维护在[修订版第 5 节](GPU_RA_Platform_Roadmap_Revised.md#5-交付状态与简要记录)。下表为立项时的快照。

2026-11-30，P6/P7 新增公开整合版在 Ubuntu 24.04.5、RTX 6000 Ada 和 CUDA 13.2 上的三法实机功能验收。PTX、矩阵门控、显式发布均通过同机原生数值对照和完整介质回放。[验收结果](repository-prep/GPU_RA/linux-sm89-public/docs/linux-sm89-verification.json) · [当前台账与后续范围](GPU_RA_Platform_Roadmap_Revised.md#5-交付状态与简要记录)

同一文件滚动更新。开始一项时填实际实验 ID、工作树/所属版本和当前阻塞。提交 A 后填入执行身份。每次 `finish` 和最终 `verify` 后追加运行行，链接所属版本的 `reports/ID/RUN.md`，保留原判与局限。面向用户的命令、默认行为和支持范围发生变化时，同步更新第 1、2 节，并给出首次通过的报告。更改优先级要在变更记录写明依据和新的下一项。

| 条目 | 当前状态 | 本项结束后用户能做什么 | 下一动作或依赖 |
|---|---|---|---|
| P1 默认结果 | 待建，优先 | 在 Windows 直接拿到 PTX 模型结果 | 从全权重改写、页面服务与模型入口拆出观测，建立首个候选 |
| P2 PTX 核心 | 待建，可与 P1 并行 | 查询指令支持和实际模块，复用同一 pass | 提取改写核心，与 P1 共用短例 |
| P3 记录与回放 | 待建 | 指定范围记录，离线解释请求 | 复用 CPU 回放器，接 P1 的在线协议 |
| P4 三法入口 | 待建 | 从同一个命令选择矩阵、发布或 PTX | 锁定三方适配器与构建，复用 P1/P3 契约 |
| P5 开销优化 | 待测量选项 | 查看默认路径的耗时，使用经比较有效的优化 | P1 建立干净基线，按阶段端点选择候选 |
| P6 Linux | 待建 | 在已验证的 Windows/Linux 组合运行与回放 | P2 核心可用后可开始适配。实机完成代表负载 |
| P7 第二种 SM | 待环境 | 按支持表在另一 GPU 架构运行 | 确认设备、驱动和构建目标后登记 |

**运行记录模板**（每个实际 RUN 追加一行，一项可关联多个 RUN）。

| 条目 / 版本 | 实验 ID / RUN | 代码 A / 报告 B 与链接 | 工作负载、对照及关键结果 | 科学判定 / 核验 / 保留状态 | 决定与下一步 |
|---|---|---|---|---|---|
| 待登记 | — | — | — | — | 首条填入 P1 的实际运行 |
| P6/P7 · V2 Host RAM | `v2-exp1-qwen-hostram-001/probe-20261201-001` | `50f8c90` / `cc7bbfb` · [小数据自检](repository-prep/GPU_RA/experiments/v2-exp1-qwen-hostram-001/reports/v2-exp1-qwen-hostram-001/probe-20261201-001.md) | 两种供数路径各 256 次读，RAM 的 256 次 GPU 确认全部到达 | passed，完整核验，原始数据保留 | 已进入模型运行 |
| P6/P7 · V2 Host RAM | `v2-exp1-qwen-hostram-001/a-20261201-001` | 同上 · [A 原生](repository-prep/GPU_RA/experiments/v2-exp1-qwen-hostram-001/reports/v2-exp1-qwen-hostram-001/a-20261201-001.md) | 47-token 提示，四步输出 `red green blue` 后 EOS，生成 113.554 ms | passed，完整核验，四步 logits 保留 | 作为同期数值参考 |
| P6/P7 · V2 Host RAM | `v2-exp1-qwen-hostram-001/b-20261201-001` | 同上 · [B 时序](repository-prep/GPU_RA/experiments/v2-exp1-qwen-hostram-001/reports/v2-exp1-qwen-hostram-001/b-20261201-001.md) | 512 次读取，生成 194.697 ms，各步 logits 与 A 一致 | passed，完整核验，原始数据保留 | 作为同范围时序对照 |
| P6/P7 · V2 Host RAM | `v2-exp1-qwen-hostram-001/c-20261201-001` | 同上 · [C 联合报告](repository-prep/GPU_RA/experiments/v2-exp1-qwen-hostram-001/reports/v2-exp1-qwen-hostram-001/README.md) | RAM 实读 520,192 B，512 次消费确认，生成 322.272 ms，各步 logits 与 A 一致 | passed，完整核验，报告已提交，原始数据保留 | 本轮结束，待当次日志保留决定 |

**变更记录**

| 日期 | 改动与依据 |
|---|---|
| 2026-11-28 | 建立平台路线图。从全权重正式结果和 11 月 28 日离线复核出发，优先交付 V3 默认结果模式与公共 PTX 核心。当前条目均为规划，尚无本路线图的新运行。 |

## 双平台方案 V2 的 Linux 实验

实验 `v1-platform-v2-linux-001` 接续 12 月 1 日的 Host RAM 记录。V1 实验分支 `codex/exp-v1-platform-v2-linux-001` 的集成提交为 `66fe0f393f392d40ad7ca252cfad3328f7b13914`。工作目录为 `biglittle2:~/GPU_RA_platform`。本轮从 PLAT-P0 开始，Linux 适用 26 项。[实施方案](GPU_RA_Dual_Platform_Plan_v2.md) · [冻结案例](GPU_RA_Platform_V2_Cases.json) · [实验记录](repository-prep/GPU_RA/experiments/v1-platform-v2-linux-001/reports/v1-platform-v2-linux-001/README.md)
