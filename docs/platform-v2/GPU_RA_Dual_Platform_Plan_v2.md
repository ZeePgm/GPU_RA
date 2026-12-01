# GPU_RA 平台：双端实施与验收方案 V2

**日期：2026-12-01。计划版本：2。配套清单：`GPU_RA_Platform_V2_Cases.json`（29 项）。公开产品源码锚点：`dff80177c565776295d861619a51c9fb5e3633c4`。**

**文档性质：待实施的开发与验收规范。** 本次修订检查了公开固定快照、上一版计划和本轮审阅意见，未修改 GPU_RA 源码、创建开发分支、执行 GPU 实验或操作服务器。公开源码已核查；本地开发线、AGENTS.md、实验管理器及最新台账的事实来自用户本轮审阅，须在 `PLAT-P0-BASELINE` 核验。不能把公开快照的路径和祖先关系直接套到本地 V1/V2/V3。

“双端”是 **Linux / RTX 6000 Ada（SM89）** 与 **Windows / RTX 5070（SM120a）**。两端构建同一集成候选，各自保存模块身份、原生参考和本机成本表。这里的“计划 V2”不表示历史 `publish` 方法的 V2 分支；`*_v1` 的 API、profile、fixture 名称是各自的接口版本，不随计划版本批量改名。

阅读路径：第 0–2 节冻结目标、基线、分支和输入；第 3–7 节定义范围、时钟、接口与证据合同；第 8–10 节固定预算、阶段和 29 项用例；第 11 节定义复用与交接；附录 A 给出 C ABI；附录 C 逐项对应本轮审阅意见。配套 JSON 与本文是同一份验收规范的两种表示，不能分别维护不同事件名或判定条件。

### V2 的确定性修订

1. **一个合法实验分支贯穿 `PLAT-P0..PLAT-P4`。** 从管理器登记的本地 `v1` 创建 `codex/exp-ID`，显式集成固定公开快照，保留本地管理文件并吸收 `082e41b` 校准增量。产品布局以公开快照为锚；本轮不自动回流三条版本线。第 2.0 节冻结具体规则。
2. **继续历史路线图，不重用 P 编号。** 旧 P1–P7 保持原意；新增三个轻量门禁，总数由 26 项变为 29 项：`PLAT-P0-BASELINE`、`PLAT-P0-IDENTITY`、`PLAT-P1-HOOK-REVIEW`。不新增完整模型与框架的组合矩阵。
3. **统一构建和证据身份。** PDL 禁用覆盖整个 ggml-cuda；SM89 与 SM120a 使用各自有效的证据。native-audit 与受控路径共享 hook 源码，PTX 成本来自真正未改写的匹配模块。
4. **统一 16 个规范事件及其状态映射。** validator、reducer、record、replay 使用同一枚举；启动竞态按实际 GPU 触发或成功 Host 提交证明处理，不能让服务线程等待可能被 GPU 等待反向阻塞的 Host API 返回。
5. **冻结可执行的资源政策。** 一次不采集的预热、三次正式采样；初始化前 256 页在同一 Session 中估算预算后继续；分别报告每预算区间峰值和累计事件，禁止把 `2e9` 当整次初始化上限。

上一版已补入的 **PTX 正式目标时间能力继续作为核心交付**：真实 embedding load 触发页服务，受控单 warp tile 结合 EventLab 完成依赖和冻结原生成本输出有效目标时间。必需正例不能用 live 模式的空目标值或 region 结果替代。实际模型推理墙钟始终测量；目标值预测的是明确的受控执行模型，适用范围见第 5.9 节。

历史交叉引用：[GPU_RA_Platform_Roadmap_Revised.md](GPU_RA_Platform_Roadmap_Revised.md)。随本文提供的该文件是可取得的历史快照加交叉引用补记；用户本地最新已交付状态与文末台账仍是实施依据，不能用历史快照回写覆盖。

## 0. 最终交付与实施原则

本轮结束时，平台应具备以下四项可以独立验收的能力：

| 能力 | 必须交付的结果 | 验收结论的边界 |
|---|---|---|
| 模型信息与机制分离 | 权重清单、范围选择、别名闭包、转换关系、真实消费者准入；新模型使用元信息和配置 | 对固定构建、工作负载和所选范围给出完整控制或具体缺口 |
| 独立目标时间 | PTX受控tile目标协调器、区域串行协调器、可复用的真正原生计算表；实际耗时与目标时间分栏 | PTX按需页触发与区域准备各有明确语义，前者必须独立验收 |
| 接入方式共享基础 | PTX 与区域门控共享存储身份、逻辑地址、请求/完成描述、状态与证据接口 | 共享语义不要求两个后端适配器立即合并成同一个执行器 |
| 模型与框架扩展 | Linux 上增加 Qwen3-1.7B F16；两端增加 PyTorch 原生 Linear 的受控路径 | 新模型为同家族尺寸泛化；PyTorch 为局部真实路径，尚非完整 Transformers |

平台需要提供两条可审查的归因链：

1. **范围与依赖归因**：这次运行选择了哪些逻辑权重，它们通过哪些真实消费者、转换和就绪依赖进入计算，是否存在范围内的绕过。
2. **时间归因**：目标时间由哪些原生 GPU 成本与 EventLab 完成依赖组成；实验本身的 CPU、协议、观测和等待开销分别是多少。

这两条链分别判定。数值输出正确不自动证明范围完整；范围完整也不自动证明目标时间有效。

scope是用户或case预先指定的放置/服务边界：S内按所选语义完整控制，S外保持原生。于是完整模型结果可以归因于“这份明确的S配置”，不能外推为全模型所有权重均在HBF上的结果。若以后选择全部权重，仍使用同一契约，并对全体实际消费者检查；不能把“不支持所以原生”混入S而继续称为完整。

### 0.1 预先冻结的三种能力组合

| `access_semantics` | `clock_mode` | 本轮责任与时间结论 |
|---|---|---|
| `page_first_touch_per_epoch_v1` | `ptx_serial_tile_target_v1` | **核心交付**。真实PTX load触发4 KiB页请求；单warp串行getrows tile、冻结同tile原生成本与EventLab完成依赖推进目标时间；必需正例target有效且非空 |
| `page_first_touch_per_epoch_v1` | `live_ptx_wall` | 保留现有并发PTX范围/协议诊断与实际推理耗时；该模式target为空，reason=`LIVE_DIAGNOSTIC_MODE`；不能替代上一行验收 |
| `region_ready_per_epoch_v1` | `serialized_target_v1` | 辅助公共机制与第二框架。每epoch首次消费storage前完成区域服务，再按冻结计算表推进目标时间 |

PTX目标模式的首个能力族固定为`llama.getrows_f16_serial_tile.v1`，选中完整`token_embd.weight`存储，实际模型执行Prefill和Decode；不是Host先读完整矩阵，也不是把region路径改名。目标语义明确为`prefix_folded_to_tile_entry_v1`：将每个小tile的PTX依赖点视为tile入口，整段原生tile成本计在依赖之后。它预测**这一受控分块执行模型**，不声称还原原生多CTA/多warp调度，亦不保证是原生性能的上下界。

单stream或算子串行本身并不能消除kernel内部并发。本轮用实际受控launch与同步建立可审查边界；任意MMVF、conversion等旧live能力不会自动获得target能力。选择了不满足该时间能力的范围时，`plan`返回`CLOCK_SCOPE_UNSUPPORTED`，不能静默改区域语义或以null通过正式target用例。

`page_first_touch_per_epoch_v1 + serialized_target_v1`及`region_ready_per_epoch_v1 + ptx_serial_tile_target_v1`均返回`UNSUPPORTED_CLOCK_COMBINATION`。支持矩阵由此表及第5.9节定义，不由是否存在一个数值时间字段决定。

### 0.2 固定推进顺序

PLAT-P0 冻结基线与用例 → PLAT-P1 存储和范围 → PLAT-P2 PTX目标时钟及区域公共机制 → PLAT-P3 公共接口与证据 → PLAT-P4 模型/框架验收。

每阶段的实现文件、固定输入、通过条件和失败处理均在后文规定。发生缺口时修复该契约内的缺口；不通过换模型、缩小声明范围、减少阶段或静默回退来把原用例改成通过。

本轮保持只读权重、CUDA0、单模型实例、单请求的受控执行条件。KV 与激活仍由框架管理；不同时开展量化、MoE、跨 GPU、服务调度、CUDA Graph、任意多 stream 或完整第二框架适配。

## 1. 现有实现核查与明确改动方向

所有源码事实均针对本文件标明的固定 commit；来源索引见第 12 节。主要核查入口为 PTX 模型/服务、公共 Model/Weights、matrix 时钟与现有验证脚本。[R2][R4][R5][R6][R9]

| 现有位置与事实 | 必须实施的改动 | 预期结果 |
|---|---|---|
| `src/ptx/model.cpp` 固定 M0 SHA、311 个张量、特定名称到 op/slot 的推断、每个权重恰好出现一次 | 改为 Inventory + ScopePlan + ConsumerOccurrence；固定断言迁入 legacy 回归数据 | 支持重复消费者、不同张量数量、尺寸与层号 |
| embedding 的页预期使用 `token_id / 2` | 用实际行字节数、stride、view offset 和输入索引计算页集合 | M1 行大小变化无需重写检查器 |
| `src/common/model.hpp::Weights` 固定第 10 层三块 6 MiB FFN，及 1024/3072 维度 | 从 ScopePlan 构造权重集合；矩阵类型/布局约束进入能力声明 | matrix 可以选择完整的任意受支持 storage |
| PTX pass 在构建期改写四个 TU；运行时判断登记地址并执行页门控 | 保留 pass 与设备协议；增加通用能力目录和实际 dispatch 绑定 | 新模型优先复用规则与构建产物，不按模型创建新实现 |
| `model_graph` 发现异常后设置 `invalid`，模型调用完成后才断言 | 增加框架路由检查和真实 CUDA 发射前准入；错误向上返回 | 选中范围内的未知消费者在实际发射前被阻止 |
| 原始 F16 权重可能先转为 F32，再由 cuBLAS 消费转换结果 | 显式登记 derived binding、producer、generation 与顺序依赖 | 转换原权重时服务一次，后续副本消费有可追溯依据 |
| PTX live服务线程使用最多16个请求的FIFO cohort；arrival为后端当前tick加1 | live保留；target新增单在途、显式逻辑arrival和完成边界接口 | target不从墙钟推导，也不借+1 ps掩盖后端注入边界问题 |
| matrix 已有 CUPTI gap/node/tail 表及 `compute + wait` 逻辑时间 | 提取公共协调器和成本采集器；增加PTX tile内实际触页与冻结成本的连接 | PTX与region均有Host开销隔离的正式目标语义 |
| 固定getrows提供逐元素gather/cast/store；其launch可由实际行/列参数描述 | 为选定F16 embedding增加单warp、单tile、逐次同步launch；保留原数学操作 | 无需模型专用PTX规则即可建立首个可实现的PTX目标时间路径 |
| 默认 result 没有可选逐访问观测分配；record 可独立回放 | 以 Host 侧计数、集合摘要和流式 hash 增强 result；完整 trace 仍按需 | 泛化检查不要求每次开启昂贵的逐 load 日志 |
| `verify.ps1 -Model` 固定旧模型计数并跑三条完整路径 | 保留为 legacy fixture；新增按能力组织的验收 runner | 不把新模型验证变成全组合长实验 |

这里的“PTX 改写”发生在构建期。运行时触发的是已经注入的地址检查、首次触页与请求协议，不是在遇到新权重时临时改写内核。[R2][R3]

### 1.1 范围检查需要修到真正的发射点

固定 llama.cpp 版本的 callback 约定是：`ask=true` 返回 false 只表示不要求观察该节点；`ask=false` 返回 false 可以取消后续图计算，但此时当前节点已经执行。因此不能靠旧 graph callback 的返回值提供发射前保证。[R11]

固定上游 CUDA 实现中，`ggml_backend_cuda_graph_compute` 调用 `ggml_cuda_graph_evaluate_and_capture` 后返回成功；后者用 `GGML_ASSERT(ok)` 检查 `ggml_cuda_compute_forward`。新增拒绝必须形成可返回的错误链，而非只记录日志或触发断言。[R12]

### 1.2 本轮不改动的基础语义

真实权重数据继续留在原 CUDA 分配中。EventLab 描述介质服务和依赖；它的 token 不替代真实数值字节。已有的只读要求、原 backing 校验、请求收尾与错误传播仍是必要约束。[R4]

现有 publish 路径保留旧接口与已记录的能力。共享头文件变化须通过其编译与适用的短回归；本轮不把 publish 扩展列为新的模型/框架交付项，也不允许它未经适配就接受本轮的所有模式。

## 2. 源码、端点、模型与实验输入锁定

### 2.0 基线、分支、台账与实验生命周期

#### 2.0.1 三类身份与已知谱系

| 身份 | 本轮固定含义 | 可据此得出的结论 |
|---|---|---|
| 管理／谱系基线 | 实验管理器登记的本地 `v1`，核验后记录完整 SHA；用户当前给出 `main@082e41b` | 决定实验从哪里派生、Git 差异和台账归属 |
| 产品源码锚点 | 公开 `dff80177c565776295d861619a51c9fb5e3633c4` | 本文 `src/ptx/*`、`src/common/*` 等现状事实与迁移目标布局 |
| 数值／成本参考 | 当前集成候选、当前端点、匹配 hook／partition／PDL／TF32／tile 组织的 native 构建 | 用于数值对照和冻结计算成本；不得用历史二进制代替 |

用户本轮提供的本地事实是：`dff8017` 在 `origin/main`；本地 V1 `main@082e41b` 与其 merge-base 为 `21568c8`；V2 是 `codex/v2-readonly`；V3 是 `codex/v3-joint@4874114`，实现位于 `joint/source/adapters/llama_cpp/`；公开 `dff8017` 不是这些开发线的祖先。本文接纳这些事实作为执行约束，**没有声称已读取用户完整本地 Git 图、AGENTS 或最新台账**。公开只读 clone 只能核验公开锚点，不能反证本地提交不存在。

`PLAT-P0-BASELINE` 核验准备阶段已生成的证据：实际 AGENTS 的适用范围与 SHA、管理器版本、三个版本线的完整 SHA、merge-base、`merge-base --is-ancestor` 返回值及最新台账条目。V2 的 head 由本地解析，不能填造完整 SHA；其他用户提供的短 SHA 也必须本地解析。事实不符时报告具体差异，修订来源绑定后再实施，不能静默更换基线。

#### 2.0.2 固定分支策略与回流政策

本轮采用 **“合法 V1 实验分支内显式集成公开产品快照”**，而不是把公开快照冒充已登记的开发基线：

1. 读取当前台账条目，使用真实 `experiment.py new` 从已登记 `v1` 创建一个实验。实验 ID 由现有工具和台账分配；分支必须是它返回的 `codex/exp-ID`，不得预造新的 baseline 名称。
2. 在该分支中将固定 `dff8017` 作为第二父做显式集成。集成后的历史同时包含管理基线和产品锚点；集成前不得宣称两者有祖先关系。保存双父 SHA、冲突清单、逐项解决依据和合并结果 tree。
3. 按公开快照组织产品源码，保留本地 AGENTS、实验管理器、历史路线图和台账；`082e41b` 校准功能按下节吸收。禁止空的 `ours` 合并伪装吸收、整树覆盖管理文件、重置本地 main 或改写已有历史。
4. `PLAT-P0..PLAT-P4` 均在这一条集成实验线累进，每阶段有候选 commit、证据和台账里程碑。两端取得同一候选源码；平台阶段不是新的实验 ID，也不强制为每个 case 新建实验分支。
5. **本轮不自动回流 V1 main、V2 readonly、V3 joint。** `src/core/*` 的交付归属是此集成线。后续若要回流，另按目标线的实际目录、接口和依赖建立移植实验；不能将公共文件路径原样复制后声称三线都已完成。

这一选择保留了审阅建议中的“独立集成线、以公开布局为基础”，同时符合用户报告的 v1/v2/v3 派生要求。若真实 AGENTS 或管理器明确禁止实验分支内的此类集成，则 `PLAT-P0-BASELINE` 为 `GOVERNANCE_BASELINE_BLOCKED`；先按实际治理解决，不擅改规则，也不偷偷改成从 dff 直接派生。本文不是新增 baseline 的授权。这是执行前固定门禁，不是让后续阶段临时试选路线。

#### 2.0.3 源码位置与已有校准能力的吸收

建立 `source-map.json`，至少映射权重登记、PTX pass、page service、matrix 时钟、CUPTI collector、框架 admission、实验管理器和治理文件。每行保存公开锚点路径／内容 SHA、本地版本线路径／内容 SHA、集成目标路径和迁移决定。正文建议的 `src/core/*` 等落点仅适用于本集成线，不能直接充当 V3 `joint/source/adapters/llama_cpp/` 的现状描述。

已有 `082e41b`“首次使用进程内 CUPTI 校准”按以下顺序吸收，形成 `calibration-adoption.json`。**PLAT-P0 只识别来源、保留已有功能并冻结迁移映射；PLAT-P2 才完成共享引擎迁移和双入口验收。** 每项记录 `stage、status、source_evidence、candidate_evidence`，未实现不得写 absorbed：

| 已有能力项 | 本轮处理 | 验收证据 |
|---|---|---|
| 首次使用触发、采样引擎、窗口归属 | 读取真实 diff 与调用点，优先迁入共享引擎；自动入口与显式 `calibrate` 调同一实现 | 原函数到新函数映射、内容／补丁 SHA、调用图 |
| 成本表读写与缓存身份 | 复用可用实现，补齐实际模型、设备、边界、native path 与采集身份 | 旧格式兼容矩阵；缺身份旧表明确拒绝正式 target 复用 |
| CUPTI 版本处理 | 复用已有可用解码；增补 Linux 13.2 与 Windows 13.0 的明确 decoder | 第 5.6 节短采集正负例 |
| 新 PTX tile 窗口、true-native 配对 | 属于增量能力，不能假定旧 matrix 自动具备 | 单 tile 活动、配对模块与无插桩证明 |
| 校准与正式时间隔离 | 统一 `NEEDS_CALIBRATION → 原生校准 → READY`；受控运行不现场补行 | profile 来源和计时域边界 |

`engine_origin_commit` 写本地核验的完整 SHA；本轮未读取的提交不能仅凭短 SHA 标为代码已复用。公开 `matrix.cpp` 是已核查的拆分参考，不能据此忽略本地较新的实现再建第二套采样器。

#### 2.0.4 `experiment.py` 与平台 runner 的职责

实际脚本参数尚不可见，本文不编造 `--baseline` 等现成选项。**case 运行前的准备流程**先读取真实 help／源码，生成 `experiment-cli-binding.json`：脚本路径和 SHA、Python 身份、四个动作的实际 argv 参数绑定、输出目录和状态读取字段。该文件解析的是既有命令语法，不新增一套实验管理机制。

准备顺序固定为：只读读取治理／CLI／台账 → 管理器 `new` → 按治理在合法分支显式集成并保留源码／校准映射 → 完成最小 runner → 按真实管理状态机 `start` → 运行 `PLAT-P0-BASELINE` 核验已存在的准备工件。内部 runner 不创建自己的实验、不生成自己运行所需的生命周期授权。各准备工件先保存实际 SHA，BASELINE 的 receipt 再引用核验；不把“已准备”当作该 case 自动通过。

| 既有动作 | 在本计划中的确定位置 | 必须关联的内容 |
|---|---|---|
| `new` | PLAT-P0 开始前，从登记的 v1 派生实验 | 管理基线、工具分配的 ID、`codex/exp-ID`、台账前项 |
| `start` | 在真实状态机允许启动的执行单元前，按源码定义的 experiment／RUN 作用域登记 | 候选 commit、端点、PLAT stage／case 集合、输入和配对 native 身份 |
| `finish` | 收束其真实作用域：若封口 RUN，只封口对应 RUN；若封口整实验，成功前需全部必需项完成 | exit、receipt、实际完成范围、失败／未运行项；不能把 blocked 填 pass |
| `verify` | 按工具允许的状态和作用域核验；是否支持中间检查由真实实现决定 | 命令、源码、产物及台账引用与实际一致；不能替代功能判定 |

`scripts/verify-platform.ps1` 仅在实验内部解析本 catalog、调用用例并生成 receipt；不分配实验 ID、不改 baseline、不替代 start／finish／verify。管理器若只有一个 baseline 字段，保持其原义；三类身份额外写入 `comparison-manifest.json`。两端 receipt 均带 `experiment_id、stage、case_id、candidate_commit、endpoint`，由实验目录统一索引。阶段不是默认的 start／finish 周期；不因 PLAT 编号发明循环，也不禁止工具真实支持的多 RUN。整轮完成判定与单个 RUN 结束分开。实际作用域和状态转移由已记录的源码／argv 绑定精确映射，不擅自更改工具生命周期。

#### 2.0.5 旧路线图的交叉引用

历史 [GPU_RA_Platform_Roadmap_Revised.md](GPU_RA_Platform_Roadmap_Revised.md) 的 P1=结果模式、P2=PTX 核心、P3=记录回放、P4=三法入口，P5–P7 各保留原意；本轮全用 `PLAT-P0..PLAT-P4`。用户报告旧 P1–P7 已交付，实施时从**本地文末最新台账条目**续接，只追加本轮实验链接和里程碑，不重新置为待开发。

本次能取得的是 2026-11-29 历史路线图快照，所含状态早于上述本地进展。随附交叉引用补记明确这一差异；它不能作为覆盖本地最新版的文件。V2 的管理策略仅约束本次明确登记的平台集成实验，不把旧文“普通工程迭代”的说明擅自扩展为豁免当前 AGENTS。

### 2.1 代码与工具链

| 项目 | 锁定值或规则 |
|---|---|
| GPU_RA 产品源码锚点 | `dff80177c565776295d861619a51c9fb5e3633c4`；管理基线与双父集成按第 2.0 节单独记录 |
| llama.cpp 上游 | `b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9` |
| 旧补丁后 llama tree | `9f8c77f2096bc1a6fcddf23fde521faadd6025c9` |
| EventLab | 使用上述 GPU_RA commit 中的 `third_party/hbf-eventlab`；记录该子树的 Git tree ID |
| 新实现身份 | 每阶段提交 SHA、补丁文件 SHA、补丁后 tree、编译选项与实际加载模块 SHA 均入 receipt |
| 新增补丁 | 重新产生并审查期望 tree，更新 prepare 的身份；不能关闭原有 tree 校验 |
| 输出目录 | 每 case 新目录；原生 witness、受控 witness、trace、result 不互相覆盖 |

以下端点配置来自现有发布记录，**不是本次远程探测的结果**。实施 PLAT-P0 时再记录真实环境；有差异时作为新端点身份处理。[R1]

| 端点 | 已发布环境 | 本轮职责 |
|---|---|---|
| `linux-sm89` | Ubuntu 24.04.5；RTX 6000 Ada；driver 595.99.02；CUDA 13.2 / nvcc 13.2.86；GCC 13.3；Python 3.12.3；PowerShell 7.6.10 | 主要开发与新增能力检查，M1 GPU 验收 |
| `windows-sm120a` | Windows x64；RTX 5070；driver 616.56；CUDA 13.0.2 / nvcc 13.0.88；MSVC 19.44.35229；Python 3.12.10；PowerShell 7.6.9 | ABI、Windows 路径/加载、SM120a 构建、协议与代表路径 |

使用本端既有工具链。新 BuildRoot 与旧发布安装并存，避免混入旧产物；每端安装登记继续检查实际加载二进制身份。

**新构建形成新的算术身份。** 整个 ggml-cuda 使用 `GPU_RA_DISABLE_PDL` 后，SM≥90 上使用 `GGML_CUDA_RESTRICT` 的代码可能从空限定符变为 `__restrict__`，进而改变优化、load 形式和路径签名；这不等于每个 kernel 必然改变。Windows 新构建不能沿用 dff 历史二进制的 native profile、site 清单或逐位数值参考。四个改写 TU 及实际加载模块均按新产物重建证据；两端各自与匹配 native 对照。[R22][R24]

TF32 的统一也需登记：公开 PTX `model.cpp` 未主动设置 `NVIDIA_TF32_OVERRIDE`，matrix 的 `Model` 设置了 0；历史外部环境是否已设值不能从源码推断。`PLAT-P0-IDENTITY` 使用独立 `p0_ptx_numeric_reference_v1`，在同一个无媒体 PTX 参考构建上只改变 unset／0，检查两步完整 logits、有限值、argmax 与 KV witness；这是一项精度环境对照，不是重新做全权重介质仿真。

P0 数值参考由旧 PTX 无媒体 reference 的准备期路由执行，必要的小型 driver 在 P0 交付；不依赖 P1 才有的 `native-audit`。此独立 profile 不继承将来 hook、PDL 宏或 target-cost 要求，允许旧改写模块 root=null 仅用于数值对照。两腿使用同一二进制和 `preserve_env` 政策，在首次 CUDA／cuBLAS 初始化前读取并保存实际环境；unset 腿必须确实 absent，不能被 Model 构造或 prepare_environment 强制改写成 0。正式运行 profile 仍固定 TF32=0。这项检查不产生成本表，不证明未来构建的数值或 PDL 身份。

### 2.2 模型固定为 M0 与 M1

| ID | 输入 | 内容身份 | 本轮使用 |
|---|---|---|---|
| M0 | Qwen3-0.6B F16 GGUF；1,509,347,712 bytes | SHA256 `74878aba1d10648eae3d6cfef822f8c59ce3217b3808b35fce2dd02d975952a2` | 两端基线与局部范围 |
| M1 | `ggml-org/Qwen3-1.7B-GGUF/Qwen3-1.7B-f16.gguf` | repo revision `daeb8e2d528a760970442092f6bf1e55c3b659eb`；文件 SHA256 `f116fb8bb3237b7ee6acb2ea5058f4459ec6eb83f9bdbc890035935d45086a72` | 仅 Linux 实测尺寸泛化 |

M1 发布文件约 4.07 GB。上表是发布页与提交页的锁定信息，执行端仍须核对本地实际 SHA；本次没有下载或加载该模型。[R13] 文件大小不等于运行显存需求。

M0/M1 同属 Qwen3；本轮通过后可以声明同家族尺寸泛化，不能声明第二种 dense 模型家族已实测。另一家族无需作为本轮额外硬门槛。

### 2.3 预定义 scope

选择单位均为**完整逻辑 storage**，包含别名闭包。embedding 的完整 scope 指其所有实际消费者受控，不要求一次输入读遍词表。

| Scope ID | 精确名称集合 | 用途 |
|---|---|---|
| `S-G10` | `blk.10.ffn_gate.weight` | Windows 代表路径、两端框架绑定共用来源 |
| `S-D3` | `blk.3.ffn_down.weight` | 验证不再固定layer 10或gate角色；Linux区域目标时钟 |
| `S-E` | `token_embd.weight` | PTX受控tile目标时间：M0两端、M1 Linux；完整storage及全部本次消费者 |
| `S-L` | S-G10、S-D3，加 `blk.3.attn_norm.weight`、`token_embd.weight` | Linux 一次完整前向覆盖 conversion/MMVF/binbcast/getrows 类别 |
| `S-M1` | `blk.3.ffn_down.weight`、`token_embd.weight` | M1 矩阵尺寸与 embedding 行几何变化 |

以上名称不存在或实际分支不满足能力时，该固定 case 必须给出缺口。不能自动选另一层或用缩小字节范围替代原 case。

M0 的 G10/D3 均应由元信息得到 6 MiB；这个数只在 M0 fixture 中作为回归预期，不进入通用 registry。M1 的尺寸、页数和输出大小完全从模型信息与实际输入推导。

### 2.4 工作负载与原生对照

复用仓库 UTF-8 `examples/prompt.txt`，SHA256 为 `ce4fa40becfa4a191064fbda15721985a953ae231557ea6f6f8f7b669e0d1a74`。M0 的历史 token 数为 44；M1 必须用自身 tokenizer 重新获得输入序列。

新验收 workload 规定两次实际模型前向：

1. prompt Prefill，取最后一行完整 logits；
2. 以本端匹配原生参考的下一 token 执行一次 Decode，再取完整 logits。

新增 `two_step_reference_v1` 用于这个固定前向测试。候选在进入第二步前必须通过第一步 logits/argmax 比较；decode 输入及其 SHA 进入 workload 身份。即使第一步是 EOG，测试配置仍显式执行已规定的一次 decode，标注为固定长度验证，不伪装成自然停止的在线服务结果。旧 CLI 的普通生成行为保持原样。

每case原生对照必须使用同端、同精度、同分块/融合/图设置及可核验的构建配对。PTX live沿用既有原生参考合同；PTX target必须使用相同tile分割和数值模板、但加载PTX pass之前的真正原生模块，不能只设root=null。matrix和PyTorch分别与自己的原生路径比较；不跨实现比较逐位logits。

预先固定的数值规则：

- 保留当前同端完整 logits byte equality，检查有限值、argmax 和实际两阶段；
- PTX同端原生/受控比较序列KV witness或其完整SHA，输出大小由实际模型提供；target使用相同tile切分的真正未插桩native参照，另用短getrows fixture检查切分前后输出一致；
- PyTorch 同端原生/受控使用相同 F.linear 路径，要求输出逐位相同；
- 若原生自身在该固定配置下不能稳定满足这项规则，标记 `NATIVE_BASELINE_UNSTABLE`，先定位原生计算配置；不能在看到候选差异后临时放宽容差。

这些比较验证数值行为保持，不用于证明 EventLab 参数与真实 HBF 硬件已校准。

### 2.5 执行 profile 的固定内容

`llama_single_cuda0_v1` 明确固定 CUDA device 0、全部实际权重驻留该设备（沿用并通用化 embedding buffer override）、split_mode=NONE、n_gpu_layers=999、n_ctx=512、n_batch=n_ubatch=256、n_seq_max=1、n_threads=n_threads_batch=8、F16 KV、flash attention 关闭。输入必须满足一批 Prefill 的既有长度条件，超出即配置拒绝，不静默切分。受控 target 的执行身份还固定并核验 `CUDA_LAUNCH_BLOCKING=0`；不能让环境暗中将 launch 改成同步 API。

本轮开启 token-input-only，关闭 fusion、CUDA Graph、graph reuse；MUL_MAT 精度强制 F32，cuBLAS compute type=f32，TF32 override=0。callback 保持已核验的逐节点边界。实际出现未声明并发、另一个 device/backend、或不能证明的 stream 关系，不能获得该 profile 的支持状态。

PTX 的原生/受控两条路径均保持既有 projection tiling（当前字节预算512 KiB，行数由实际 stride 推导），以 `llama_ptx_partition_v1` 标识。region 的 native backend 以 `llama_region_native_v1` 标识；两种 arithmetic identity 不混用数值或成本表。工作负载、phase和scope选择不允许通过启用不同算法来伪造仅改变媒体服务的对照。

新增`llama_f16_ptx_serial_embedding_v1`用于PTX目标时间：继承上述llama配置和既有projection partition，仅对S-E的F16 embedding GET_ROWS启用第5.9节的实际单warp切片；固定单stream、无CUDA Graph/PDL、逐tile同步。它与`llama_ptx_partition_v1`属于不同的launch/成本身份，不能互借计算表。native和controlled均使用同一tile计划，native加载PTX pass之前的原生产物；将插桩root设为null不等价于未插桩native。

PyTorch 使用独立 `torch_eager_linear_f16_v1`：CUDA0、batch/shape固定、bias=None、F16、无梯度、关闭TF32与未声明自动精度转换，保留实际精度/确定性选项于环境锁。除后文的受控同步/guard外，不改原生矩阵运算实现。

## 3. 存储、选择、别名与生命周期的规范

本节及以后规范中的“必须”是实现验收条件。

### 3.1 三种身份

| 身份 | 含义 | 是否跨进程稳定 |
|---|---|---|
| `tensor_id` | 框架中的命名张量/视图 | 在相同 adapter metadata 下稳定 |
| `storage_id` | 一份规范 learned-weight 字节存储 | 稳定，不含设备指针 |
| `binding_id + generation` | 本次 CUDA 分配中的地址、extent 与生命周期 | 仅本次运行有效 |

**不能把一个 cudaMalloc 或 ggml backend buffer 当成一个逻辑权重 storage。** 多个不相交权重可能共用大分配。只有已知逻辑根、已知 byte extents 或精确同区间别名才合并。

`storage_id` 由以下规范字段的 SHA256 生成：原始模型内容身份、规范权重键、源字节区间、规范字节布局版本。框架显示名称、张量维度表示顺序、物理指针、文件路径不进入这个身份。真实转换后的字节序列若不同，使用 derived binding，不伪装成相同字节 alias。

alias root 的 canonical origin 由源清单确定；缺少预先指定 origin 时，取同字节区间来源键的 UTF-8 字节序最小值，不能依赖框架枚举顺序。PyTorch 试点须导入完整源 logical inventory/layout，仅新增本框架映射；不得把导出的 G10 单独重新从零布局。源区间与导出字节 SHA 必须核对，实际 transpose/repack 须另记转换。

有两个清单 hash：

- `logical_inventory_hash`：原始逻辑 storage、canonical origin、valid bytes 与 layout；可跨框架复用。
- `adapter_inventory_hash`：加入本框架 tensor views、别名和映射说明；不要求 llama 与 PyTorch 相同。

每个新进程或模型重新加载都重新建立实际binding并验证设备属性。native-audit、plan、profile、trace里的旧物理地址只作为来源记录，不能被下一次run原样注册；按storage_id重新绑定后再检查generation与元信息。

### 3.2 Inventory 最低字段

| 对象 | 必填字段与约束 |
|---|---|
| Header | `schema=gpu_ra.inventory.v1`、model content SHA、framework revision、adapter ABI、logical/adapter inventory hash |
| Storage | `storage_id`、`canonical_key`、`origin`、`valid_bytes>0`、`readonly=true`、`logical_base`、`reservation_bytes` |
| View | `tensor_id`、name、storage_id、offset、extent、dtype、shape、strides_bytes、contiguous、source slot/role 可选 |
| Binding | storage_id、binding_id、generation、device/context、device_base、valid extent、binding provenance |
| Origin | 模型文件 SHA、原 tensor 键、原 layout/shape、导出转换说明和字节 SHA（若有导出） |

所有 byte/time/address/count 的 64 位字段在 JSON 中用十进制字符串。内部用 checked uint64；shape/stride 的乘加、alignment、地址端点均检查溢出。字段超过 UINT64_MAX、负值、重复键、非规范数字串均拒绝。

首版允许清单描述 F16/F32 权重；具体路径是否支持由能力目录决定。选中 storage 若有未知可写别名、无法解释的部分重叠、未知重排或没有已声明能力的非连续视图，则拒绝该 scope。F1 明确允许的纯metadata transpose仍是同一storage的view，保留真实offset/extent/strides，由整storage READY覆盖，不记为数据转换副本。范围外存在其他 dtype 不应使整个模型的 inventory 构造失败。

### 3.3 别名与选择算法

依次执行：

1. 框架模型层枚举实际权重对象，读取 GGUF 作为来源核对；不能仅扫文件名代替运行时清单。
2. 精确同地址、同有效长度、相同不可变内容的别名合并。已知共同 logical root 的合法 view 映射到根；歧义部分重叠返回 `UNKNOWN_ALIAS_OVERLAP`。
3. selector 在 tensor 名称或稳定 storage ID 上匹配。本轮支持精确匹配与明确的 glob：`*` 为任意长度字符，`?` 为单字符，不提供正则表达式隐式解释。
4. 取完整 storage 闭包。选一个 view 就控制它所属 storage，并在 plan 列出 requested/effective scope 及 `ALIAS_STORAGE_CLOSURE`。
5. 若显式排除项与同一 storage 的别名闭包冲突，返回 `ALIAS_SELECTION_CONFLICT`。
6. include 没匹配到对象返回 `SCOPE_EMPTY_MATCH`。显式 native reference 是独立模式，不用空 selector 表示。
7. selected storage 的实际 binding 必须存在、只读、在 CUDA0，且在有效 generation 内。

同一大分配中两个互不相交的权重不得被选择闭包合并。两个张量即使名称不同、占用同一字节区间，也不得重复服务或重复计入受控字节。

### 3.4 逻辑地址规则

`logical_layout=stable_weight_storage_32k_v1`：

- 按完整 logical inventory 的 canonical_key UTF-8 字节序排序；禁止按设备地址、文化区域排序或选择结果排序。
- 从 global base 0 开始，逐 storage 分配 `align_up(valid_bytes, 32768)` 的 reservation。
- **先分配完整 inventory，再应用 scope。** 未选中的 storage 保留地址位置，避免切换范围同时改变已有权重的 HBF 地址。
- 页号是 `floor(storage_relative_offset / 4096)`，不是 GPU 虚拟地址的绝对页号。
- 逻辑预留不要求向 GPU 分配 padding，不要求为范围外权重初始化媒体数据。

必须校验本 adapter 的 EventLab block-group 对齐要求能被 layout 满足。本轮固定验收配置使用 32 KiB block group，见第 8 节。未来其他几何若要求不同对齐，返回 `LAYOUT_BACKEND_ALIGNMENT` 或显式使用新 layout 版本；不能静默重排地址。

末尾页区分：

- `valid_bytes`：属于该权重的实际数据；
- `media_service_bytes`：按后端粒度服务的字节；
- `reservation_bytes`：逻辑地址预留。

例如 1024 B 权重的一次 PTX 页请求可以服务 4096 B 模拟介质；原始 GPU load 仍必须在 1024 B 的有效区间内。padding 不是 GPU 越界读取许可。

旧 PTX/matrix layout 与 trace 保留 legacy reader。新布局不能拿旧最终媒体 tick 作逐值回归。

### 3.5 读集合与覆盖预期

每个 capability 提供 `read_footprint`，定义该实际消费者应读取的存储区间或可计算页集合：

- 连续 dense conversion / dense MMVF：对声明的原始输入 extent 计算覆盖；
- norm/broadcast：按实际权重 view、stride 与 kernel 约束计算；
- getrows：对本 epoch 实际索引逐行计算 `[view_offset + row*row_stride, ... + row_valid_bytes)`，取与这些区间相交的 storage-relative 页并集；重复索引去重；
- 未能给出合法 footprint 或边界证明的 selected 路径返回缺口。

`read_footprint` 与 `expected_service_footprint` 必须分开。PTX 的预期服务是本 epoch 实际消费者读页并集；region-ready 的预期服务是每个实际消费过的 selected storage 的完整范围。同一 partial view 虽提升为 storage 选择，PTX 仍只要求其实际读到的页受控，不能要求读遍未消费的根字节。

预期服务集合由框架输入、布局和 access_semantics 独立推导；实际服务集合来自 Host 请求。不能用实际服务计数反过来定义“应该服务多少页”。

result 允许只保存集合计数与按排序页号计算的集合 hash；Host 可以利用已有页队列/owners 构造摘要，不要求 GPU 每次 load 写详细日志。record 按需要保存页集合明细。

### 3.6 转换副本

DerivedBinding 必须记录：

`derived_binding_id, generation, source_storage_id, source_generation, source_offset, source_extent, transform_id, producer_consumer_id, epoch_id, readiness_dependency, device/stream_relation`。

本轮支持已核验的连续 F16→F32 转换：

1. producer 发射前登记 pending lineage。
2. PTX 原权重读取执行媒体服务；同 epoch 的后续页复用沿用原协议。
3. 后继 cuBLAS 只允许读取有合法 lineage 的 F32 buffer。
4. 同 stream 的先后关系或明确 CUDA event 可以保证 producer-before-consumer；后继可提前排队，但 GPU 实际消费必须在依赖之后。
5. 该副本消费不再次计作原始 HBF 读取。
6. 指针重用、释放、源版本变化、重新转换都使旧 generation 失效。
7. 本轮跨 epoch 清除派生就绪资格。若框架持久复用副本却没有建立新 epoch 的 source readiness，拒绝该路径；不能因为关闭 graph reuse 就假定转换一定重做。

DerivedBinding 只追踪权重复制、dtype/layout 转换等仍作为权重来源的数据；普通矩阵乘输出是激活，不沿数值依赖递归扩展成受控权重。

未知 transform、不可解释的部分生产、缺失 producer 和未知 stream 关系均不得授予 selected 消费资格。

## 4. 消费者准入、检查范围与错误传播

### 4.1 检查边界

检查窗口从 epoch 开始到该 epoch 最后一个 GPU consumer 同步完成。模型加载、文件读取、初始权重上传、验证 witness 的事后读回单独记录，不算推理媒体请求。

范围内检查以下路径：

- 直接读取 selected 原始 storage 的 graph node 与实际 kernel；
- selected 的 alias/view；
- 产生或消费 selected 派生副本的 conversion、copy 与原生库调用；
- selected 权重的 backend 转移、可写访问、generation 变化；
- scope 所声明的 prefill/decode 阶段。

只读 selected 原始存储的未知 memcpy/原生库路径也属于缺口。不能因为没有经过四个已改写 TU 就把它算作正常范围外访问。

范围外权重、KV、激活可以原生执行。其存在不降低 selected scope 的完整性；如果它们的路径影响 selected 的生命周期或依赖，则该连接点仍在检查范围内。

### 4.2 ConsumerOccurrence 与真实 dispatch

`consumer_id` 使用 `epoch/node_ordinal/occurrence`；实际子发射增加 `subdispatch_ordinal`。输入槽与 storage 关系作为数组字段保存。同一 storage 多次出现合法，不再要求“一块权重只出现一次”。

ConsumerDesc 至少包含：

- op、epoch/phase、输入 binding/generation/view/slot、输出或派生 binding；
- shape、stride、dtype、执行精度、device/stream 关系；
- dispatch path、capability_id、实际模块/构建 manifest 身份；
- footprint、依赖 receipt 与同步策略。

`MUL_MAT` 本身不能作为 capability。相同 op 的 F16 conversion、MMVF、原生 F32 cuBLAS 等分支需要不同准入依据。

### 4.3 接入能力目录

| Capability family | 准入条件 | 服务/后继关系 |
|---|---|---|
| `llama.convert_f16_f32.v1` | 已改写 conversion 产物；连续 F16；支持的标量/向量访存；尺寸与尾部满足规则 | 原权重读受控；登记 F32 派生副本 |
| `llama.mmvf_f16.v1` | 实际选中已改写 MMVF 实例；匹配 shape/stride/precision/launch partition | 原权重页门控 |
| `llama.binbcast_weight.v1` | 已核验的权重输入槽、dtype、布局与编译实例 | 原权重页门控 |
| `llama.getrows_weight.v1` | 已改写getrows实例；合法索引与可计算行footprint | live实际触及页门控，不自动授予target能力 |
| `llama.getrows_f16_serial_tile.v1` | 第5.9节全部前提；单warp单页tile；真正native/timed模块配对、完整tile计划与成本表 | PTX load触发按需页服务，闭环推进tile目标时间 |
| `derived_ready.v1` | source lineage、generation、epoch、producer 与 stream/event 依赖均有效 | 原生消费派生数据，不重复服务 source |
| `region_before_consumer.v1` | 已知输入绑定；所有选中 storage 的 READY receipt；串行同步边界 | 整区域先就绪，后调用原生 consumer |

每个capability另声明允许的`clock_modes`与launch约束；access能力和clock能力分别检查。每个 capability 还必须声明构建目标、PTX pass 版本、源/产物 hash、支持指令形式、读宽度/对齐、只读条件和证据引用。四个 TU 内已有规则不等于它们所有实例在所有布局下都获得许可。

既有 PTX guard 的不支持访问仍按协议失败处理，包括写/原子、未支持异步访存和跨页 load；不能将运行中出现的错误重新解释为原生 fallback。[R3]

### 4.4 三层检查与实际源码落点

**加载/计划层。** 在 llama 模型层扩展只读枚举接口，建立 Inventory/alias/selector/layout。框架 scheduler 或图提交入口检查 selected 数据是否被转交给未覆盖 backend/copy 路径。任何 selected 的 CPU/offload/未知路由必须在相应提交前被拒绝。

**实际发射层。** 在固定 `ggml-cuda.cu` 的 MUL_MAT 分支选定之后、真正 conversion/MMVF/cuBLAS/copy 发射之前调用 admission。GET_ROWS、MUL/binbcast 对应 dispatch 同样接入。每个成功 admission 生成不可跨 epoch/generation 复用的 token。

必须修改错误链：

`实际 dispatch/helper → ggml_cuda_compute_forward → ggml_cuda_graph_evaluate_and_capture → ggml_backend_cuda_graph_compute → scheduler/llama → GPU_RA entry`。

具体要求：

- 将必要的 void helper 改为可传播结果，或使用显式 context error + 立即逐层返回的等价实现；
- admission 拒绝时不发出被拒绝的那个 subdispatch；可预先描述的复合路径尽量在首个发射前整体检查；
- backend 返回适当的失败状态，并保存详细的 GPU_RA gap/error 结构；
- 不跨 C callback 抛未处理的 C++ 异常，不将 scope 拒绝塞进 `GGML_ASSERT`；
- 本轮禁用 CUDA Graph 与未声明并发；不把捕获分支的成功路径误用于拒绝清理；
- 拒绝后停止后续提交，按已有协议收尾先前已提交工作；GPU trap 后不复用同一脏 context。

拒绝保证精确到当前 subdispatch。若某个复合节点先前已执行合法 conversion，随后才发现未知路径，先前合法工作不会回滚，整次 case 仍不通过；报告列明拒绝位置和已完成前缀，不能声称整个节点从未执行。

**运行/收尾层。** PTX guard、页状态、EventLab 完成、actual launch/consumer completion、generation 和完整性 ledger 闭合。admission token 只能证明允许使用该路径，不能单独证明 kernel 已完成。

#### 4.4.1 Hook 清单与前后代码独立审查

公开 `patches/llama-cuda.patch` 只有 127 行，涉及 `llama-model.cpp`、`llama-graph.cpp`、`convert.cu`、`mmvf.cu` 四个文件；没有 `ggml-cuda.cu`／`getrows.cu` 的实际 admission 和错误返回链。本轮是新增核心补丁，不能按“复用已有 hook”估算或验收。[R23]

`PLAT-P1-HOOK-REVIEW` 是 `PLAT-P1-ADMISSION` 和模型受控运行之前的独立静态门禁。提交 `hook-manifest.json` 与 `hook-review.md`；每个 hook 都包含固定上游 SHA／文件／函数、真实原代码片段、真实修改后片段、diff hash、调用者、错误返回去向、受影响 dispatch、native passthrough 行为和定向用例 ID。只给函数名称、伪代码或“计划改这里”不算审查通过。

| Hook 范围 | 必须审查的实际位置 | 不变量 |
|---|---|---|
| 模型枚举与 scheduler/backend 路由 | 权重最终分配、view／alias 建立；后端 copy/offload 提交前 | 清单对应真实 binding；selected 未知路由在提交前拒绝 |
| MUL_MAT 实际分支 | 选定 conversion、MMVF 或 cuBLAS 后、各真实发射前 | op 名称不能代替具体 capability；合法前缀单独记录 |
| GET_ROWS | wrapper／dispatch 及 PLAT-P2 新增 tile launch | source／index／destination 明确；准入失败无违规 launch |
| MUL/binbcast、copy/derived | 实际读 selected 或其副本的消费位置 | generation、producer 与 stream 依赖可追溯 |
| 错误返回链 | helper → compute_forward → graph evaluate → backend → scheduler/llama → entry | 不吞错、不再提交、不以断言冒充结构化拒绝；清理先前工作 |

**native-audit、calibrate 与 controlled 共用同一份 dispatch/hook 源码。** native 上 hook 使用明确的 `passthrough` 上下文，保留枚举、路径签名和发射记录，不提交媒体服务，不把 native ticket 用于 controlled Session。受控上下文执行同一入口的能力与依赖检查。build manifest 核对 hook source hash 和允许的配置差异；不得维护绕过 hook 的另一份 native dispatch。

公开 CMake 的 `GPU_RA_VARIANT=native` 目前只包含 matrix/publish，不等于 PTX 的匹配 native；原 PTX partition 又依赖 `GPU_RA_PTX_BUILD`。**PLAT-P1 必须完成**公共 partition／hook 配置与“是否运行 PTX pass”的解耦、全 ggml-cuda 的 PDL 政策和真正未改写的 PTX 参考构建，保持同一 partition、精度和 PDL 政策。不能通过去掉 PTX 宏同时丢掉切分，再把这种不同算法当成本来源。[R24]

本门禁是补丁代码审查，短 GPU marker 的“未发射”证明仍由 `PLAT-P1-ADMISSION` 完成，二者不能互相替代。PLAT-P2 增加 tile hook 后必须增量更新同一清单并复核受影响项，无需重审无关文件。

### 4.5 何时允许原生执行

正式受控运行只有以下合法原生情况：

1. 不直接读取 selected 原始存储或未就绪权重副本的范围外路径；普通激活的数值依赖不扩大权重 scope；
2. 已证明 producer-before-consumer 的 derived-ready 消费；
3. region-ready 语义下已取得全部必要 READY receipt 的原生消费。

selected 范围内未知路径返回 gap/拒绝。可另行提供探索模式统计未知路径，但其结果不得获得本文正式 case 的 scope/time 有效状态；本轮验收不需要实现该探索模式。

### 4.6 反证检查

范围保证不能只靠“PTX 统计没有错误”。固定负例至少包括：

- 将一个 selected dispatch 的 capability 替换成 unknown，检查该 kernel launch 标记没有发生；
- 将同样 unknown 路径放在已知范围外，确认不错误扩大 scope；
- alias 选择冲突、未知部分重叠、过期 generation；
- 直接读取原始 selected F32 的不透明路径，不能借 F16 conversion 能力放行；
- 丢失 conversion producer / 错 epoch / 错 stream 关系；
- dense footprint 应有服务却故意移除登记，收尾必须 `MISSING_SERVICE_EVIDENCE`。

发射前拒绝探针使用独立最小 GPU fixture：测试 kernel 若被发射就写一个 marker；负例结束 marker 必须未改变，并检查 wrapper 的发射计数。不能以应用最终返回非零代替“未发射”的证据。

## 5. 时钟、原生成本与目标执行语义

### 5.1 五个时间域

| 时间域 | 来源 | 可以怎样使用 |
|---|---|---|
| `target_ps` | 公共串行协调器 | 仅由冻结 native compute 和 EventLab 完成依赖推进 |
| `media_ps` | EventLab绝对tick | region serialized与PTX serial tile同target绝对轴；仅live_ptx_wall使用独立介质轴 |
| `host_steady_ns` | 进程单调墙钟 | 实验耗时、初始化、后端计算、协议与诊断 hold |
| `gpu_timer_ns` | 当前 PTX 设备计时器 | 本设备本次运行的请求/放行观测，不直接与 Host 绝对时间相减 |
| `native_activity_ps` | 匹配原生运行的 CUPTI 活动区间并集 | 目标成本输入；不是本次受控 kernel 的含等待墙钟 |

目标域整数单位固定为 ps。ns→ps 用 checked multiplication；持续时间累积不经过 double。用于显示的 ms 可以派生，但验证、hash 与 replay 使用原始整数。UINT64_MAX 在现有后端有 sentinel 含义，实际 tick 必须小于该值。

不得实现`target = wall - measured_host_overhead`。现有PTX live实际放行需要Host ready和设备deadline同时满足，其影响不是可普遍相减的常数。[R4] 新PTX target模式只在真实依赖成功后发布READY，不再把模拟时长换算成设备墙钟deadline；仍保留协议失败与墙钟watchdog。实际phase wall在两种模式都正常测量。

### 5.2 目标指标的正式名称与边界

公共指标为**`target_gpu_media_time_ps`**。它覆盖从规定forward逻辑起点到最后一个计算窗口完成的区间，来源是匹配执行组织的真正原生GPU成本与EventLab完成依赖。每份结果必须同时声明：

| clock_mode | `target.metric` | `target.execution_model` |
|---|---|---|
| `ptx_serial_tile_target_v1` | `gpu_activity_plus_ptx_page_service` | `serial_getrows_tile_prefix_folded_v1` |
| `serialized_target_v1` | `gpu_activity_plus_region_service` | `serialized_region_ready_v1` |
| `live_ptx_wall` | 不产生目标预测值 | `live_diagnostic` |

该指标排除tokenizer、Python/框架CPU调度、CPU sampling、未建模提交空隙、进程启动与服务队列。完整模型的scope外GPU活动也必须计入；局部框架fixture只覆盖其声明的窗口。token边界可分段统计，不能自动命名为在线服务TTFT/TPOT。

原生成本已包含原生近端显存访问。两条target路径均描述介质就绪依赖加原生GPU计算，但就绪粒度和触发点不同：PTX是实际load触发的页首次服务，region是consumer之前的完整区域服务。结果不能被解释为逐条HBM load被HBF替换后的周期精确时间。

报告还必须保留实际`model_phase_wall_ns`、`experiment_wall_ns`、EventLab逻辑ticks与来源；不得因有target而停止测量真实推理耗时。正式PTX target正例要求`valid=true`、总时间为正的十进制整数；null只允许失败/拒绝或显式live诊断，不能满足本轮核心交付。

为量化本平台归因，同时输出`target_native_reference_ps=sum(frozen native costs)`与`target_media_effect_ps=target_gpu_media_time_ps-target_native_reference_ps`。在本版两种串行模型中，后者必须等于`exposed_media_wait_ps`。这只是**相同受控执行组织**下的介质依赖影响，不能拿原生未切片高并发墙钟作分母宣称HBF减速比例。

### 5.3 初始化、epoch 与终止

Session初始化selected媒体区域并核对初始化成功。region/live沿用其既有排空规则；PTX target按第5.9节停在最后必要初始化WRITE完成的可继续注入边界，冻结`origin_media_ps`与后台状态摘要，不用全局drain越过它。初始化program/write与Host时间独立报告，不计入目标推理时间；不将后端内部tick倒退到零。两种后端的origin策略不同，必须写入trace，不能互借初始化证据。

本轮 two-step 模型 case 包含固定的两个 epoch；公共 Session 和其他 fixture 的 epoch 数由各自 plan 明确。每个 epoch 开始前：

- 前一 epoch 的 GPU 消费完成，必要请求与回执已收尾；
- 清空页/region ready 与派生就绪资格；
- EventLab 媒体状态、cache 和绝对时钟继续保留；
- phase 不在 scope 内时显式禁用该 epoch 的门控，记录 `NOT_ACTIVE_THIS_EPOCH`；不能留下旧范围表仍然服务；
- 正式下一 epoch 开始时再启用相应 range，并以新 epoch/generation 授权。

最后一个计算段完成时记录`target_end_ps`。target_end/end_epoch要求本次前台parent、GPU consumer与必要依赖全部闭合；允许已记录的后台事件保留到下一目标区间。之后finish的Host清理、审计与后台drain独立计时，不加入target；finish完成才要求最终收尾和全部终态。若还有consumer必需依赖未完成，整次运行无有效target。后端terminal tick单独保留，不能为满足“排空”而在epoch边界提前drain。

### 5.4 区域路径的串行递推规则

本节定义region模式；PTX目标模式另见第5.9节。两者均限制单设备、受控调用线程和互斥成本窗口。完整llama前向沿用matrix的gap/node/tail思想；PTX目标再把selected GET_ROWS窗口细分为互斥tile，不能重复记父窗口成本。[R5]

令目标绝对游标为 \(T\)，初始化后 \(T=origin\)。

**计算段 i：**

1. 实际执行该段原生 CUDA 计算并完成适配器同步。
2. 校验 boundary signature、执行路径身份、活动存在性与成本表对应。
3. 从冻结计算表读取 \(C_i\)，调用 `advance_compute(C_i)`。
4. 令 \(T \leftarrow T + C_i\)，要求后端到达同一 tick。

本次受控实际活动时间可以观测，但不能写回或替换冻结的 \(C_i\)。

**消费者需要的 selected 区域：**

首个消费者之前也必须先关闭并消费其 prefix gap，即使该 gap 的成本为 0。`before_consumer` 校验 profile cursor 已位于该边界，再准备区域；不能将首段计算遗漏或把后面的成本提前重复消费。

按输入槽号，再按 storage_id 的固定次序准备；同一 storage 去重。本轮顺序准备多个区域，不假装它们并发到达。

```text
if ready[(epoch, storage, generation)] exists:
    attach existing completion receipt to this consumer
else:
    offered_ps = target_cursor_ps
    submit complete selected storage, with declared service padding
    wait for EventLab completion                      # Host 成本不推进 target
    require success and completed_ps >= offered_ps
    target_cursor_ps = completed_ps
    exposed_media_wait_ps += completed_ps - offered_ps
    optionally hold on Host after completion          # 仍不推进 target
    mark region READY and attach receipt
dispatch original consumer after all required receipts are READY
```

区域状态为 `COLD → PENDING → READY`；失败为 `FAILED`。同 epoch 重复消费复用 READY；下个 epoch 按规定重新服务。多个 storage 的准备顺序、initialization 顺序、backend 初始状态都是计划的一部分。

目标守恒式：

\[
T_{\mathrm{target}} = T_{\mathrm{end}}-T_{\mathrm{origin}}
= \sum_i C_i + \sum_j (R_j-A_j)
\]

其中 \(A_j\) 是新区域服务的 offered tick，\(R_j\) 为其完成 tick；READY 复用不重复加等待。这是 serialized_target_v1 串行语义的等式，不是原生并发执行的通用等式。

禁止把 scope 外 GPU 计算漏掉。完整前向取互斥 gap/node/tail 的全部成本；局部 PyTorch Linear fixture 只取它自身的窗口。不能先取完整 forward 的 union，又加一次选定层的 union。

### 5.5 原生计算表如何生成和复用

固定采样政策：

- 完成模型/输入/库初始化；
- 1 次匹配工作负载的原生预热：collector 禁用，执行相同 tile／同步边界；预热结束同步并清理，随后才开始正式活动采集；
- 3 次原生采集，使用同一冻结 token schedule、相同初始 KV/reset 过程和相同边界；
- 每个边界取三次整数 duration 的中位数作为本轮冻结成本；
- 保存三份原始样本、活动数量、路径签名和离散度，不因为离散度较大自动多跑完整受控仿真。

每个 sample 的边界序列、各 row 的 native path signature 与活动存在性必须相同，才能对该 row 的成本取中位数；不能混合不同算法的样本。缺失记录、错误 interval、外来 device/context 活动、窗口重叠、非有限结果均不能生成有效 profile。

Profile 最低身份：

| 类别 | 必填身份 |
|---|---|
| 数据 | 模型 SHA、实际 token schedule/input hash、shape/stride/dtype、执行长度 |
| 计算 | framework/adapter/native CUDA 构建身份、原生库身份、precision、fusion/graph/tiling 设置 |
| 设备 | GPU UUID/型号/SM、driver/runtime、可影响路径的设备配置 |
| 测量 | `cupti_activity_union_v1`、collector build、CUPTI API/library/decoder 身份、采样政策 |
| 分段 | segmentation policy、规范 boundary 序列、每段活动存在性与 native path signature |
| 内容 | 原始 samples hash、冻结 rows hash、计算表 schema |

媒体配置、Host hold、result/record 方式不改变原生 GPU 计算，不应单独使表失效。scope 变化仅在不改变原生图、分段和 dispatch 时复用；否则需要新表。模型、shape、相关构建或 GPU 变化需要适用的新表。

缺行、重排行、内容 hash 不匹配、错误模型/device/boundary/input 必须拒绝。不得以最近一次在线测量补缺行，也不得拿 Linux 表作为 Windows 真实成本。

冻结成本是这个目标模型的明确输入。Host扰动可能改变真实GPU的频率、缓存或实际kernel时长，这些观测可以保留，但不能在hold case中临时改表。该验收证明时间架构隔离，原生成本是否足够准确仍由profile来源、测量分散程度和声明的执行条件界定。

### 5.6 CUPTI 采集器的具体拆分与双端版本

按第 2.0.3 节优先吸收本地 `082e41b` 已有的首次使用进程内 CUPTI 校准；将其可复用采样引擎、窗口与表读写迁入公共层，再补本轮缺口。公开 `src/matrix/matrix.cpp` 的 `ActivityCollector` 与区间并集 reducer 是已核查参考；计时仍为 kernel/memcpy/memset 活动区间的并集。[R5] 新 `calibrate` 是共享引擎的显式入口，不另建一套独立采样器。

当前代码固定使用 `CUpti_ActivityKernel10`。官方 13.0 API 的 kernel record 为 Kernel10，13.2 为 Kernel11；memcpy/memset 对应 6/4。因此新采集器需要显式版本 decoder。这个变化本身不证明历史数值已错，但不能将结构体前缀可能兼容作为平台合同。[R15][R15a]

| 端点 | 头与运行库 | 明确 decoder |
|---|---|---|
| Windows | 本机 CUDA 13.0.2 的 CUPTI 头与明确指定 DLL | Kernel10 / Memcpy6 / Memset4 |
| Linux | 本机 CUDA 13.2 的 CUPTI 头与明确指定 .so | Kernel11 / Memcpy6 / Memset4 |

实现要求：

- 编译时检测已声明结构体，保存 `CUPTI_API_VERSION`。
- 运行时按绝对路径加载指定库，核对路径、SHA 与 `cuptiGetVersion()`；本轮要求头/库 API 匹配。
- 不用 Toolkit patch 或 `torch.version.cuda` 代替 CUPTI API 版本；两者不是同一版本轴。[R16]
- collector 为纯 C++ 动态库，不链接 libtorch、llama 或 cudart，不编译 .cu。
- 将 collector 中的 `cudaDeviceSynchronize` 移到框架适配器：llama 使用它自己的同步，PyTorch 使用 `torch.cuda.synchronize`。
- collector 负责 flush、记录解码、排序/union；CUPTI flush 不代替设备同步。
- calibration 进程禁止同时启用其他 CUPTI profiler；加载或订阅冲突标记环境受阻，不产生成本表。
- 通过实际 DLL/so 依赖检查证明 Host bridge/collector 没有引入第二套 CUDA Runtime。
- 原生窗口结束前同步；flush 后才关闭窗口。预热与上一个窗口的延迟回调不得污染下一个窗口。

固定 CPU reducer fixture 为 ns 区间 `[0,10), [5,15), [20,30)`，期望并集 **25000 ps**。小GPU fixture采集一次预热后的短CUDA conversion，再立即采集空窗口；后者必须零活动。它不依赖PLAT-P4才引入的PyTorch。

### 5.7 PTX live 的时间语义

继续保留 `cohort_fifo_v1`：

- 设备页请求以现有 FIFO 发布顺序进入 Host；
- 每个 cohort 最多 16 个；
- 当前批 modeled arrival 是 `backend.now_ps()+1`；
- 批内顺序和实际完成次序进入 trace；
- GPU request timestamp 不映射成目标推理 arrival。

该诊断模式必须报告以下空值；这是对`live_ptx_wall`的限定，不再是所有PTX路径的结论：

```json
{
  "access_semantics": "page_first_touch_per_epoch_v1",
  "clock_mode": "live_ptx_wall",
  "admission_policy": "cohort_fifo_v1",
  "target": {
    "valid": false,
    "reason": "LIVE_DIAGNOSTIC_MODE",
    "target_gpu_media_time_ps": null
  }
}
```

同时保留 actual model/GPU wall、EventLab media ticks、服务计数、可用的 request/release 观测。若没有收集某个设备时间字段，返回 null 和来源说明，不能把 Host publish 时刻填成 GPU 首次读取时刻。

两次独立 live 运行可能有不同 cohort 和顺序。result/record、Windows/Linux 不要求 live trace hash 或最终 media tick 相同。每份 record 对它自己的 replay 要求精确一致；同一份 trace 输入另一端做后端回放时，再检查后端可移植性。

### 5.8 固定 Host 开销隔离实验

在region目标模式与PTX目标模式分别使用同一plan、同一冻结profile、同一input、同一EventLab effective config；不得跨两种模式混比：

- base：诊断 hold 为 0；
- hold：每个成功parent READ完成后，region在consumer放行前、PTX在向GPU发布该页READY前，Host等待**20,000,000 ns**；
- 同一个 epoch READY 复用不增加 hold；初始化 WRITE 不增加 hold。

要求 offered/completed/target 整数、request/completion hash、目标分段、数值输出完全相等。hold 的实际单调墙钟和调用次数必须记录；wall 差不要求精确等于 hold 总和，不能把 OS 调度噪声误判为目标时钟错误。

另将完成fixture故意改变**1000 ps（1 ns）**，validator必须识别差异。这是整数校验器的负例，不要求OS精确sleep 1 ns。PTX另检查：hold期间已有真实GPU请求但尚未发布READY；发布后tile完成；只比较target/hash不检查真实阻塞证据，不能通过。

PTX 阻塞短探针在 kernel 之后同 stream 记录完成 event；Host 在 event 入队后发布标记，再等待 GPU。service 只在固定 20ms hold 内**非阻塞**观察该标记；若标记已到，查询 event 必须为 NotReady。到期后只要已有合法 backend completion 就按协议发布 READY，不能为等待标记延长 hold。发布后同步并核验 event 最终完成。

若固定观察窗口内未取得 READY 前的 NotReady 证据，先正常放行／收尾，再将该短探针判为 `PTX_DEPENDENCY_PROBE_INCOMPLETE`（`EVIDENCE_INCOMPLETE`，exit 9）；不得补造观察、无限等 Host ack 或把探针判成功。这是拟实现的精确错误码。event 与标记只提供实际依赖证据，不进入目标时钟；不跨 Host/GPU 时钟相减。正式模型保留真实请求、hold、发布和 tile 完成证据，不要求为每个 tile 增加此 event。

### 5.9 PTX正式目标模式：单warp getrows tile

本节沿用上一版修订 2 已建立的核心合同，并吸收本轮构建、事件和预算修订。它通过**真实执行组织的约束**建立可验证的PTX时间模型，不从任意并发kernel的墙钟反推出虚拟时间。GPU实际运行完整模型；只有选定embedding GET_ROWS的launch按本节切片，其余模型计算按匹配的原生配置继续。

#### 5.9.1 支持条件与选择范围

正式能力为`llama.getrows_f16_serial_tile.v1`，执行profile为`llama_f16_ptx_serial_embedding_v1`，clock为`ptx_serial_tile_target_v1`。所有条件同时成立：

| 对象 | 第一版固定前提 |
|---|---|
| source | CUDA0、连续只读F16二维权重；GGML ne0=D、ne1=V、ne2=ne3=1；nb0=2、nb1=2D；binding指向storage起点、view_offset=0 |
| tokens | 连续I32 `[N,1,1,1]`、nb0=4；冻结实际token序列、上传generation和GPU字节核验；每个q满足0≤q<V |
| destination | 连续F32 `[D,N,1,1]`、nb0=4、nb1=4D；与source/tokens不重叠，不是selected权重 |
| alias/consumer | 完整selected storage的别名闭包及全部实际读取都符合本能力；若同一storage还用于输出矩阵乘、未知copy等，拒绝target支持 |
| launch | 单CUDA stream；每次grid=(1,1,1)、block=(32,1,1)、shared=0；有效lane数1–32；每个有效lane恰好一次2B受管load，lane≥n不得执行该source load |
| 调度 | 一次只有一个tile在途；该tile完成并提交成本后才能发射下一tile；无CUDA Graph、融合、PDL；受控context内无未声明计算流或其他已知并发工作负载 |
| 原生参照 | 同源码、数值模板、tile计划与同步边界的真正未插桩模块；不存在把原并行GET_ROWS成本均分的替代 |

这里的scope仍是**完整`token_embd.weight`逻辑存储**，不是只登记当前输入的几行。第一版不支持的view、输出dtype或消费者必须返回具体gap，不临时转换输入、删去别名或缩小范围。

固定getrows实现为逐元素gather/cast/store，不含跨lane归约；可用原`k_get_rows_float<half,float>`实例按参数划分实际输出。[R19] 单stream并不能保证多block的执行先后，不能通过等待尚未调度的其他block构造全局停顿。[R20] 本方案直接限制真实launch，不引入这个死锁前提。其他context/系统显示造成的不可控干扰记录于环境、实际耗时和profile离散度；不要求Windows显示GPU证明全系统绝对空闲，也不因这种干扰临时修改冻结成本。

#### 5.9.2 tile计划与原kernel参数映射

按token **occurrence** t升序，再按该行列c升序生成tile；重复token不删除tile，只在同epoch复用页就绪状态。使用checked整数计算：

```text
offset = q[t] * row_stride_bytes + 2*c
n = min(32, D-c, (4096-(offset % 4096))/2)
page = offset/4096
require 1 <= n <= 32
require offset+2*n <= storage.valid_bytes
emit(epoch, consumer, t, c, n, page, offset)
c += n
```

页按storage内部偏移计算，与实际CUDA分配是否4KiB对齐无关。D和row stride来自模型，不使用旧`token_id/2`假设。未被实际读取的词表页保持受保护，但不产生推理READ。

每个tile(t,c,n)使用以下参数调用同一scalar模板：

| 参数 | tile值 |
|---|---|
| src0 half指针 | 原src0+c，**不提前加q[t]行偏移**；原kernel仍从实际GPU token取得行号 |
| src1 int32指针 | 原src1+t |
| dst float指针 | 原dst+t*D+c |
| ne00 / ne11 / ne12_fdv | n / 1 / init_fastdiv_values(1) |
| nb01/nb02/nb03 | 原source字节stride；尤其nb01仍为2D，不能改成2n |
| s1/s2/s3 | 原destination字节stride除以4 |
| s10/s11/s12 | 原tokens字节stride除以4；s10=1 |
| grid/block/stream | (1,1,1)/(32,1,1)/父consumer的受控stream |

此时原kernel的i10、i11、i12均为0，有效lane只执行一次列循环，写回原输出坐标(t,c+lane)。直接调用scalar实例，不进入原wrapper的向量化分支。输出仍被后续真实模型消费；禁止用独立合成结果替换embedding输出。

plan从native audit的父GET_ROWS参数按上述规则确定性展开tile；calibrate再核验真实native_tiled的实际launch与输出，不能要求未切分audit的launch序列与切分序列字面相等。tile-plan至少保存schema、scope与输入hash、维度/stride、父consumer、tile ordinal、t/c/n/offset/page、launch签名、native compute row ID及canonical hash。物理地址在每次新运行重新绑定，不能放进跨运行语义hash。

#### 5.9.3 设备侧验证与native/timed模块

固定构建产生一对产物：`native_tiled`是PTX pass之前的真正原生模块；`ptx_tiled`在同源PTX上增加门控和tile验证。配对记录原PTX SHA、两模块SHA、编译选项、entry、load-site map与pass版本。把插桩root设为null仍可能执行fastpath检查，不能作为本合同的原生成本来源。完整模型的成本采集也使用匹配未插桩模块，不能把scope外的插桩检查混进成本。

固定 `common.cuh` 的 PDL 编译条件与 Host 开关不是同一层：设备 `ggml_cuda_pdl_sync/lc` 受 `__CUDA_ARCH__ >= 900` 保护，Host `ggml_cuda_kernel_can_use_pdl` 还检查实际函数 `ptxVersion >= 90`；环境 `GGML_CUDA_PDL=0` 只关闭 Host 扩展 launch 属性。[R22]

新增 `GPU_RA_DISABLE_PDL` 构建宏并修改 PDL 自动定义条件，宏必须通过 target compile definitions 作用于**整个 ggml-cuda**，包括 native 与 controlled、四个改写 TU 及其他 CUDA TU，不得只传给 tile 模块。保留展开后完整编译命令、预处理输入／输出 SHA、实际加载产物清单。`GGML_CUDA_RESTRICT` 的变化可能改变实际 load 形式，必须重新生成 site/gate map、native path signature 和匹配 profile；不能盲用历史站点数。[R22][R24]

| 端点 | 正例必须提交的 PDL 证据 | `pdl_env_only` 负例的精确含义 |
|---|---|---|
| Linux SM89 | 全部相关 TU 的 compile definitions／实际编译命令，以及该架构预处理源码：设备 PDL 分支不成立；Host launch 属性记录符合普通 launch | 此端 `GPU_RA_DISABLE_PDL` 与 `GGML_CUDA_PDL=0` 对这条路径均不产生 PDL 行为变化。负例由构建清单缺少必须的编译定义判拒绝，不能声称观察到设备 PDL 指令消失或性能变化 |
| Windows SM120a | 同样的全构建编译定义，加实际加载的 ggml-cuda 设备产物完整非空提取；PTX 中无 `griddepcontrol`，最终设备代码的反汇编核对对应指令／launch 政策 | 仅环境变量不满足设备侧禁用合同；即使某个 tile 恰好没有指令，也不能补足全构建定义与全部相关加载产物的证据 |

无匹配文件、空提取、只检查一个未加载 `.ptx` 或把 SASS 当 PTX 字符串搜索都不算“无 PDL”证明。manifest 列出每个加载模块、架构、代码对象、提取工具与核验结果；对 SASS 使用其实际指令表示核对。SM89 不要求用不可能出现的 SM≥90 指令作运行负例。

配对 native/timed 使用相同普通 launch 参数、hook 源码、partition、PDL 和精度。公开 `native` 变体不能直接满足本要求；构建解耦按第 4.4.1 节实施。以上均为待实现的补丁，不是仓库已经提供的 CMake 选项。

**在确定为source权重读取的PTX load site上，必须先验证tile，再做旧range lookup。** 条件为：有效lane<n、load width=2、模块/entry/site匹配、epoch/generation正确，且

```text
actual_address == binding_base + planned_offset + 2*lane
actual_page == planned_page
```

这样，GPU token意外变化使地址落到整个登记范围外时，也会故障，不能由旧range-miss逻辑原生放行。gate-map必须证明该site来自src0 half读取；若编译后site或宽度不明确则发射前拒绝。tokens读取和输出写入按参数不相交证明为S外，不给它们错误套用权重地址公式。

已READY的页也必须先验证当前tile，不能让快速路径跳过检查。每个有效lane完成自己的门控后执行原load；不依赖warp内隐式同步。一个lane成为页owner并提交一个parent，其余lane共享完成；物理owner lane不进入目标语义hash。

#### 5.9.4 时间递推与prefix折叠

`compute_placement_policy=prefix_folded_to_tile_entry_v1`，`target.execution_model=serial_getrows_tile_prefix_folded_v1`。令当前目标绝对游标为T，匹配tile的冻结原生成本为C_i：

1. 关闭并消费该tile前的互斥GPU窗口；`before_tile`在GPU发射前冻结A_i=T，建立active ticket，**不提交媒体请求**。
2. 发射真实改写kernel；到达source load后，cold页由设备发布请求。Host收到并校验真实请求，才以A_i提交该页到EventLab。
3. EventLab完成R_i后检查成功且R_i≥A_i；cold页令T=R_i并累计W_i=R_i−A_i。同epoch已READY页没有新请求，T不变，引用原parent完成。
4. Host按协议发布READY，GPU实际读取并完成tile。框架同步成功、服务/reuse闭合后，`after_tile`消费C_i一次，令T=T+C_i。
5. 将后端安全边界推进到T，再允许下个tile；实际Host迟到、轮询、记录、20ms诊断hold和服务计算不推进T。

后一个请求的arrival依赖前一个EventLab完成与计算成本，因此保持逻辑闭环；它不是先收集一份无关trace再离线相加。

本版把tile实际首次权重读取之前的地址计算、token读取等成本折叠进完整C_i，统一计在页依赖之后。**A_i是定义的tile入口时刻，不是假装测到了原生load精确issue时刻。** C_i包含真实显存访问、cast/store与地址计算；不等于纯ALU时间。此近似、实际分块与缓存/占用变化均限制预测含义，不能由此宣称普通高并发getrows/MMVF的硬件精确时间，也不保证上下界。

所有scope外GPU窗口及selected tile成本恰好计一次：父GET_ROWS窗口只关闭生命周期，不重复加入整个node成本。总等式：

\[
T_{\rm target}=T_{\rm end}-T_{\rm origin}
=\sum C_{\rm other\ windows}+\sum C_{\rm tile}+\sum_{\rm cold\ page}(R_i-A_i).
\]

`target_native_reference_ps`是前两项之和，`target_media_effect_ps`等于第三项。两者都基于相同受控组织；不能从实际受控墙钟扣除Host计时来代替。

#### 5.9.5 EventLab的精确注入与完成边界

新target模式不得直接使用旧stream的`arrival=now+1`；其`submit_read`只接收严格未来arrival。也不能直接使用旧同步`read_batch`：它经`wait()`继续处理父请求完成之后的事件，不能保证后端停在该parent的完成点。[R7]

新增`single_target_parent_v1` facade，复用原后端的布局、请求拆分、pump、完成聚合和EventLab介质模型；不修改介质时延参数来迎合目标时钟：

| 新内部接口 | 固定职责 |
|---|---|
| `prepare_target_origin` | 初始化全部selected存储；最后必要WRITE完成时保存因果yield、origin及后台状态摘要 |
| `submit_target_read(parent,A,span)` | 只接收真实PTX触发；一次至多一个parent，A等于当前目标frontier，不额外+1 |
| `run_until_parent_complete(parent)` | 处理该parent必要事件，在其最终Global完成的yield立即返回 |
| `advance_target_compute_to(T)` | 处理已知且时间小于T的后台事件，并把空闲轴推进到T；不得越过T |
| `finish_target` | target_end先冻结，再做终止与后台收尾；另报terminal，不覆盖目标结果 |

EventLab提供开放floor与因果feedback机制：[R21]

- `accepts_at_floor()`成立时在开放输入边界提交。
- 已进入同tick但保留合法completion continuation时，用`resume_feedback`与`try_submit_feedback`提交同tick因果后继。
- 均不成立则`TARGET_ADMISSION_FLOOR_CLOSED`，不能悄悄+1、倒退或改用墙钟。
- 最后必要Global完成回调`request_yield()`；检查指定parent终结后立即返回，不调用全局drain。
- compute推进调用`advance_before(T)`并处理途中yield；无事件也要推进空闲轴到T。T等于现有完成tick时保留合法continuation，不能关闭后又重新打开旧tick。

初始化仍覆盖整个selected storage并单独预算；不因只读少量token页而暗中稀疏初始化。target初始化后的后台事件留在同一介质状态中，随已知frontier推进；它与旧全排空初态不同，必须显式记录，不能借用旧origin或声称两者目标ticks应相等。收尾的后台drain不计入已冻结的目标推理结束点。

#### 5.9.6 READY-only协议、线程所有权与失败

live继续使用原来的Host-ready加设备墙钟deadline。target采用显式版本化模式：只等匹配票据的READY/FAILED，不执行`%globaltimer`模拟延迟deadline，也不再sleep同一份媒体时长；兼容字段delay_ns固定0。墙钟watchdog仍保护卡死，但其失败不变成成功的目标延迟。[R3][R4]

新增版本化timing-control sidecar、active tile与target请求payload；Root/Page/queue的布局常数不得静默改变。native/timed构建、设备模块、Host runtime共同核对版本与offset；两端短协议必须覆盖live兼容和target新分支。

active ticket绑定ticket_id、launch_seq、epoch、父consumer/tile、storage/generation、精确offset/n/page、load-site/launch签名、offered_ps及compute_row。请求携带ticket/epoch/generation/page/site；Host核对唯一在途tile及最多一个pending parent。请求payload先写全再release队列，Host acquire后读；完成receipt/backing/generation先写全再release READY，GPU acquire后读取。READY复用使用当前tile许可并引用先前parent，不要求原parent属于当前tile。

单 service owner 线程独占 EventLab 与目标游标；框架通过 typed 邮箱提交 begin_epoch／before_tile／launch evidence／tile_done／compute／finish／abort。框架等待 GPU 或邮箱时不得持有 service 所需锁。before_tile 回执成功才发射；tile_done 仅在实际 GPU 完成后发送，依赖和成本闭合后才撤销票据。

GPU 可能在 Host launch API 返回前触发请求。`TILE_LAUNCHED` 的合法证明有两种：Host 成功提交记录，或与 active ticket／module／site／epoch／地址校验全部匹配的真实 GPU trigger。后者本身已经证明该 kernel 被发射，service owner 可立即处理请求，不等待 Host 返回；它按因果顺序先规范化一次 `TILE_LAUNCHED`，再记 `PTX_PAGE_TRIGGERED`。迟到的 Host 成功记录只补 provenance，不重复事件；迟到的 API 失败锁存整次运行失败。READY 复用无冷页 trigger 时，使用 Host 成功提交证据。禁止为凑日志顺序阻塞媒体服务而造成 launch—GPU wait—Host return 的环形等待。

失败必须锁存session状态、停止新发射并向pending页发布FAILED；GPU仍可能轮询时不得释放mapped缓冲。等待可靠停机、处理已有请求后才销毁；GPU trap后不得复用脏context。拒绝/失败结果target为空且case失败，不能留下部分游标冒充完整目标时间。

#### 5.9.7 原生成本、实际耗时与最小GPU探针

固定为 1 次 **collector-off** 预热与 3 次正式采样。预热执行同样的 tile 计划和同步，不建立逐 tile CUPTI 窗口、不逐 tile flush；结束时同步并清理延迟回调。正式每 tile 在 `native_tiled` 执行，窗口为 launch→framework stream sync→collector flush→close，要求恰好一个预期 kernel 活动、无外来 copy/memset、duration>0；取同 occurrence 三次整数 duration 中位数。非 tile 窗口同样匹配。不得从整个 GET_ROWS 时长均分，也不得用 timed 当前耗时补行。

M0 的 1440 tiles／次对应 5760 次 tile 执行、4320 个正式 CUPTI 窗口；M1 若 tokenizer 得到 44-token Prefill、D=2048，则对应 2880／11520／8640。详细推导、端点墙钟预估和初始化事件预算固定在第 8.4 节；这些预算不是目标成本。

profile包含tile-plan hash、输入/模型/布局、真正native/timed配对身份、PDL设置、同步与窗口策略、原始样本、CUPTI及GPU身份。它可在相同条件下供base/hold/result/record复用；改变模型、切分、设备或kernel身份需要匹配的新表。Host变化导致真实GPU频率、缓存或耗时变化可记录，但不能在hold时改表。

固定`PTX_TILE_PROFILE_V1`为两行、每行2048个F16元素，源共8192 B；索引序列[0,0,1]、F32输出。按公式得到192个tile、同epoch2个冷页parent，复用tile不再READ。比较普通getrows、同tile native和受控输出逐位一致；采集/协议的CPU与GPU证据分别标识。尾tile/跨页截断另用短形状负例与计划fixture检查，不扩大完整模型矩阵。

真实模型必须同时保存实际`model_phase_wall_ns`及`experiment_wall_ns`。它们包括平台实际运行影响，不能被目标值覆盖。默认result只保存tile计数、闭合检查与流式hash；record保存逐tile目标事件，可回放。GPU逐lane日志不是每次正式运行的必要条件，但active ticket/实际地址验证不可省略。

#### 5.9.8 固定时钟用例与结果字段

`PTC01`是纯CPU递推fixture，prefix/tail均为显式0：

| 动作 | offered/完成或成本（ps） | 动作后T（ps） |
|---|---|---:|
| origin | 100000 | 100000 |
| tile A0，cold A | offered=100000，R=140000；C=20000 | 160000 |
| tile A1，reuse A | 无新请求；C=10000 | 170000 |
| tile B0，cold B | offered=170000，R=200000；C=5000 | 205000 |

固定预期：target=105000，native=35000，exposed wait=70000，成功parent=2，reuse=1，pending=0。零延迟mock取R=A，target必须回到35000；这不是给真实EventLab伪造零时延。下一epoch再访问A必须重新服务，但不重置介质时间/状态。

`PTC02`用同一确定输入接真实EventLab、核对精确frontier与父完成边界；`PTC03`是20ms hold不变性；`PTC04`包含错误clock/scope、错误ticket、READY快路绕过、第二页、缺/重复请求、Host预发、成本缺失/重复、原生模块插桩、same-tick+1、超前后台drain、1ns完成篡改等负例。具体枚举、expected错误码以配套catalog固定项为准，不以任意非零退出算通过。arrival偷加1对应`TARGET_ARRIVAL_MISMATCH`，后台超前对应`TARGET_FRONTIER_OVERRUN`，target误用wall deadline对应`TARGET_WALL_CLOCK_DEPENDENCY`，通用成本API绕过tile完成对应`TILE_LIFECYCLE_MISMATCH`。

新增GPU反证包含token变动到错误行/范围外，source-load-site必须在实际读取前阻止；无法安全构造的坏地址使用受控有效fixture allocation及marker，不能靠未定义行为或GPU碰巧fault证明准入。

PTX target结果至少新增以下字段（这是上述CPU fixture示例，**不是GPU实测**）：

```json
{
  "clock_mode": "ptx_serial_tile_target_v1",
  "access_semantics": "page_first_touch_per_epoch_v1",
  "compute_placement_policy": "prefix_folded_to_tile_entry_v1",
  "target": {
    "valid": true,
    "metric": "gpu_activity_plus_ptx_page_service",
    "execution_model": "serial_getrows_tile_prefix_folded_v1",
    "prediction_scope": "synthetic_contract_fixture",
    "origin_media_ps": "100000",
    "target_end_ps": "205000",
    "target_gpu_media_time_ps": "105000",
    "compute_activity_ps": "35000",
    "target_native_reference_ps": "35000",
    "target_media_effect_ps": "70000",
    "exposed_media_wait_ps": "70000"
  },
  "tiles": {
    "planned": "3",
    "completed": "3",
    "cold_page_triggers": "2",
    "ready_reuses": "1"
  },
  "observed": {
    "model_phase_wall_ns": null,
    "source": "cpu_fixture_no_real_model_execution"
  }
}
```

真实模型正例的prediction_scope为`controlled_partition_only`，wall字段实测非空；另附tile-plan/gate-map/profile/hash、请求与依赖、数值witness。不能只把target.valid置true而省略这些支持证据。

正式完成门槛：PLAT-P2两端M0、PLAT-P3两端target record/replay、PLAT-P4 Linux M1必须得到本模式有效目标时间。旧live目标空值、CPU fixture通过或region成功均不能替代这些正例。


## 6. 公共接口语义与实现边界

### 6.1 组件分工

```mermaid
flowchart TD
    A["框架适配器：权重与真实 dispatch"] --> B["公共 inventory、scope、admission"]
    B --> P["PTX 页门控"]
    B --> R["区域就绪门控"]
    R --> T["目标协调器：region / PTX tile"]
    P --> T
    P --> M["EventLab 后端适配器"]
    T --> M
    P --> E["统一证据 reducer"]
    T --> E
    M --> E
```

公共核心不得 include ggml/llama/torch 头文件。框架层负责真实存储与消费者事实；PTX 层保留设备 protocol；EventLab adapters 保留目前 streaming 与 TensorAccessBridge 的差异；协调器只处理已声明的目标语义。

统一的是对象含义和校验，不要求把 PTX 的 GPU ring queue 直接改成 JSON 或把两个后端调用过程改成同一大循环。

### 6.2 中立请求、完成与依赖

下列字段为规范字段；具体 C++ 实现可以是定宽 struct，JSON 用于持久化。额外字段只能进入显式 `extensions`，不能改变已有字段含义。

**ReadRequest：**

| 字段 | 约束 |
|---|---|
| schema | `gpu_ra.read_request.v1` |
| request_id / request_ordinal | 单 run 唯一；ordinal 单调；底层 cohort 复用的局部 ID 必须映射成全 run ID |
| epoch_id / storage_id / binding_generation | 指向有效 epoch 与 binding |
| trigger_consumer_id | region与PTX target必填；PTX live可null |
| producer_attribution | `consumer_boundary`、`active_tile_ticket`或`epoch_page_owner` |
| offset_bytes / valid_bytes | 属于规范 storage 的有效区间 |
| logical_address | `storage.logical_base + offset_bytes` |
| media_service_bytes | 对齐后实际服务规模；padding 不穿越 reservation |
| clock_domain | `target_media_ps` 或 `media_only_ps` |
| offered_model_ps | 本 parent 被提出的绝对 modeled tick |
| access_semantics | 必须匹配 Session |
| cohort_id / cohort_slot | 仅PTX live有；PTX target与region为null |
| tile_id / tile_ticket / launch_ordinal | PTX target必填；绑定唯一active tile，其余模式null |
| gpu_request_ns | 可选的本设备独立时间域观测 |

当前live PTX queue只带page index，不能猜consumer。新target模式必须增加版本化active tile与带ticket的请求描述；在唯一在途tile、epoch/generation与实际页验证全部成立时，`active_tile_ticket`才提供精确归因。新旧设备ABI显式区分并做两端短回归；不能只把Host最近看见的node填进字段。

**ReadCompletion：**

| 字段 | 约束 |
|---|---|
| request_id | 必须匹配一个尚未完成的请求 |
| status | `OK / BACKEND_ERROR / CANCELLED`，只有 OK 可以产生 READY |
| offered_model_ps / completed_model_ps | 与 parent 对应；完成不得早于 offered |
| serviced_bytes | 实际成功服务的字节，含声明的服务 padding |
| completion_rank | 本 run 内完成观测的序号；用于精确 replay |
| backend_globals / backend_fragments | 子请求计数；不与 parent 个数混用 |
| original_backing | 可选运行期绑定；不进入跨端语义 hash |
| error | 非 OK 时保存结构化原因 |

现有 `ReadResult.begin_ps` 来源是 arrival，应映射为 offered，不得命名“介质开始执行时间”。若后端没有单独提供 NAND service-start，该字段必须留空。[R7]

**ReadyDependency：**

`epoch_id, consumer_id, storage_id, binding_generation, readiness_kind, source_request_id/producer_id, source_epoch, stream_relation`。

region READY 引用完成 receipt；derived READY 引用合法 producer 和 source readiness；PTX 原始读取的依赖由设备页 gate 保证，不能把 launch admission 误报为整个区域已经 READY。

### 6.3 粒度与计数

parent 粒度属于接入语义：

- PTX：一个首次触及的 4 KiB storage-relative 页；
- region：一个 selected storage 的完整准备请求；
- EventLab Global、64 B fragment、重试 attempt 单独计数。

现有 matrix 每 4 KiB 拆一个 Global，因此旧“4608 reads”不是三块矩阵的三个 parent。新报告必须明示单位。[R8]

初始化 WRITE 独立计数，不能混入推理 READ。失败尝试与成功 parent 分开；真实有效字节、媒体服务字节与逻辑预留字节分开。

### 6.4 C ABI 与内部接口

内部可先使用 C++ typed API。PLAT-P3 对外新增 `include/gpu_ra/platform_c.h`，用于 PyTorch 受控路径和两端加载验收。

ABI 基础规则：

- exported functions 为 `extern "C"`；固定 ABI version、`struct_size`、uint32/uint64；64 位平台；
- 不传 STL、C++ exception、原生 bool、ggml/torch 类型；
- metadata UTF-8 JSON 均带显式长度，禁止 NUL 截断；Windows 在库内转换路径；
- 调用方拥有输入 buffer；库若保留内容必须复制；不跨 CRT 释放对方分配；
- result 使用 caller-allocated buffer，先查询 required_bytes 再读取；
- 内部异常转为统一返回码，详细错误存 Session；
- 同 Session 只有一个 service owner 线程；CUPTI callback 仅写自身采集队列，不能重入 EventLab；
- GPU queue ABI 不因新增 Host C ABI 而无理由改版。

最低函数集及职责：

| API（新增） | 输入/输出 | 语义 |
|---|---|---|
| `gpu_ra_open_v1` | SessionConfig JSON、out handle | 检查 access/clock/backend 组合，创建未启动 Session |
| `gpu_ra_load_plan_v1` | Inventory + ScopePlan + 可选 profile 引用 | 验证 schema/hash/能力前提并冻结计划 |
| `gpu_ra_bind_storage_v1` | 定宽 BindingDesc | 建立本进程 binding/generation；框架验证设备地址属性 |
| `gpu_ra_initialize_v1` | handle、out origin_media_ps | 按所选clock的initialization policy初始化selected区域并固定origin；PTX target保留完成continuation与后台状态，进入INITIALIZED |
| `gpu_ra_begin_epoch_v1` | EpochDesc | 检查上一阶段收尾、激活 phase、清 readiness |
| `gpu_ra_before_consumer_v1` | ConsumerDesc JSON、out ticket | 检查准入；region 模式同步准备区域；PTX 模式只授权页门控路径 |
| `gpu_ra_before_tile_v1` | parent consumer ticket、TileDesc JSON、out tile ticket | 只准入并ARM页门控；固定offered目标游标；不得预提交媒体请求 |
| `gpu_ra_after_tile_v1` | tile ticket、实际GPU完成/错误证据 | 关闭tile，核对服务或合法reuse，恰好消费该tile冻结成本一次 |
| `gpu_ra_register_derived_v1` | DerivedBindingDesc | 登记 producer/lineage/generation 与有类型依赖 |
| `gpu_ra_consume_compute_v1` | 非tile segment ID、实际boundary/path签名、活动存在性 | 只消费非tile冻结成本；active tile存在时禁止；不接受任意在线wall duration |
| `gpu_ra_after_consumer_v1` | ticket、实际完成/错误 | 框架已同步或已建立声明的完成证据；关闭 occurrence |
| `gpu_ra_end_epoch_v1` | epoch ID、out summary | 检查 scope、协议、计算表消费和 pending |
| `gpu_ra_finish_v1` | handle | 冻结结果与 terminal 状态，不加入 Host 清理时间 |
| `gpu_ra_read_result_v1` | caller buffer、capacity、required_bytes | 无副作用地读取同一结果/错误 JSON |
| `gpu_ra_abort_v1 / close_v1` | handle | 停止新请求、显式结束/释放；不可重复产生成功回执 |

`before_consumer` 的 ticket 必须携带 `readiness_kind`：`REGION_READY` 表示区域已准备；`PAGE_GATE_ARMED` 表示已接入PTX页访问门控；`DERIVED_ORDERED` 表示已挂接可证明的producer-before-consumer顺序，不能把Host已排队等同字节已完成。三者不能混用。每个ticket只能关联同epoch、同occurrence与generation。

PTX live保留service_cohort快路径；PTX target使用版本化tile请求与单在途target backend facade，细节见第5.9节。两者把事实标准化给同一ledger/reducer，默认result不逐请求构建/输出JSON。tile使用typed内部接口，C ABI的JSON形式仅供框架绑定与测试，不要求逐lane经JSON调用。

Profile loader 与 activity collector 是公共独立组件；C ABI 可以另导出 activity open/flush/begin/end/close，结果仅含定宽活动计数、union_duration_ps、drop/error 与 path digest。

**`inventory` 是框架 adapter 的独立命令，不经过 `gpu_ra_open_v1` 来加载模型。** 它负责调用 llama／PyTorch 自身的模型和元信息接口，生成第 3 节清单及本进程绑定说明，不初始化 EventLab、不开始媒体 Session。公共 C ABI 不依赖框架头或加载库：由调用方先取得 inventory，再 open／load_plan／重新绑定／initialize。`gpu_ra_open_v1` 只解析 SessionConfig 并建空会话，不能暗中枚举模型。独立 inventory 进程退出后其物理地址失效，正式运行必须重新获得 binding。

### 6.5 状态机与不变量

Session：

`CREATED → INVENTORIED → PLAN_ACCEPTED → INITIALIZED → EPOCH_OPEN → DRAINING → EPOCH_CLOSED → … → FINISHED`。

任何协议/状态错误转入 FAILED，拒绝后续新工作。finish 之后 result 可重复读取，不能再次 submit。close 不能隐式将失败改成成功。

Consumer的公共生命周期：

`DISCOVERED → VALIDATED → DISPATCHED → COMPLETED`。

region可以在VALIDATED与DISPATCHED之间进入`WAITING_FOR_DEPENDENCIES`；PTX consumer先发射，执行到访存处再等待相应页。页/region的COLD/PENDING/READY状态独立于consumer生命周期，不能给PTX套用“所有依赖ready后才发射整个kernel”的顺序。任何scope gap必须记录到对应stage/subdispatch，不能只给无上下文的“run failed”。

通用 epoch 不变量：

- 每个 accepted parent 恰好一个终态；
- 不重复完成、不消费失败完成、不复用旧 generation receipt；
- pending 请求与必要依赖为零；
- actual consumer 的闭合计数与 scope ledger 一致；
- 两种target模式已消费准确的profile prefix，epoch边界与计划一致；PTX每个tile仅记一次成本，父GET_ROWS窗口不再重复记成本；
- 所有 required footprint 服务检查通过。

零请求不能全局当错误。现有 `consumed > 0` 移至明确要求非空的 protocol fixture；通用运行按下一节区分。

PTX tile 的状态值使用 `PLANNED / ARMED / LAUNCHED / DEMAND_RECEIVED / MEDIA_PENDING / MEDIA_COMPLETED / READY_VISIBLE / DEPENDENCY_BOUND / GPU_COMPLETED / COST_ACCOUNTED / COMPLETE`，失败统一为 `FAILED`。状态值不是 trace 事件名；唯一映射见第 7.8.1 节，catalog `clock_contracts` 必须引用同一张 transition 表，不再维护另一组近义事件。

## 7. 结果、记录、范围状态与证据语义

### 7.1 五个独立状态轴

| 状态轴 | 值与含义 |
|---|---|
| `run_status` | `COMPLETED / REJECTED / FAILED`：实际执行结果 |
| `plan_status` | `READY / NEEDS_CALIBRATION / CAPABILITY_GAP / INVALID_CONFIGURATION`：NEEDS_CALIBRATION仅允许native/calibrate，不能受控执行 |
| `scope_status` | `COMPLETE_FOR_EXECUTED_SCOPE / UNEXERCISED / NOT_ACTIVE_THIS_EPOCH / REJECTED_BEFORE_LAUNCH / VIOLATED` |
| `target.valid` | true 或 false；false 时目标总时间为 null，并有 reason |
| `evidence_status` | `COMPLETE / SUMMARY_ONLY / INCOMPLETE`；与数值和 scope 状态分开 |

`COMPLETE_FOR_EXECUTED_SCOPE` 的必要条件：

1. 本次 Inventory、selector、alias closure 与 frozen plan 匹配；
2. 选定范围内所有实际消费路径通过真实 dispatch 准入；
3. 对应模块/转换/region gate 真正执行，依赖和 generation 有效；
4. footprint、收尾、只读、协议检查通过；
5. 没有范围内未知路径或 native bypass。

该声明只适用于本次 workload、固定构建与配置。它不是所有可能 shape/输入/框架模式的普遍证明，也不表示所有 selected 字节都在本次输入中被访问。

另报告 `exercise_status=ALL_REQUIRED / PARTIAL / NONE`、实际 exercised 和 unexercised storage IDs。一次运行有部分选中权重未消费时，可以对实际路径作 completeness 声明，但必须明确未练到的部分。正式 case 的 `required_exercised` 集合必须全部满足，不能以 vacuous complete 通过验收。

### 7.2 零请求的判定

| 情况 | 状态/处理 |
|---|---|
| include 没匹配到 storage | 配置错误 `SCOPE_EMPTY_MATCH` |
| 本 epoch 不在 selected phase | `NOT_ACTIVE_THIS_EPOCH`；正常原生，不宣称该阶段受控 |
| 范围存在，但实际路径没消费它 | `UNEXERCISED`；不算协议错误，也不算该对象的动态覆盖证据 |
| 同 epoch 已 READY，另一个 consumer 复用 | 合法 reuse，引用先前 receipt |
| 已准入的非空 dense 读取却无服务、无合法 reuse | `MISSING_SERVICE_EVIDENCE`，失败 |

如果整个 run 未练到 selected 范围，不给 scope complete 的成功结论。后端/clock 可单独通过其 fixture，但模型 case 不通过。

### 7.3 result 的轻量证据

必需摘要：

- 所有 identity、plan、capability/build/profile/backend hash；
- requested/effective scope、alias closure、逻辑地址；
- per-storage 已登记/已准入/已消费/已服务状态；
- accepted/rejected dispatch 与 completed consumer 数；
- parent submitted/completed/failed、pending；
- 每 epoch 独立页服务集合及其摘要、跨 epoch 并集另计；
- served_valid_byte_union（服务区间与 storage 有效范围的交集）、总 service bytes、backend Global/fragment/attempt 各自单位；
- 违例数、第一条完整诊断、目标合法性与各时间域；
- 数值 witness 的路径、内容 hash 与比较结论；
- `record.enabled/complete/replayable`。

没有服务记录不等于“观测到原生读取”。未知路径也不能从“所有已改写 load 都正常”推断不存在。scope 依据是框架/dispatch 检查与协议证据共同闭合。

Host publish 仅证明服务已返回。实际消费完成由框架的 consumer completion/epoch GPU sync 与已绑定 PTX 机制共同证明；逐 load 的 earliest-read 时间仅在 detail 证据存在时声明。

`served_valid_byte_union` 不等于逐 load 的 `actual_gpu_read_byte_union`。后者默认 null；仅有 page owner/首次触页队列时，不能把页内未被读取的有效字节也当成实际 GPU 读取字节。

### 7.4 result、record 与 replay

result 和 record 共用状态机、EventLab 调度规则和 reducer：

- result 保存汇总、固定大小诊断和流式 hash，默认不开逐 load/site 观测；
- record 在同一规范事件流追加请求、完成、计算段、consumer admission/依赖及完整 footer；
- footer 保存 count/hash/terminal，与 chunks 相互核对；
- record 写入错误或预算截断为 `INCOMPLETE`，不能宣称 replayable；
- 若独立运行检查本来完整，单纯可选 trace 写失败不反向证明 scope 被绕过；但要求完整 replay 的 case 必须失败；
- replay 验证模型介质/计算事件与完成顺序，不重新执行真实 GPU 数值计算。不得把媒体 replay 说成“重现了真实 GPU 调度”。

默认 result 的 summary 不能冒充可回放 trace。

### 7.5 规范化与 hash

`canonical_json_v1` 规则：

- UTF-8，无 BOM；对象 key 按 UTF-8 字节序；无多余空白；
- 字符串用合法 UTF-8；双引号编码为反斜线加双引号、反斜线编码为双反斜线，U+0000–U+001F 统一用小写十六进制六字符 `\u00xx`；其他字符直接 UTF-8，不转义斜线，不使用 `\n` 等短转义；拒绝不成对 surrogate，不做 Unicode normalization；
- u64 用不带前导零的十进制字符串，0 为 `"0"`；
- 不允许重复 key、NaN/Infinity、浮点 target 时间；
- 顺序有语义的数组保留原序；集合先按规定稳定键排序；
- SHA256 小写十六进制。

语义事件 hash 的 framing：`type + NUL + canonical_payload + LF`。按同一流式 reducer 更新。

包含 storage/epoch/ordinal、逻辑地址、valid/service bytes、modeled arrival/completion、状态和有定义的 consumer/dependency 身份。物理 binding_id 不进入语义 hash；运行期 generation 归一化为该 storage/derived binding 按创建顺序从 0 编号的 `logical_generation`，仍在原 ledger 保留真实 generation。排除物理指针、run UUID、进程号、绝对路径、Host/GPU 墙钟、diagnostic hold，以及 `launch_proof_kind`、迟到 Host 确认和原始跨线程到达顺序；这些仍存 provenance。成功 launch 的规范 occurrence、对象关系和有效依赖继续参与 hash，不能因哪一方先证明 launch 而改变 base／hold 的目标语义。规范编码由共享 C++ encoder 实现，Python/PowerShell 不自行使用各自默认 JSON serializer 重算。

分别保存：

- `scope_semantic_hash`：选择及依赖/消费者规范，不含架构特定 kernel symbol；
- `semantic_request_hash`、`semantic_completion_hash`：顺序敏感；
- `served_page_set_hash`：集合有序化后 hash，不受 live 提交顺序影响；
- `local_dispatch_evidence_hash`：本机构建/kernel/stream 证据，不跨端要求相等；
- `artifact_identity_hash`：模块与工具链 provenance。

region serialized及PTX serial tile的result/record/base/hold在相同冻结条件下要求target、请求/完成及tile依赖hash完全相同。PTX独立live运行不作此顺序hash相等要求。

llama 完整图与 PyTorch 局部 Linear 的消费者集合不同，不要求 scope_semantic_hash 相同；跨框架比较源 storage/layout、选定字节 SHA，以及通过明确映射后的 region 请求语义。

### 7.6 时间报告的最小字段

以下为**CPU fixture 的示例**，不是 GPU_RA 实测结果：

```json
{
  "schema": "gpu_ra.result.v1",
  "run_status": "COMPLETED",
  "access_semantics": "region_ready_per_epoch_v1",
  "clock_mode": "serialized_target_v1",
  "scope_status": "COMPLETE_FOR_EXECUTED_SCOPE",
  "exercise_status": "ALL_REQUIRED",
  "target": {
    "valid": true,
    "reason": null,
    "metric": "gpu_activity_plus_region_service",
    "origin_media_ps": "100000",
    "target_end_ps": "200000",
    "target_gpu_media_time_ps": "100000",
    "compute_activity_ps": "30000",
    "exposed_media_wait_ps": "70000",
    "excludes": [
      "cpu_framework",
      "tokenization",
      "submission_gaps",
      "serving_queue"
    ]
  },
  "accounting": {
    "parent_reads_submitted": "2",
    "parent_reads_completed": "2",
    "parent_reads_failed": "0",
    "parent_reads_cancelled": "0",
    "dependencies_reused": "0",
    "pending": "0"
  },
  "observed": {
    "experiment_wall_ns": null,
    "model_phase_wall_ns": null,
    "backend_host_wall_ns": null,
    "protocol_host_wall_ns": null,
    "diagnostic_hold_wall_ns": null
  },
  "record": {
    "enabled": false,
    "complete": false,
    "replayable": false
  }
}
```

实际结果需再带identity、per-storage ledger、hash、witness和errors。示例是region CPU fixture，未测墙钟为null；真实模型case必须给出phase/experiment wall的来源与数值。PTX target还必须提供第5.9节的execution_model、dependency_point、tile_plan_hash、native/timed模块配对、tile计数、gate/reuse摘要和target_native_reference_ps/target_media_effect_ps；不能直接复制这个region示例的metric。

这里 `parent_reads_completed` 固定表示所有 terminal 回执的总数；failed/cancelled 是其中的互斥子集，成功数为 completed−failed−cancelled。守恒关系是 submitted=completed+pending；成功结束还要求 failed=cancelled=pending=0。同一语义适用于所有 adapter，不能有的把 completed 解释为成功数。

实际结果另含 `media.origin_ps`、各 epoch 的 `begin_ps/end_ps`、`media.inference_boundary_end_ps` 与 `media.terminal_ps`。前者保存 last-compute 时的目标边界，finish 不覆盖它；若 backend 的收尾 drain 产生更晚 terminal tick，单独报告并说明，不加入 target。

Host 各栏可与 GPU 执行、彼此计时区间重叠，不能假定相加等于 experiment wall。只有目标域 `compute + exposed_wait = target` 是本规范的守恒式。

### 7.7 统一错误与退出码

| Exit | error.category | 例子与结果 |
|---:|---|---|
| 0 | 无 | 正例通过，或原生 reference 完成；负例由 runner 根据预期错误判为 case pass |
| 2 | `INVALID_CONFIGURATION` | 空匹配、选择冲突、非法数字、非法字段 |
| 3 | `UNSUPPORTED_SCOPE_OR_CLOCK` | capability gap、未知 selected dispatch、未支持 clock 组合 |
| 4 | `ENVIRONMENT_BLOCKED` | 模型未准备、GPU/依赖不可用、资源不足、CUPTI 竞争 |
| 5 | `ARTIFACT_MISMATCH` | model/build/profile/config 身份不符 |
| 6 | `RUNTIME_CONTRACT_FAILURE` | 越界/写入、失效 lineage、重复/遗漏完成、协议失败 |
| 7 | `NUMERICAL_MISMATCH` | 本端 native/controlled 证据不同或原生不稳定 |
| 8 | `CLOCK_CONTRACT_FAILURE` | 游标倒退、profile boundary 错误、Host 污染 target |
| 9 | `EVIDENCE_INCOMPLETE` | 本 case 必需的 trace/footer/witness 不完整 |
| 10 | `INTERNAL_ERROR` | 未分类实现错误 |

`error.code` 保留前文具体字符串；同时给 `stage, epoch, consumer/subdispatch, storage, expected, observed`。拒绝/失败的最终目标值为 null；可在 diagnostics 留合法前缀游标，不将它报成完成推理时间。

新 dispatcher 必须在非零退出时仍保存结构化 result/error，并分别保存 stderr；不能只把它压成 PowerShell 的泛化异常。旧 CLI 保持兼容，其历史 exit 1 不强行重解释为新分类。


### 7.8 新 trace 容器与回放兼容

`gpu_ra.trace.v1` 使用 UTF-8 JSON header/footer 和分块 JSONL。容器版本保持 v1；header 必须增加明确的 `event_vocabulary_id=platform_target_events_v2`。外层容器相同不表示内部词汇可猜测兼容。所有新实现共享以下 **16 个规范事件**：

`INITIALIZATION, EPOCH_BEGIN, CONSUMER_ADMITTED, TILE_ARMED, TILE_LAUNCHED, PTX_PAGE_TRIGGERED, READ_SUBMITTED, READ_COMPLETED, READY_PUBLISHED, READY_DEPENDENCY, TILE_GPU_COMPLETED, COMPUTE_CONSUMED, TILE_COMPLETED, CONSUMER_COMPLETED, EPOCH_END, RUN_END`。

`required_events` 表示相应成功场景需要的事件种类和基数约束，不要求复用 tile 或 region 伪造冷页事件。整个枚举由公共 schema 定义并导出给 emitter、validator、reducer、replay 和测试；禁止各模块维护字符串同义词集合。

#### 7.8.1 状态、事件与触发条件的唯一映射

| 对象／状态转换 | 唯一规范事件 | 必须证明的事实 |
|---|---|---|
| Session 初始化完成 | `INITIALIZATION` | recipe、实际初始化结果、origin 与后台 continuation 摘要 |
| Session 进入 epoch | `EPOCH_BEGIN` | 前一 epoch 已闭合；介质状态保留、readiness 按政策重置 |
| Consumer 准入 | `CONSUMER_ADMITTED` | 实际路径、scope、clock、binding/generation 与 ticket 有效 |
| Tile PLANNED → ARMED | `TILE_ARMED` | before_tile 已发布许可和冻结入口；没有预发媒体请求 |
| Tile ARMED → LAUNCHED | `TILE_LAUNCHED` | 成功 Host 提交，或通过 active ticket 验证的实际 GPU trigger；只记一次 |
| Tile LAUNCHED → DEMAND_RECEIVED，冷页 | `PTX_PAGE_TRIGGERED` | 真实设备 source load 请求、ticket/page/site/地址关系有效 |
| Tile DEMAND_RECEIVED → MEDIA_PENDING | `READ_SUBMITTED` | 唯一 parent 已按冻结 offered_ps 接纳 |
| Tile MEDIA_PENDING → MEDIA_COMPLETED | `READ_COMPLETED` | parent 的全部必要 Global 完成，保存完成 tick 和 yield |
| Tile MEDIA_COMPLETED → READY_VISIBLE | `READY_PUBLISHED` | 完成信息先写、release 发布 READY 的真实事实；Host hold 可以在此前发生 |
| Tile READY_VISIBLE → DEPENDENCY_BOUND，冷页；或 LAUNCHED → DEPENDENCY_BOUND，复用 | `READY_DEPENDENCY` | 当前 ticket 绑定合法 completion；复用必须同 epoch/generation，引用已存在 parent |
| Tile DEPENDENCY_BOUND → GPU_COMPLETED | `TILE_GPU_COMPLETED` | 框架同步／声明的完成证明成功，不能用 Host 发射记录代替 |
| Tile GPU_COMPLETED → COST_ACCOUNTED | `COMPUTE_CONSUMED` | 匹配冻结 tile row 恰好消费一次；非 tile row 独立遵守各自边界 |
| Tile COST_ACCOUNTED → COMPLETE | `TILE_COMPLETED` | GPU、页依赖、成本都闭合，撤销 active ticket |
| Consumer DISPATCHED → COMPLETED | `CONSUMER_COMPLETED` | 所有实际 subdispatch／tile 完成；不重复消费父窗口成本 |
| Epoch → CLOSED | `EPOCH_END` | scope／请求／消费者／成本均闭合 |
| Session → FINISHED | `RUN_END` | 目标结束点已冻结，收尾与完整性状态可审查 |

冷页 tile 的完整顺序为 `TILE_ARMED → TILE_LAUNCHED → PTX_PAGE_TRIGGERED → READ_SUBMITTED → READ_COMPLETED → READY_PUBLISHED → READY_DEPENDENCY → TILE_GPU_COMPLETED → COMPUTE_CONSUMED → TILE_COMPLETED`。

同 epoch 复用顺序为 `TILE_ARMED → TILE_LAUNCHED → READY_DEPENDENCY → TILE_GPU_COMPLETED → COMPUTE_CONSUMED → TILE_COMPLETED`；不得伪造新的 trigger／READ／完成／READY 发布。live 与 region 使用适用的公共事件，不生成虚构 tile。失败走结构化 error 和不完整终态，不补造成功事件闭合。

旧草案中的 `TILE_ADMITTED、TILE_CONTEXT_PUBLISHED、GPU_LAUNCHED、GPU_SYNCHRONIZED、FROZEN_COMPUTE_CONSUMED、TILE_CLOSED` 只保留在明确拒绝的 legacy alias 测试输入中，不是 V2 的可接受事件。`TILE_GPU_COMPLETED` 是本规范的正式名称，不能误列为废弃词。词汇错误、事件缺失、重复完成、提前消费成本、复用时伪造新 READ 均由既定证据 suite 拒绝。

#### 7.8.2 因果归并、hash 与 replay

每事件带 run 内 `event_seq`、对象 ID 和必要依赖引用；请求／完成另有稳定 ordinal。`event_seq` 是 service owner 规范化后的因果观测序列，不是 GPU 全局指令序列，也不要求等于跨线程 wall 日志到达顺序。原始 Host 回调时间另留 provenance；第 5.9.6 节的早到 GPU trigger 可先证明 launch，不能等待 Host 返回才服务它。实际触发证明不可由仅有 planned launch 的记录替代。

语义 hash 包括真实完成 tick、offered、规范对象／依赖和冻结成本；不包含可变 Host 接收时间、owner lane、地址、20ms hold 时长、`launch_proof_kind`、迟到 Host 确认或原始跨线程到达顺序。字段名统一为 `launch_proof_kind`；其两种合法取值只影响 provenance。`READY_PUBLISHED` 记录实际发布事实，不能把其 wall timestamp 放进目标递推。replay 按 tile plan 重建 arrival、reuse、完成与成本，拒绝预提交、缺 tile、成本重复和终结后仍在途。

header 保存 logical inventory／plan、backend effective config、初始化 recipe、access／clock／admission policy、profile rows 和 provenance、输入身份；footer 保存状态、计数、语义 hash 和 chunks 清单。每个 chunk 有连续 sequence 范围、数量与文件 SHA。预算只影响实际执行开销，不得通过截断事件保持“完整”标签。

旧 `gpu-ra.media.v1` 等 trace 仍用旧 reader；未带本词汇 ID 的旧草案不能被 V2 reader 静默当成兼容。新 trace 的纯后端 replay 检查 EventLab subtree、adapter semantic version、词汇／时钟政策、有效配置、初始化和输入身份。双端二进制 SHA 可以不同且都记录；规范输出逐项精确相等才是通过，不用来源相同代替结果核验。

result 模式走同一枚举和 reducer，仅保留固定摘要／流式 hash；record 才写完整 JSONL。两者必须共享判定语义，不要求 result 为每个事件构造 JSON 对象。

## 8. 固定配置、第二框架与资源政策

### 8.1 后端配置只作为平台验收 fixture

本轮不扫描 HBF 参数。建立两份固定测试配置：

1. `configs/platform-v1/ptx.json`：复制现有 `configs/ptx.json`，仅将 `blocks_per_bank` 设为 262144；保留 pages_per_block=4 与现有 event budget。
2. `configs/platform-v1/region.ini`：复制现有 `configs/matrix.ini`，将 pages_per_block=4、blocks_per_bank=262144、zone_size_dlus=8；其他字段逐项保持原文件值，再通过现有 resolver 导出 effective 配置。

两者 geometry 均为 1 channel、1 die、2 banks、4 pages/block；32 KiB block group，逻辑容量 8 GiB。该容量用于容纳完整模型稳定逻辑布局，并非声称真实 GPU 多了 8 GiB 物理存储。初始化只面向 selected 区域及明确的服务 padding，范围外只保留逻辑位置。

原配置若含派生注释，不手动保留错误的旧容量注释；用 resolver 生成的新 effective 输出作为有效配置来源。每份 effective 配置 SHA 入 plan/result。若发现两条 adapter 的默认 timing 不同，分别如实记录；本轮不要求 PTX 与 region 的完成数值相同。`REGION_PLATFORM_V1` 的新 `channel_bytes=8 GiB` 与历史 `H0-512MiB.ini` 不同，历史 matrix 配置的 tick／origin／完成时间证据不可直接复用；只能在命题与依赖确实相同的部分保留历史参考。

region 的 parent 有效区间是整个 selected storage，后端请求服务字节为 `align_up(valid_bytes,64)`；TensorAccessBridge 注册相应模拟 padding。PTX 请求固定 4096 B 页，最后一页有效字节单列。两种服务都不能越过 storage reservation。

### 8.2 PyTorch F1 的明确实现

固定 **PyTorch 2.9.1+cu130、Python 3.12**。官方安装源提供该 CUDA 版本的 Linux/Windows wheel；两端实际 wheel 和依赖 hash 仍要记录。此版本固定是本轮兼容验收输入，不是对未来研究环境的版本要求。[R14]

固定输入：

- 原始权重为 M0 的 `blk.10.ffn_gate.weight` 完整 F16 字节；
- GGML ne=[1024,3072] 对应行主序 PyTorch weight=[3072,1024]；
- 从原 GGUF 字节范围导出，校验 byte length 与 SHA；无需数值转置。若导出代码真的重排了字节，必须另记 transform，不能假装只改 shape；
- bias=None、eager、无梯度、不启用 autocast/compile/graph，CUDA0、单调用线程；
- batch=1：两端运行两个 epoch；
- batch=8：仅 Linux 补一个 epoch，检验局部路径 shape 变化；
- 输入每个元素固定为 `((i % 17) - 8) / 8`，在 CPU 生成后转 F16 并上传；这些值可精确表示，输入 hash 入 manifest。

导出目录包含原模型 SHA、完整源 logical inventory/layout、selected storage ID、原 tensor/layout、raw weight 文件及其 SHA、PyTorch view 映射。只加载 G10 的 GPU binding；其他源 storage 仅保留逻辑清单，因此不会改变 G10 的 HBF 地址。

**控制边界：**

1. Python adapter 关闭前一计算窗口，调用公共 coordinator 消费 gap。
2. 通过 C ABI 请求完整区域就绪。
3. 取得 ticket 后调用原生 `torch.nn.functional.linear`。
4. `torch.cuda.synchronize`，采集/核对该 node 活动，消耗冻结 native 成本。
5. 通知 consumer completed；末尾关闭 tail、end epoch。

计算仍由 PyTorch 原生 CUDA 路径完成。公共核心不 include libtorch；Python 通过 ctypes 或等价的定宽 C ABI 绑定访问纯 Host 库。collector 使用两端各自明确的 CUPTI 库，按第 5.6 节采集。

**防止跳过包装边界：**

在此受控 fixture 的动态作用域安装一个版本固定的 `TorchDispatchMode` guard。它检查涉及 selected storage 的 ATen tensor 参数和已登记 view：

- 已支持的 metadata view（如 t/transpose/alias）登记别名，不收取媒体请求；
- 读 selected 的实际 Linear/mm 路径，必须持有本次有效 region ticket，才转发原生 op；
- selected 写入、未知 transform、没有 ticket 的直接读取，在转发前拒绝；
- 其他激活计算原生执行；
- native reference 使用相同 guard 和计算流程，但明确授权 native-reference ticket。

不能假定该 guard 截获任意外部指针、绕过 dispatcher 的扩展、compiled graph 或所有高层功能；这些不在 F1 合同内。F1 以固定 eager Linear 的实际 dispatch 链和负例证明本路径，避免宣称全 PyTorch 拦截。PyTorch 的 dispatch mode/extension 文档与源码支持这种动态作用域检查，但也明确存在不经相关 redispatch 的路径。[R17][R17a]

固定负例：在该 guard 内故意直接调用 selected-weight 的 F.linear 而不申请 ticket，检查原生 op 未被转发。再将同一权重 view 传入，仍须拒绝；不能仅按 Python 参数对象 identity 检查而漏掉别名。

上述“未转发”精确指首个读取selected数据的ATen op；允许的t/transpose/alias元数据操作可以已转发。ticket绑定epoch、occurrence、binding generation及本次F.linear动态调用作用域，退出时在finally中清除，不能授权随后另一次未包装调用。

### 8.3 资源与预算

删除通用代码中的模型特定空闲显存/Host 内存常数，改为报告实际预算项：

- 模型实际设备存储、KV、框架 compute buffer、F16→F32 派生副本；
- selected page states、range table、queue、owners、协议缓冲；
- 后端自身的布局/内容元数据。尤其现有 `reserve_gap` 可能按地址跨度扩展表，不能只按 selected bytes 估计；
- 成本采集 buffer、默认 summary ledger、可选 media/detail trace；
- 实际 `cudaMemGetInfo`、主机可用内存、原生加载峰值与分配错误。

按实际数量与 sizeof/容器分配推导，不添加“最多几个模型”或“最多 64 MiB 权重”的通用限制。需要明确预算时由 local manifest 给值，并保存预估与实际峰值；资源不足是 ENVIRONMENT_BLOCKED，不自动换模型、降 dtype 或删 scope。

live路径保留现有launch partition；target另使用明确的单warp getrows tile计划，并从实际行stride/页边界推导分块。当前固定 `projection_tile_rows` 一类 M0 尺寸推导不能进入通用判定；相关审计使用真实参数。Windows 不自动改变 TDR 或驱动设置。

wall watchdog、trace budget、EventLab event budget 分开报告：

- wall timeout 是实验运行失败/受阻，不是 target latency；
- trace 截断影响证据完整性；
- EventLab 事件预算耗尽是后端未完成，不能用部分结果授予 READY；
- 没有 GPU 协议死锁证据时，不为节省墙钟随意重置设备或影响别的作业。

### 8.4 校准墙钟与 EventLab 初始化预算

#### 8.4.1 Tile 数量与 CUPTI 窗口

通用 tile 计划仍按第 5.9.2 节逐行、按 32 元素上限和 4 KiB 页边界切分。下表是行连续、对齐且 D 可整除 32 的特例：`N_tile=(N_prefill+N_decode)×D/32`，实际实现不得以该简式代替页边界检查。

| 模型／条件 | 每次 two-step tiles | 1 预热＋3 采样的 tile 执行总数 | 正式 CUPTI tile 窗口／flush 数 |
|---|---:|---:|---:|
| M0：44＋1 tokens，D=1024 | 1440 | 5760 | 4320 |
| M1：仅在实际 tokenizer 得到 44＋1 tokens、D=2048 时 | 2880 | 11520 | 8640 |

5760／11520 是四遍执行次数；本版冻结预热 collector-off，因此不是逐 tile CUPTI 窗口数。M1 的 token 数、D、词表 V 和布局必须从实际模型导出，条件不符就重算预算，不拒绝一个原本支持的模型，也不改输入凑到示例数字。

用既定短 GPU `PLAT-P2-PTX-PROFILE` 的 192 tiles 探针，测每端完整 `launch+sync+flush+close` 窗口墙钟中位数与 p95。输出预算：

`estimated_calibration_wall = load + collector_off_warmup + 3×N_tile×window_wall + 3×other_window_wall + between_windows_cpu + export`。

各项划定不重叠的测量区间；已包含在 window_wall 内的 GPU 执行不能再加一次。给出中位数估算和 p95 情景，并标注模型其他窗口的来源。实际总墙钟另测，不能用估算覆盖。

| 假设每正式窗口墙钟 | M0 4320 窗口部分 | M1 条件例 8640 窗口部分 |
|---|---:|---:|
| 1 ms | 4.32 s | 8.64 s |
| 5 ms | 21.6 s | 43.2 s |
| 20 ms | 86.4 s | 172.8 s |

以上只是**预算算例，未实测**，尚需加加载、预热、其他窗口和输出。它使执行者能预估分钟量级开销，不能拿来充当 native GPU cost。probe 已在固定 case 内，不另加全模型校准摸底运行；适用 profile 一次生成后供 base／hold／record 复用。

#### 8.4.2 初始化页数：有效字节、reservation 与 padding

公开 PTX `reserve_layout` 将 selected storage 向 32 KiB block group 对齐后传给 `reserve`，后者逐 4 KiB 页面 WRITE，包括该 reservation 的 padding；`reserve_gap` 只为范围外逻辑位置留空，不发这些 WRITE。[R25][R7]

PTX 本轮的初始化政策冻结为：按逻辑 layout 顺序初始化每份 selected storage 的全部 `reservation_bytes`；若有 padding，保持 adapter 的既有确定性填充与初始化行为并入 recipe。valid bytes、padding bytes、初始化页数单列。padding 不因此成为 GPU 允许读取的有效权重地址。

`N_init_pages = Σ(selected storage reservation_bytes / 4096)`，不能只算本次 token 命中的页，也不能一概用 ceil(valid_bytes/4096)。例如 4096 B 的小 storage 占一个 32768 B reservation，需要初始化 8 页；两个这样的 PTX fixture 是 16 页初始化，运行时仍可只有 2 个 READ parent。region 保持 TensorAccessBridge 的既定初始化 recipe，不能套用 PTX 这套填充统计。

| 元信息条件 | F16 embedding 有效字节 | PTX 初始化页数 |
|---|---:|---:|
| V=151936、D=1024 | 311164928 | 75968 |
| V=151936、D=2048 | 622329856 | 151936 |

第二行是 M1 的条件预算示例，不代替读取实际 GGUF。151936 页约为 15.19 万页，也可写 148.375 Ki pages；“约 14.8 万”不能作为精确期望。表内两个例子恰为 32 KiB 的整数倍，故 padding 不额外增加页数。

#### 8.4.3 `max_events_per_batch` 的真实边界

公开 `TimingBackend::limits()` 把绝对上限设为 `events_already_executed + max_events_per_batch`；执行计数累计、不在每页归零。`reserve` 在每个初始化 WRITE 前刷新 limits，`read_batch` 每 batch 刷新，`begin_stream` 每 cohort 刷新。因此 `2000000000` 是**一个预算区间内新增事件的上限**，不是整个模型初始化或整次 RUN 的累计上限。[R7][R26]

新增 `single_target_parent_v1` facade 必须保持明确而有限的刷新位置：

1. 每个初始化父 WRITE 开始前刷新，服务到该父完成；最后 WRITE 后至首 READ 前的 compute／后台推进仍属于最后 WRITE 的区间。
2. 每个真实 target READ 开始前刷新；这个 READ 以及随后至下一 READ 前的 compute／后台事件共用该区间。同 epoch READY 复用不任意续预算。
3. `finish_target` 在已冻结 target_end 后单独刷新尾部预算；尾部 drain 不增加目标推理时间。
4. yield／resume、flush 或轮询不能刷新额度。累计数加额度须 checked uint64；同时保留每 tick／每 round 的独立上限（固定配置中均为 100000）。

不能从“7.6 万／15.2 万页 × 每页估计事件”直接断言 `2e9` 不够，也不能从早期平均值小就断言所有区间足够。

#### 8.4.4 不重启初始化的预算测量与验收

正式模型初始化的**前 min(256,N_init_pages) 页**记录每页 delta_events、实际墙钟、Global／fragment／attempt 计数、tick／round 峰值；接着在**同一 Session、同一介质状态**继续剩余初始化。前缀只是预算测量点，不是减小 scope，也不是销毁后再做第二遍初始化。

保存 `initialization-budget.json` 和完整运行摘要，至少包含：实际 V/D/布局、有效与 padding 页数、前缀均值／中位数／p95／最大值、累计事件估算及实际累计值、所有预算区间的最大 delta、对应父请求和后台活动、tick／round 峰值、剩余额度、初始化墙钟和估算误差。初始化估算可用 `已执行前缀事件 + 剩余页数×前缀每页均值`，p95／max 只作风险情景，不能作为介质行为不变化的数学上界。

后续每个区间持续检查硬上限。只有固定配置的短探针与完整指定运行均成功，且给出区间峰值和余量，才可声明此运行的 `2e9` 足够；本文不预填“已证明足够”。预算耗尽或后台不进展必须返回结构化失败，未完成 parent 不发 READY，目标时间无效。不得自动增大额度、修改介质参数、跳过 padding 或缩小 scope。

这些检查分别落在 `PLAT-P0-ENV` 的静态数量、`PLAT-P2-PTX-PROFILE` 的窗口预算、`PLAT-P2-PTX-CLOCK` 的刷新／耗尽 fixture，以及既定 M0/M1 target case 的初始化与全程监控。不增加新的完整模型组合。

## 9. 分阶段开发与固定结束条件

各阶段采用第 2.0 节冻结的单一 `codex/exp-ID` 集成实验线。Linux 先完成新增功能与受影响检查，记录候选 commit；Windows 获取**同一个 commit**独立构建并提交差分证据。Windows 修复回到同一线并按变更影响重验。每次管理动作关联真实实验 ID／RUN，阶段只用 PLAT 命名空间；本轮不自动合入三条版本线。

### PLAT-P0：冻结来源、历史证据与用例输入

**实现/准备项**

- 按第 2.0.4 节先完成 runner 之外的治理／CLI／new／显式集成准备，保存 source-map、calibration-adoption 的识别保留状态及 argv 绑定；建立 `tests/platform/cases-v2.json`、端点 local manifest 模板及 receipt schema；同时交付 `verify-platform.ps1` 的 catalog/receipt/已存在命令路由骨架，PLAT-P1/PLAT-P2逐步注册各自命令，PLAT-P3接统一公共校验器。
- 按实际状态机登记 start 后，先执行 `PLAT-P0-BASELINE` 核验上述准备工件；P0 不提前要求 P2 的共享校准引擎已实现。
- 为本次候选使用独立 BuildRoot。
- 记录代码、EventLab subtree、llama source/patch/tree、模型/输入 SHA、编译器、driver/runtime、可见 GPU。
- 读取已有 `docs/validation.md` 与原始 JSON，标记为 historical_reference。
- 复制固定测试配置并 resolver 检查；不更改原 release 配置。
- 将本文 companion case catalog 导入 repository 路径；禁止将缺失项自动记 pass。catalog 版本、29 项 IDs 与本文核对。

**两端执行**

运行既有 PTX CPU 测试、capabilities、本机安装哈希核验、无模型六请求／三 epoch protocol 与其 replay，不传旧验证入口的 `-Model`。另由 `PLAT-P0-IDENTITY` 在每端各做 M0 的两次无媒体 two-step：同一 PTX 参考二进制，进程启动前分别 unset／0 设置 TF32，仅比较完整数值 witness；适用的既有 exact witness 可复用。该门禁允许门控关闭的旧 PTX 参考用于数值对照，但它不能充当 PLAT-P2 的未插桩原生成本来源。

**结束条件**

合法基线、集成候选、管理动作和源码迁移证据完整；两端可构建同一来源；protocol 6 parent／3 epochs 与自身 replay 一致；TF32 单变量数值门禁通过；旧完整模型证据可追溯但没有伪装成新构建实测。M1 文件身份在 manifest 中已固定；文件尚未准备时其后续 case 保持 blocked，不影响已完成的 PLAT-P0 协议事实。

### PLAT-P1：模型元信息拆分与范围完整控制

**建议修改/新增文件**

| 文件区域（新增名称为建议落点） | 负责内容 |
|---|---|
| `src/core/storage_inventory.*`、`scope_plan.*` | storage/view/origin/selector/逻辑布局；无框架头 |
| `src/core/consumer_contract.*`、`capability_catalog.*` | occurrence、capability 与准入状态 |
| `src/adapters/llama/weights.*`、`dispatch.*` | 实际 llama 枚举、binding、alias/derived、图与发射桥接 |
| `patches/llama-cuda.patch` | 模型枚举、scheduler/backend 路由与实际 dispatch hook、错误传播 |
| `src/ptx/model.cpp` | 使用 plan；去模型 SHA/311/一次消费者/固定 embedding 页公式 |
| `src/common/model.hpp` | 通用 Model/Weights 与 selector；legacy 参数映射保持兼容 |
| `src/ptx/page_service.*` | per-storage summaries；合法零请求；phase activation；原设备协议不变 |
| `tests/fixtures/legacy_qwen3_06b.json` | M0 SHA、311、三块 6 MiB、历史页数/输出等专用断言 |
| `tests/platform/scope_*` | alias/范围/派生/前置拒绝 fixtures |

本阶段先统一全 ggml-cuda PDL 宏与 RESTRICT 构建身份，完成公共 partition／hook 与 rewrite pass 的解耦及真正未改写的 PTX native 构建；这些是 `PLAT-P1-HOOK-REVIEW` 的前提。PLAT-P2 只在此基础上新增 tile 组织与配对，不再次晚改全局 PDL 政策。

新增 `inventory/native-audit/plan/run-plan` 的范围相关部分。native-audit 是明确的无媒体原生对照，收集实际消费者、dispatch 和数值基线；它不声称 selected 已被仿真。plan 使用这些事实与 capability catalog 生成正式控制计划，运行时再次检查，防止 audit 与实际分支不同。

PLAT-P1 起即遵守第6–7节的对象与规范化规则，并实现所需公共编码基础；PLAT-P3负责共享库和完整事件/报告整合，不到PLAT-P3才重新选择一套schema。

**固定实验**

- 先完成 `PLAT-P1-HOOK-REVIEW` 的真实 hook 前后代码、返回链和 native passthrough 配对审查，随后才运行 admission marker 和模型用例。
- 两端 CPU：共享大 allocation 的不相交 storage、精确 alias、view 闭包、冲突 exclude、未知 overlap、不同 selector 地址不变、合法 no-hit/缺服务区分、derived generation/epoch。
- 两端短 GPU：unknown selected dispatch 未发射 marker；同 epoch 重复消费/下 epoch 重置沿用协议 fixture。
- Linux：M0 + S-L，固定 two-step，匹配 native 对照。
- Windows：M0 + S-G10，固定 two-step，匹配 native 对照。

**结束条件**

Linux 实际受控范围中 conversion/MMVF/binbcast/getrows 四类的适用路径有 launch 和服务证据；Windows 代表 FFN 的 Prefill/Decode 有证据。两端 required storage/phase 均完成、无绕过、数值不变。改变层号、张量数、大小和 row geometry 的代码全部由 metadata 驱动。

如果 M0 某类实际 dispatch 与预设路径不一致，输出具体分支与缺口并修复 PLAT-P1 能力绑定；不能仅用 op 名字或旧计数把本项记为通过。

### PLAT-P2：PTX目标时钟、原生成本与区域辅助路径

**实现项**

- `src/core/target_clock.*`、`native_compute_profile.*`：profile读取、两种target策略、成本消费与等式校验。
- `src/adapters/llama/serial_getrows.*`与`patches/llama-cuda.patch`：真实单warp tile launch、native/timed配对、逐tile同步、元信息/输入校验。
- `src/ptx/tile_clock_bridge.*`、`page_service.*`、`ptx/rewrite_ptx.py`及共享设备ABI：active tile票据、实际触页→offered、READY-only target等待、旧live兼容。
- `src/ptx/timing_backend.*`：target单在途注入/父完成yield/空闲advance接口，保持EventLab原介质策略；不得复用会超前drain的调用。
- `src/profiling/activity_collector.*`、`activity_decoder_*`：吸收核验后的 `082e41b` 采样引擎和表读写，再补第 5.6 节 decoder 与 tile 窗口；显式 calibrate 与已有首次使用入口共享实现。
- 从 `src/matrix/matrix.cpp` 抽出通用 gap/node/tail，移除“恰好三个 FFN consumer”的断言。
- `src/matrix/gate.hpp` 保留 bridge 后端实现，通过中立 request/completion 适配；新增同 epoch ready 去重。
- 新增固定 Host hold hook，位于服务完成与消费者 release 之间。
- 输出 target/media/host/gpu 分栏、成本来源与 unsupported reason。
- `calibrate`、region及PTX target的`run-plan`参数可用。PTX native校准必须使用改写前产物，不能用root=NULL代替。
- 复用 PLAT-P1 已交付的全构建 PDL 与 true-native 基础，补 tile 模块配对、对应产物／站点证据、hook 增量审查和第 8.4 节窗口／事件预算；082e41b 共享引擎在本阶段实际迁移并验证自动／显式双入口。

**固定实验**

- 两端 CPU：C01 mock 计算/完成时钟、C02 固定 EventLab 请求、C03 hold、C04 profile/clock 负例。
- 两端 collector：union CPU fixture、已有短 CUDA conversion 活动/空窗口 fixture；版本/掉记录负例。PLAT-P2不依赖尚未交付的PyTorch adapter，F1兼容采集在PLAT-P4验证。
- Linux：M0 + S-D3；Windows：M0 + S-G10。各自采 native 表一次，再用同一表运行 base/hold。
- 每端两个模型epoch、一个storage，region parent成功数为2，hold次数为2。
- 两端PTX CPU：PTC01–PTC04固定tile/页复用/epoch/完成边界/负例。
- 两端PTX短GPU：固定getrows fixture验证原切分与单warp切分数值一致、真正native成本、单页/尾tile和READY-only协议；不依赖模型或PyTorch。
- 两端PTX正式模型：M0+S-E+two-step，独立本机native profile，base/20ms hold；页请求数由实际索引/row geometry计算，tile数与成本闭合。

**结束条件**

目标等式精确成立；base/hold 的 offered/completed/target/hash 完全一致；hold 有明确墙钟证据。受控运行没有用在线受污染 duration 更新 native 成本。两端真实成本允许不同；固定 CPU 输入输出相同。

**PLAT-P2结束必须同时包括PTX正式target正例：target.valid=true、总值非空、tile因果链完整，且真实hold阻塞成立。** 仅region通过或live返回null时PLAT-P2仍未完成。未支持的MMVF等组合应拒绝，这是负例通过，不是核心正例的替代。

### PLAT-P3：公共接口与统一证据

**实现项**

- `include/gpu_ra/platform_c.h`、`src/ffi/platform_c.cpp`：第 6 节 ABI。
- `src/core/evidence.*`、`canonical_json.*`、`result_schema.*`：统一 reducer 与验证器。
- PTX Host service publish 映射中立事件；region 同样映射。
- 独立 Host-only CMake 入口（如 `host/CMakeLists.txt`），使 coordinator/EventLab bridge 与 collector 不依赖编译 llama CUDA 后端。
- 完整 record footer、schema version、新旧 reader 路由与错误保留。新事件容器命名 `gpu_ra.trace.v1`；现有 `gpu-ra.media.v1` 等旧 schema 用原 reader，不按标点或版本数字猜测兼容。
- `scripts/gpu-ra.ps1`/安装 registry：登记新能力与库，保持实际加载身份核验。
- `scripts/verify-platform.ps1`：调用公共 schema/validator，不能复制第二套范围/时钟算法。

**固定实验**

- 两端 ABI struct-size/version、UTF-8/含空格路径、DLL/so exports、库依赖、错误与 caller-owned buffer。
- 两端各一份 M0 + S-G10 的 PTX media record/replay；使用匹配 native witness，默认 result build 即可。
- 两端各一份PLAT-P2 region范围的record/replay，与同profile的result对照。
- 两端各一份M0+S-E的PTX target record/replay，复用依赖匹配的PLAT-P2 base/profile；完整记录tile、请求、依赖、成本，验证目标总值及1 ns/遗漏tile篡改。
- 两端 CPU：缺 footer、篡改完成 1000 ps、重复／遗漏 completion、未知 schema／词汇 ID、旧同义事件、缺 launch、提前记成本与 reuse 伪造 READ 的负例。

**结束条件**

两种target在相同冻结输入的result/record中逻辑值与hash相同，独立replay逐项匹配且收尾；旧PTX live每份记录只对自身exact replay。result不分配逐load/site大规模日志；PTX target必要的tile票据和固定摘要属于正确性协议，不能因轻量模式省略。

PLAT-P1/PLAT-P2 receipt 的 dependency fingerprint 完全匹配时可以复用；不匹配则只补对应 native/profile/短受控 case。不能为了“本阶段也跑过一次”重复有效长证据。

### PLAT-P4：新模型与第二框架验收

#### PLAT-P4a：M1，仅 Linux

执行三条固定路径：

1. **PTX live：M1+S-M1+two-step**，原生对照与受控result，保持原模型泛化命题。
2. **PTX target：M1+S-E+two-step**，由实际行几何生成tile计划，冻结本端真正native成本，必须得到有效目标时间。
3. **region：M1+S-D3+two-step**，生成适用成本表后执行一次受控result。

不重复 M1 的 hold、record 全矩阵；这些协议/时钟命题复用 PLAT-P2/PLAT-P3 证据。补的命题是：新 metadata/shape/read footprint 与消费者实际绑定正确，以及新成本表按同一合同可用。

**结束条件**

- M1 使用原 generic inventory/selector/clock，无新增模型名/层数/维度分支；
- PLAT-P3 冻结的 PTX 改写规则 hash 保持相同；
- 如出现新 kernel 实例但访存已被现有规则支持，允许增加产物/能力绑定及针对性检查，不将它写成模型专用规则；
- scope 完整且 required storage/phase 均实际消费；embedding 页预期由实际 row geometry 得出；
- 数值匹配；PTX target与region的目标等式均有效、profile身份匹配；PTX target为空时M1目标能力交付未完成；
- Windows M1 明确标记 NOT_RUN，不写成已完成双端 M1 验证。

如果出现新的访存语义或执行机制超出本轮能力合同，PLAT-P4a 对应 case 保持 CAPABILITY_GAP，不换模型替代。此时平台的“能报告缺口”成立，“M1 该范围已接入”的交付项未完成。修复是否仍在本轮合同内按能力类型判定，不能在验收时降低目标。

#### PLAT-P4b：PyTorch F1，两端

新增代码集中在：

- `python/gpu_ra/torch_adapter.py`、`torch_scope_guard.py`、`native_profile.py`；
- `scripts/export_weight.py`：固定 GGUF 来源与 raw weight/完整源 inventory 导出；
- Torch 环境 lock、fixture/case 及 launcher 登记。

两端 batch=1：原生校准/对照、base、hold；Linux 的 hold 同时开启 record 并 replay。Linux batch=8：原生校准/对照与一个受控 epoch。两端均执行“直接读取无 ticket”和 alias view 绕过负例。

**结束条件**

- 原生 F.linear 实际执行，完整 G10 storage 的区域依赖生效；
- 公共 storage/layout/request/completion/clock/evidence 被复用；
- Linux/Windows 的纯 Host C ABI 均可加载，CUPTI provenance 有效；
- base/hold 精确保持目标值与数值结果；
- 框架 guard 的拒绝发生在转发该未授权数据读取 op 之前，允许先前合法 metadata view；
- 不为 PyTorch 重写 EventLab、等待协议或 replay 算法。

本项结论限定为 PyTorch 受控 Linear。它提供真实第二框架连接点，也明确保留未来完整模型 graph/alias/并发适配工作。

## 10. 固定验收矩阵与命令合同

### 10.1 Case catalog

`L/W` 表示 Linux/Windows 都必须；`L` 表示仅 Linux 必须。下面表格及配套 JSON 是固定验收集合，不是所有模型/模式/平台的笛卡尔积。

| Case ID | 阶段/端点 | 固定输入与动作 | 必须观察到的结果 |
|---|---|---|---|
| PLAT-P0-BASELINE | PLAT-P0 共享治理／两端核对 | AGENTS、三线谱系、实验工具、台账、双父集成和校准迁移 | 合法 codex/exp-ID；三类身份不混用；无自动回流；本地不可见项不得预填 PASS |
| PLAT-P0-ENV | PLAT-P0 L/W | 来源、安装、工具链、模型/输入身份 | receipt 与实际加载产品一致；历史证据独立标记 |
| PLAT-P0-RULES | PLAT-P0 L/W CPU | 既有 PTX Python 测试 | 本端规则/编译夹具通过 |
| PLAT-P0-PROTOCOL | PLAT-P0 L/W GPU | 既有两页、三 epoch 探针及 replay | 6 个 parent；错误探针按预期拒绝；自身 replay 精确 |
| PLAT-P0-IDENTITY | PLAT-P0 L/W 无媒体 GPU | M0 同二进制，TF32 unset／0，各 two-step；可复用匹配 witness | 完整 logits／KV／argmax 一致；环境对照来源明确；不冒充成本采集 |
| PLAT-P1-SCOPE | PLAT-P1 L/W CPU | 第 3–4 节 scope/alias/lineage 正负例 | 地址稳定；闭包正确；错误可定位 |
| PLAT-P1-HOOK-REVIEW | PLAT-P1 L/W 构建／静态 | 实际 hook 前后代码、返回链、同源 native passthrough | 源码与 patch hash、配对清单完整；缺项不能开始受控 admission |
| PLAT-P1-ADMISSION | PLAT-P1 L/W 短 GPU | unknown selected subdispatch marker | 该 subdispatch 未发射；不能仅事后 fail |
| PLAT-P1-M0-L | PLAT-P1 L | M0/S-L，Prefill+Decode，native/result | 4 类实际路径覆盖；required scope、数值和协议通过 |
| PLAT-P1-M0-W | PLAT-P1 W | M0/S-G10，Prefill+Decode，native/result | 本端 FFN 路径与数值通过 |
| PLAT-P2-CLOCK | PLAT-P2 L/W CPU | C01–C04；固定 fixture/profile | 精确时间/状态、hold 不变、负例拒绝 |
| PLAT-P2-COLLECTOR | PLAT-P2 L/W | union fixture、有效/空GPU窗口、版本负例 | 25000 ps；无记录泄漏/丢失；正确decoder |
| PLAT-P2-PTX-CLOCK | PLAT-P2 L/W CPU | PTC01–PTC04；tile miss/reuse、epoch、后端yield与负例 | 105000 ps固定算例；无+1或超前drain；负例拒绝 |
| PLAT-P2-PTX-PROFILE | PLAT-P2 L/W 短GPU | F16 getrows [2,2048]、索引[0,0,1]；native采集与协议 | 192 tiles、2个页请求；切分数值一致；profile/单页约束 |
| PLAT-P2-PTX-L | PLAT-P2 L | M0/S-E，two-step，本机profile，base/hold | 有效PTX目标时间；请求/成本闭合；hold只改实际耗时 |
| PLAT-P2-PTX-W | PLAT-P2 W | 同上，Windows本机profile与产物 | 同一时间合同，本端数值与真实阻塞证据 |
| PLAT-P2-REGION-L | PLAT-P2 L | M0/S-D3，本地 profile，base/hold | 2 个 parent；2 次 hold；目标完全相同 |
| PLAT-P2-REGION-W | PLAT-P2 W | M0/S-G10，本地 profile，base/hold | 同上，成本使用 Windows 本地表 |
| PLAT-P3-ABI | PLAT-P3 L/W CPU/加载 | C ABI、路径、版本、导出、依赖检查 | 可调用、错误保留、无 libtorch/llama/cudart 依赖 |
| PLAT-P3-PTX-RECORD | PLAT-P3 L/W | M0/S-G10，live media record/replay | 本trace精确重放；null仅属live诊断 |
| PLAT-P3-PTX-TARGET-RECORD | PLAT-P3 L/W | M0/S-E，target result/record/replay | target非空且精确相同；tile依赖/时间篡改被拒绝 |
| PLAT-P3-REGION-RECORD | PLAT-P3 L/W | 各端 PLAT-P2 范围，result/record/replay | 同 profile 的 ticks/hash 精确相同 |
| PLAT-P3-EVIDENCE | PLAT-P3 L/W CPU | 缺 footer、改 tick、重复/遗漏完成 | 明确拒绝；不输出完整 replay 结论 |
| PLAT-P4-M1-PTX | PLAT-P4 L | M1/S-M1，live two-step，native/result | metadata泛化；冻结pass复用；read footprint正确 |
| PLAT-P4-M1-PTX-TARGET | PLAT-P4 L | M1/S-E，two-step，适用tile计划/profile/result | 元信息驱动切片；有效目标时间；无模型专用PTX规则 |
| PLAT-P4-M1-REGION | PLAT-P4 L | M1/S-D3，本地 profile/result | 通用 Weights 与成本表可用；2 个 region parent |
| PLAT-P4-TORCH-B1 | PLAT-P4 L/W | F1 batch1，两 epochs，native/base/hold | 2 个 parent；目标/数值不变；L 追加 record/replay |
| PLAT-P4-TORCH-B8 | PLAT-P4 L | F1 batch8，一 epoch，native/result | 1 个 parent；shape 对应 profile |
| PLAT-P4-TORCH-GUARD | PLAT-P4 L/W | 无 ticket 直接读取及 alias view 负例 | 未转发首个违规数据读取 op；错误含 storage/consumer |

配套 JSON 的 `catalog_id=gpu_ra_platform_plan_v2`、`plan_version=2`、`catalog_version=2`；根 schema 为 `gpu_ra.case_catalog.v2`，编排条目为 `gpu_ra.catalog_case.v2`；`stage`表示PLAT-P0..PLAT-P4，与workload的prefill/decode/step阶段不同。resolver将模型条目的引用/默认值展开为第10.5节的`gpu_ra.case.v1`再交给plan；CPU/协议条目则展开为指定命令/suite的输入，不虚构model字段。原始catalog条目不能直接冒充已经解析的运行plan。

C01 固定 mock sequence：origin=100000 ps，compute=20000 ps，A 服务=40000 ps，compute=10000 ps，B 服务=30000 ps。预期 end=200000 ps，elapsed=100000 ps，compute=30000 ps，wait=70000 ps。

C02 使用真实 EventLab：两个 4096 B fixture storage，逻辑 base 0/32768，固定初始化顺序 A→B；冻结 compute 为 20000/10000 ps，顺序按 C01；两端 effective config、输入/profile 完全相同。其具体 EventLab ticks 由后端计算，要求两端逐字段相同，不以 Host 实测墙钟产生 expected 值。

C03为第5.8节region base/hold；C04为错误profile/clock组合、倒退tick、1 ns篡改及排空不变量。新增PTC01–PTC04见第5.9节；PTC01固定三tile算例end=205000 ps、elapsed=105000 ps、compute=35000 ps、wait=70000 ps。所有CPU fixture标记synthetic compute，不能宣称某GPU的实际预测值。

### 10.2 现在可以使用的命令

下面是**当前仓库已有命令**。在每端 PowerShell 7 中，从仓库根执行；变量是实施端显式填写的本机路径，不是本文已探测到的机器状态。

```powershell
$GpuRaBuildRoot = "./build/platform-v2"
$GpuRaOutput = "./runs/PLAT-P0-local-protocol"
# $GpuRaCudaRoot、$GpuRaPython、$GpuRaJobs 由本机 manifest 给出。

pwsh -NoProfile -File ./scripts/build.ps1 `
  -BuildRoot $GpuRaBuildRoot `
  -CudaRoot $GpuRaCudaRoot `
  -Python $GpuRaPython `
  -Jobs $GpuRaJobs

& $GpuRaPython -m unittest discover -s ptx -p 'test_*.py'

$GpuRaEntry = Join-Path $GpuRaBuildRoot "install/gpu-ra.ps1"
pwsh -NoProfile -File $GpuRaEntry capabilities

pwsh -NoProfile -File ./scripts/verify.ps1 `
  -Entry $GpuRaEntry `
  -Output $GpuRaOutput
```

不要给这次 PLAT-P0 加 `-Model`；该选项会进入已有硬编码的完整模型验证。[R9] 可复用有效的既有安装/协议 receipt 时，无需为了重复执行上述块再构建一次。

现有 matrix 可保存/复用 `--save-compute-table / --compute-table`；现有运行也有 `--native-reference`、`--mode record --trace-scope media` 和 `replay --trace`。但当前没有通用 scope/clock/plan 参数，不能把下节新命令套到旧安装上。[R10]

### 10.3 本轮必须实现的新命令

统一入口继续使用 `gpu-ra.ps1`；Linux wrapper 继续转发。新命令与旧 `run` 分开。这里的“新命令”指统一产品入口增量；`calibrate` 的采样能力来自已有实现吸收，不意味着另造引擎。实验 start／finish／verify 由第 2.0 节管理器负责，下面命令不承担其职责。

| 新命令 | 最早交付 | 输入/输出合同 |
|---|---|---|
| `inventory` | PLAT-P1 | adapter 独立命令：model/framework → 清单与本次绑定说明；不调用 open 来加载模型、不初始化 EventLab；正式 Session 重新绑定 |
| `native-audit` | PLAT-P1 | model + case → 匹配原生两步、实际 dispatch、token schedule、inventory、数值 witness |
| `plan` | PLAT-P1 | case + inventory/native audit + capability/build registry + 适用时的compute-table → READY、NEEDS_CALIBRATION或具体gap；PTX target同时产生tile-plan/gate-map绑定 |
| `run-plan` | PLAT-P1 PTX live；PLAT-P2 PTX target/region | frozen plan、匹配本机 binding、可选 profile → structured result/witness/trace |
| `calibrate` | PLAT-P2 | 复用并扩展已吸收的首次使用校准引擎；collector-off warmup＋3 samples → profile／witness；PTX 另核验真正 native 配对与窗口预算 |
| `contract-test` | PLAT-P0 数值参考准备路由；PLAT-P1/PLAT-P2/PLAT-P3 分 suite | 固定 CPU/短 GPU fixture → structured receipt |
| `replay` schema 分流 | PLAT-P3 | 旧 trace 用旧 reader，新 trace 用规范 reader |
| `export-weight` 或对应脚本 | PLAT-P4 | M0 file + 完整源 inventory + tensor key → raw bytes 与 F1 metadata |

调用示例为**交付后的命令合同，不是当前已能执行的功能**：

```powershell
# 每个输出目录必须未存在。$GpuRaCase 为已解析成本机路径的 case JSON。
pwsh -NoProfile -File $GpuRaEntry native-audit `
  --model $GpuRaModel `
  --case $GpuRaCase `
  --output ./runs/example-native

pwsh -NoProfile -File $GpuRaEntry plan `
  --case $GpuRaCase `
  --native-audit ./runs/example-native/audit.json `
  --output ./runs/example-plan

# region + serialized_target、PTX + ptx_serial_tile_target 都必须校准：
# 上一次不带compute-table的plan为NEEDS_CALIBRATION，仅可原生校准。
pwsh -NoProfile -File $GpuRaEntry calibrate `
  --plan ./runs/example-plan/plan.json `
  --output ./runs/example-profile

pwsh -NoProfile -File $GpuRaEntry plan `
  --case $GpuRaCase `
  --native-audit ./runs/example-native/audit.json `
  --compute-table ./runs/example-profile/compute-profile.json `
  --output ./runs/example-ready-plan

pwsh -NoProfile -File $GpuRaEntry run-plan `
  --plan ./runs/example-ready-plan/plan.json `
  --compute-table ./runs/example-profile/compute-profile.json `
  --mode result `
  --output ./runs/example-base `
  --verify-dir ./runs/example-base-witness

pwsh -NoProfile -File $GpuRaEntry run-plan `
  --plan ./runs/example-ready-plan/plan.json `
  --compute-table ./runs/example-profile/compute-profile.json `
  --host-hold-ns 20000000 `
  --mode result `
  --output ./runs/example-hold `
  --verify-dir ./runs/example-hold-witness
```

仅旧PTX live的run-plan不传compute-table/host-hold；新PTX target必须传匹配tile计划的compute-table，并支持上例20ms hold。clock_mode来自已冻结plan，CLI不能绕过准入临时改模式。target record使用`--mode record --trace-scope target --trace-dir <fresh>`，完整记录tile/计算/介质依赖；live继续使用`--trace-scope media`。native-audit明确无媒体；只有plan READY的受控路径才能正式run-plan。

两种target共用两阶段计划规则：未提供适用compute-table时，plan验证可静态确定的前提、生成切分及成本行身份，返回命令成功的NEEDS_CALIBRATION；calibrate使用这个计划做原生采样；再由plan --compute-table验证并产生READY计划。若调用者提供了错误表，应明确ARTIFACT_MISMATCH，不自动忽略并转校准。live和已有synthetic fixture不虚构采样步骤。

profile绑定`compute_compatibility_hash`，由模型/输入、实际数值路径、tile或窗口计划、设备及native构建/采集身份组成，排除profile内容自身、plan_status、媒体参数、hold、record方式和运行期物理地址。NEEDS_CALIBRATION与READY计划共享该执行身份，但文件SHA可以不同；profile不能引用包含它自身hash的最终plan hash，避免循环依赖。最终READY plan另外固定profile文件SHA；run-plan再次传入compute-table时必须同hash。只改变媒体配置且执行身份未变可以复用成本，依赖证据照常核对。

`plan`生成的身份还包括native audit实际分支证据与运行时再次检查义务。audit是获取模型事实和数值对照的原生运行，不授权后续未知路径绕过。

### 10.4 新 runner 的双端使用

新增 `scripts/verify-platform.ps1` 参数固定为：

```powershell
# 待相应阶段实现后的统一入口。
pwsh -NoProfile -File ./scripts/verify-platform.ps1 `
  -Stage PLAT-P2 `
  -Endpoint linux-sm89 `
  -Manifest ./local/platform-v2.linux-sm89.json `
  -Entry ./build/platform-v2/install/gpu-ra.ps1 `
  -Output ./runs/PLAT-P2-linux-sm89
```

Windows 仅将 Endpoint 与本机路径换为自己的值，例如 `local/platform-v2.windows-sm120a.json`。`-Stage` 只接受 `PLAT-P0..PLAT-P4`，不得把旧 P1–P7 当本 catalog 阶段。可用 `-Case <预定义ID>` 恢复一个 case；命令必须位于已按真实 experiment 绑定登记的 RUN 内，不代替管理器创建或结束 RUN。

runner 必须：

1. 先验证源码/输入/配置/依赖，再决定 executed 或 reused。
2. 仅执行该端该阶段 catalog 指定的 case；not-run/blocked 不计 pass。
3. 准备原生 witness/profile 的依赖；适用时复用，身份不符时只重做对应依赖。
4. 以 argv 数组调用子进程；不拼接包含路径/JSON 的 shell 命令。
5. 每条子命令保存 stdout JSON、stderr、exit code 与实际产物 hash。
6. 负例核对预期 error code 和 marker；不是“任意异常都算通过”。
7. 不隐式下载/升级依赖、改媒体参数、改 scope 或减少 epochs。
8. 写 `stage-receipt.json`，每项标 `executed/reused/blocked/not_run/failed` 及 dependency fingerprint。

素材准备是 PLAT-P0 的显式步骤：执行人可使用已有文件，或按锁定 repo revision 获取指定文件并核对 SHA。runner 不代替这一步作不可见的环境变更。

### 10.5 可实现的 case/plan JSON 示例

以下为 M0/S-D3 的 region case。`@M0@`、`@REGION_CONFIG@`、`@PROMPT@` 是 catalog resolver 的 token；在 plan 前必须用 local manifest 解析为实际文件并核对 SHA。未知 token 是配置错误，不能原样传给执行器。

```json
{
  "schema": "gpu_ra.case.v1",
  "id": "PLAT-P2-REGION-L",
  "framework": "llama",
  "adapter": "region",
  "model": {
    "path": "@M0@",
    "sha256": "74878aba1d10648eae3d6cfef822f8c59ce3217b3808b35fce2dd02d975952a2"
  },
  "scope": {
    "selection_unit": "whole_storage",
    "include_names": ["blk.3.ffn_down.weight"],
    "exclude_names": [],
    "phases": ["prefill", "decode"],
    "strict": true
  },
  "workload": {
    "kind": "two_step_reference_v1",
    "prompt_file": "@PROMPT@",
    "prompt_sha256": "ce4fa40becfa4a191064fbda15721985a953ae231557ea6f6f8f7b669e0d1a74",
    "epochs": "2"
  },
  "execution_profile": "llama_single_cuda0_v1",
  "logical_layout": "stable_weight_storage_32k_v1",
  "access_semantics": "region_ready_per_epoch_v1",
  "clock_mode": "serialized_target_v1",
  "backend": {
    "adapter": "tensor_bridge_v1",
    "config_file": "@REGION_CONFIG@"
  },
  "compute_profile_policy": {
    "metric": "cupti_activity_union_v1",
    "warmup_runs": "1",
    "sample_runs": "3",
    "reduction": "per_boundary_median"
  },
  "variants": [
    {"name": "base", "mode": "result", "host_hold_ns": "0"},
    {"name": "hold", "mode": "result", "host_hold_ns": "20000000"}
  ],
  "required_exercised": {
    "storages": ["blk.3.ffn_down.weight"],
    "phases": ["prefill", "decode"]
  },
  "expected": {
    "parent_reads_completed": "2",
    "parent_reads_failed": "0",
    "parent_reads_cancelled": "0",
    "pending": "0",
    "scope_status": "COMPLETE_FOR_EXECUTED_SCOPE",
    "target_valid": true
  }
}
```

ScopePlan 在该输入上补齐以下**运行前必须解析**的内容：完整 inventory/layout、effective scope 与 alias closure、native audit/workload schedule、capability/module binding、所有前提与禁止组合、backend effective config/hash、执行/分段配置、资源估计、required evidence、schema/hash。成本表作为独立 artifact 在 run 时绑定；所有 file path 都有内容身份，不以路径相等代替 hash 相等。

Local manifest 最低字段：endpoint_id、checkout/revision、BuildRoot/Entry、Python/CUDA/CUPTI 路径及身份、M0/M1 路径及 SHA、prompt、fixture 配置、F1 raw artifact、Torch lock、receipt cache 根与显式预算。缺少本 case 必需项即 blocked；不能用全局默认偷偷补另一个模型或库。

## 11. 验收判定、证据复用与交接

### 11.1 双端比较规则

| 比较对象 | 要求相同的内容 | 不要求相同的内容 |
|---|---|---|
| 同一 CPU clock/backend fixture | 规范输入、状态、offered/completed/target 整数、计数、语义 hash | Host wall |
| 同端region或PTX target base/hold/record | 相同 frozen profile、请求/完成、target、数值输出 | Host 开销、trace 文件物理布局 |
| 同端 PTX 与自己的 native | 完整数值 witness、有效 scope、协议/页集合不变量 | 含门控的实际 GPU wall |
| 一份 PTX trace 与 replay | 该 trace 的顺序、完成 tick、terminal 与摘要 | GPU 数值执行；replay 不运行模型 |
| 两端真实 GPU 运行 | 公共 schema、storage/layout/选择、各自已声明的通过条件 | logits SHA、PTX site 数、native duration、live cohort 与最终 media tick |
| llama 与 PyTorch 局部路径 | 相同原 storage/逻辑地址/字节 SHA；规范请求的可比字段与依赖规则 | 全图 consumer ID、scope hash、GPU 算法与目标总成本 |

现有发布记录已经显示两端 site 数、同模型 logits SHA 和在线 PTX 批次／最终 tick 不同，不能当成跨端必须相等的量。[R1] 本轮还增加全构建 PDL／RESTRICT、TF32 显式配置及 PTX true-native／tile 身份；尤其 SM120a 新产物与 dff 历史构建不同。历史 logits、site 清单、path signature 或成本不能因模型名相同而复用；先按实际依赖逐项判断。SM89 的 PDL 负例是构建合同证据，不要求出现运行行为差异。

### 11.2 证据复用规则

每份 receipt 附 `claim` 与 `dependencies`，复用的是具体命题，不是模糊的“这个模型以前跑过”。

| 变化 | 必须补的最小证据 | 可以复用 |
|---|---|---|
| 新模型，已有执行条件成立 | inventory/alias/实际分支、footprint、同端 native 对照、相应成本表 | PTX 规则、页协议、已固定 clock 契约 |
| scope 选择变化，分段不变 | 选择闭包/expected footprint/受影响路径 | 相同 native profile（身份完全匹配时） |
| inventory/alias/derived 逻辑变化 | CPU 正负例、一个真实受影响范围 | 无关后端 clock fixture |
| PTX pass 或设备 ABI 变化 | 规则测试、两端相关产物与短协议、每个受影响消费者类别 | 不相关模型内容身份 |
| EventLab/clock/coordinator变化 | 固定CPU时间与边界负例、每端短PTX target/base-hold；受影响时补region | 未受影响的权重字节与数值参考 |
| Host C ABI/加载变化 | 两端 layout/export/load/error、一个短受影响路径 | 不相关完整模型实验 |
| 单端 CUDA/compiler 变化 | 该端重新构建、相关路径、native profile | 另一端未受影响证据 |
| 只改报告展示/文档 | schema/序列化/链接检查 | 没有语义变化的 GPU 证据 |

不自动启动 `模型 × method × mode × OS × GPU` 全排列。也不把一次局部范围成功写成新构建全权重验证。

输出区分：

- `historical_reference`：旧提交曾测过；
- `inherited_applicable`：依赖身份和命题足以支持复用；
- `measured_this_build`：本构建实际执行；
- `not_run / blocked`：未验证。

### 11.3 每个阶段的证据目录

每端每 stage 使用新目录，至少包含：

| 文件/子目录 | 内容 |
|---|---|
| `baseline-manifest.json / comparison-manifest.json` | 管理基线、产品锚点、集成双父／候选、数值参考；实验 ID、真实 RUN 关联 |
| `source-map.json / calibration-adoption.json / experiment-cli-binding.json` | 源码迁移、已有校准吸收与真实生命周期参数映射；共享文件可用 SHA 引用 |
| `hook-manifest.json / hook-review.md` | 每点前后代码、错误返回链、native passthrough 与补丁审查 |
| `build-manifest.json / pdl-evidence/` | 全 TU 定义、预处理源码、实际加载产物提取与双端 PDL 证据 |
| `calibration-budget.json / initialization-budget.json` | collector-off 政策、窗口实际墙钟、页数、预算区间与累计事件 |
| `environment.json` | 实际工具链/GPU/CUPTI/模块身份 |
| `case-resolved.json` | token 解析后 case，含输入/配置 SHA |
| `inventory.json / plan.json` | 逻辑与 adapter 清单、正式范围/能力计划 |
| `native/` | 原生 audit、数值 witness；需要时含原始 profile samples |
| `compute-profile.json` | 冻结成本与全部provenance |
| `tile-plan.json / gate-map.json` | 仅PTX target：规范切片、实际launch/PTX站点与native/timed配对；不得沿用旧物理地址 |
| `base/ / hold/ / record/` | 实际执行 result、stderr 与 witnesses |
| `trace/` | 仅 record case；header/chunks/footer |
| `replay/` | 独立进程验证结果 |
| `case-receipt.json` | 预期/观察、全部 checks、exit、依赖与证据路径 |
| `stage-receipt.json` | planned/executed/reused/blocked/failed 汇总 |

不适用的目录不创建；没有 trace 的 case 不创建空 trace 后标完整。结果中保存相对路径加内容 hash，端点绝对路径留 local provenance。

### 11.4 最终平台能力声明模板

完成全部必需 case 后，发布说明应具体写成：

> 在固定GPU_RA/llama构建与单GPU只读权重配置下，llama adapter支持metadata驱动的storage选择、别名/转换检查和真实dispatch准入。PTX在F16 embedding单warp getrows tile的受控执行下，按实际load触发页服务，并以冻结真正native成本和EventLab完成依赖输出有效目标时间，已通过Host hold、页复用、epoch、数值及回放验证；该预测采用prefix-folded模型，不代表原生高并发GPU调度。普通PTX live仍报告实际耗时与范围/协议证据。region作为独立辅助路径复用公共时钟/证据；Linux验证M0/M1，Windows验证M0代表路径；PyTorch受控Linear复用公共基础。

发布时附通过 case IDs、实际 commit/module/profile 身份和未测组合。若某项未通过，对应能力保持 blocked，不修改模板把缺失部分包装成已完成。

### 11.5 完工检查表

- [ ] 基线谱系、合法实验分支、真实生命周期、源码迁移和台账续接可核验；无自动回流。
- [ ] 旧 P1–P7 未重定义；本文与 catalog 29 项 PLAT IDs 一致；本地未知项未写成通过。
- [ ] 082e41b 校准已按实际来源吸收，自动与显式入口没有两套采样引擎。
- [ ] 全 ggml-cuda PDL 定义、SM89／SM120a 证据、RESTRICT 新身份和 true-native 配对完整。
- [ ] 同源 hook／passthrough 与错误传播审查通过；TF32 单变量对照通过。
- [ ] 16 事件、状态映射、因果 launch 证明、reducer／replay 使用同一规范。
- [ ] 预热／正式窗口数量准确；初始化 padding、区间预算与累计事件分列，硬上限有实测余量。
- [ ] 公共核心无 Qwen checkpoint、311、固定层号、固定矩阵维度或固定 vocab/页公式。
- [ ] exact alias 不重复登记；共享 allocation 不被误合并；selected transform 有 lineage。
- [ ] unknown selected subdispatch 在发射前拒绝；普通激活未被扩展进权重 scope。
- [ ] target 只由冻结 compute 与 EventLab 依赖推进；Host wall 分列。
- [ ] CUPTI decoder、头/库、窗口完整性与 profile provenance 可核验。
- [ ] PTX必需target正例全部valid=true且非空，scope与tile依赖闭合；live的null不能替代。
- [ ] PTX成本来自真正未插桩同tile模块；目标无wall deadline、无任意+1、无超前drain、无tile/父窗口重复计费。
- [ ] 受控tile模型的范围与prefix-folded近似明确；未支持的并发/MMVF组合准确拒绝。
- [ ] result 轻量汇总与 record/replay 的证据能力分开。
- [ ] M1 的新增内容主要是元信息、配置与适用的 profile，未增加模型专用 PTX 规则。
- [ ] PyTorch 的新代码集中在 adapter/guard/绑定；公共后端与 clock/replay 复用。
- [ ] 双端最小矩阵完成，未测项明确；没有依赖跨 GPU 数值或 wall 时间强行相等。

## 12. 来源与核查依据

链接固定到审计源码，避免 master 后续变化使设计依据漂移。本文所有新 schema、API、case、状态和阶段都是拟交付设计；它们不是来源中已经存在的功能。

| 引用 | 主要支持的代码事实 |
|---|---|
| [R1] | Windows/Linux 已发布环境、数值/协议/重放结果与跨端差异 |
| [R2] | PTX固定模型、登记/页数/graph检查、执行设置及现有live时间限制 |
| [R3] | 构建期 PTX 改写、地址检查与支持/拒绝的访存形式 |
| [R4] | 页状态、FIFO/cohort、Host 发布、收尾与观测实现 |
| [R5] | matrix CUPTI 窗口、成本表与逻辑时钟消费 |
| [R6] | 固定 Model/Weights、三块 FFN、模型 SHA 与执行参数 |
| [R7] | TimingBackend offered/completed、初始化/逻辑 gap 与 streaming |
| [R8] | TensorAccessBridge 的区域、Global 拆分和 compute continuation |
| [R9] | 既有验证脚本及 -Model 的完整旧用例 |
| [R10] | 当前 CLI、结果/记录/回放和计算表使用方式 |
| [R11] | 固定 llama eval callback 的 ask/观察取消语义 |
| [R12] | 固定 CUDA 实际 dispatch 与 graph_compute 返回路径 |
| [R13] | M1 发布文件内容 SHA 与完整提交身份 |
| [R14] | PyTorch 2.9.1 cu130 的官方双端安装版本 |
| [R15]、[R15a] | CUPTI 13.2 / 13.0 活动 record 类型与 API |
| [R16] | CUPTI 头与加载库 API version 的区别和校验接口 |
| [R17]、[R17a] | 固定 PyTorch dispatch mode 源码及扩展边界 |
| [R18] | 现有构建组织、平台目标与工具入口 |
| [R19] | 固定getrows的逐元素gather/cast/store及参数化索引/stride/launch |
| [R20] | CUDA block调度不保证跨block先后，不能靠未来block推进当前等待 |
| [R21] | EventLab开放floor、completion yield、feedback continuation及advance_before边界 |
| [R22] | 固定 common.cuh 的 PDL 构建／launch／设备条件及 RESTRICT |
| [R23] | 公开 127 行、4 文件 llama CUDA patch 的实际覆盖 |
| [R24] | CMake 的 native 变体、PTX 构建与编译组织 |
| [R25] | PTX reserve_layout 的 32 KiB reservation／初始化 padding |
| [R26] | EventLab 累计事件、tick／round 限制及执行队列 |
| 来源 U1 | 用户本轮审阅中的本地 V1/V2/V3、AGENTS 和台账事实；本地待核验，不冒充公开源码事实 |
| 来源 H1 | 可取得的 2026-11-29 历史路线图快照；只能支持历史条目含义，不能支持本地最新完成状态 |

[R1]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/docs/validation.md
[R2]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/src/ptx/model.cpp
[R3]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/ptx/rewrite_ptx.py
[R4]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/src/ptx/page_service.cu
[R5]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/src/matrix/matrix.cpp
[R6]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/src/common/model.hpp
[R7]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/src/ptx/timing_backend.cpp
[R8]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/third_party/hbf-eventlab/include/hbf_eventlab/adapters/tensor_access_bridge.hpp
[R9]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/scripts/verify.ps1
[R10]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/docs/usage.md
[R11]: https://github.com/ggml-org/llama.cpp/blob/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9/ggml/include/ggml-backend.h
[R12]: https://github.com/ggml-org/llama.cpp/blob/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9/ggml/src/ggml-cuda/ggml-cuda.cu
[R13]: https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/blob/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-f16.gguf
[R14]: https://pytorch.org/get-started/previous-versions/
[R15]: https://docs.nvidia.com/cupti/13.2.0/api/group__CUPTI__ACTIVITY__API.html
[R15a]: https://docs.nvidia.com/cupti/13.0.1/api/group__CUPTI__ACTIVITY__API.html
[R16]: https://docs.nvidia.com/cupti/13.0.0/api/group__CUPTI__VERSION__API.html
[R17]: https://github.com/pytorch/pytorch/blob/v2.9.1/torch/utils/_python_dispatch.py
[R17a]: https://docs.pytorch.org/docs/2.9/notes/extending.html
[R18]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/scripts/build.ps1
[R19]: https://github.com/ggml-org/llama.cpp/blob/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9/ggml/src/ggml-cuda/getrows.cu
[R20]: https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/01-introduction/programming-model.html
[R21]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/third_party/hbf-eventlab/include/hbf_eventlab/runtime/simulation_session.hpp
[R22]: https://github.com/ggml-org/llama.cpp/blob/b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9/ggml/src/ggml-cuda/common.cuh

[R23]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/patches/llama-cuda.patch
[R24]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/CMakeLists.txt
[R25]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/src/ptx/media_backend.hpp
[R26]: https://github.com/ZeePgm/GPU_RA/blob/dff80177c565776295d861619a51c9fb5e3633c4/third_party/hbf-eventlab/src/infrastructure/event_queue.cpp

## 附录 A：最小 C ABI 签名草案

以下是第6节函数合同的可直接落地头文件形状，**只有声明，没有当前可调用实现**。metadata JSON 使用正文定义的 schema；逐页快路径不通过这些 JSON 函数。

```c
#ifndef GPU_RA_PLATFORM_C_H
#define GPU_RA_PLATFORM_C_H
#include <stdint.h>

#if defined(_WIN32)
# if defined(GPU_RA_BUILDING_PLATFORM)
#  define GPU_RA_API __declspec(dllexport)
# else
#  define GPU_RA_API __declspec(dllimport)
# endif
#else
# define GPU_RA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void *gpu_ra_session_v1;

typedef struct gpu_ra_binding_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t binding_id;        /* run-local, not a semantic hash identity */
    uint64_t generation;
    const char *storage_id_utf8;
    uint64_t storage_id_bytes;
    uint64_t device_ordinal;
    uint64_t context_token;     /* opaque adapter-provided identity */
    uint64_t device_base;
    uint64_t valid_bytes;
    uint32_t flags;             /* bit 0: immutable; remaining bits zero */
    uint32_t reserved;          /* must be zero */
} gpu_ra_binding_v1;

GPU_RA_API int gpu_ra_open_v1(
    const char *config_utf8, uint64_t config_bytes,
    gpu_ra_session_v1 *out_session);
GPU_RA_API int gpu_ra_load_plan_v1(
    gpu_ra_session_v1 s, const char *plan_utf8, uint64_t plan_bytes);
GPU_RA_API int gpu_ra_bind_storage_v1(
    gpu_ra_session_v1 s, const gpu_ra_binding_v1 *binding);
GPU_RA_API int gpu_ra_initialize_v1(
    gpu_ra_session_v1 s, uint64_t *out_origin_media_ps);
GPU_RA_API int gpu_ra_begin_epoch_v1(
    gpu_ra_session_v1 s, const char *epoch_utf8, uint64_t epoch_bytes);
GPU_RA_API int gpu_ra_before_consumer_v1(
    gpu_ra_session_v1 s, const char *consumer_utf8,
    uint64_t consumer_bytes, uint64_t *out_ticket);
GPU_RA_API int gpu_ra_before_tile_v1(
    gpu_ra_session_v1 s, uint64_t consumer_ticket,
    const char *tile_utf8, uint64_t tile_bytes, uint64_t *out_tile_ticket);
GPU_RA_API int gpu_ra_after_tile_v1(
    gpu_ra_session_v1 s, uint64_t tile_ticket,
    const char *completion_utf8, uint64_t completion_bytes);
GPU_RA_API int gpu_ra_register_derived_v1(
    gpu_ra_session_v1 s, const char *derived_utf8, uint64_t derived_bytes);
GPU_RA_API int gpu_ra_consume_compute_v1(
    gpu_ra_session_v1 s, const char *segment_utf8, uint64_t segment_bytes);
GPU_RA_API int gpu_ra_after_consumer_v1(
    gpu_ra_session_v1 s, uint64_t ticket,
    const char *completion_utf8, uint64_t completion_bytes);
GPU_RA_API int gpu_ra_end_epoch_v1(
    gpu_ra_session_v1 s, uint64_t epoch_id);
GPU_RA_API int gpu_ra_finish_v1(gpu_ra_session_v1 s);
GPU_RA_API int gpu_ra_read_result_v1(
    gpu_ra_session_v1 s, char *buffer, uint64_t capacity,
    uint64_t *out_required_bytes);
GPU_RA_API int gpu_ra_abort_v1(gpu_ra_session_v1 s);
GPU_RA_API int gpu_ra_close_v1(gpu_ra_session_v1 *session);

#ifdef __cplusplus
}
#endif
#endif
```

补充 ABI 规则：

- 仅支持本轮 x86_64 两端；binding 默认8字节布局，sizeof=80，storage_id_utf8 offset=24，device_base offset=56；编译与 ctypes 均做固定 layout 检查。
- 普通函数返回第7.7节的分类码；`read_result` 可返回 API 专用 `100=BUFFER_TOO_SMALL`，不改变 Session 原错误。
- `buffer=NULL, capacity=0` 查询所需长度（包含结尾 NUL），返回0；随后读取同一不可变 snapshot。mutating API 不因输出 buffer 查询被重复执行。
- `open` 失败将 out_session 置空；可用 null session 的 read_result 读取本线程最后一次 open 错误。其他错误保存在对应 Session，不能被查询函数覆盖。
- end_epoch/finish 后通过 read_result 获取摘要；读取不改变时钟、请求计数或状态。
- close 成功后置空 handle，空 handle 的 close 为幂等成功；仍在使用的 Session 不得被另一线程关闭。
- BindingDesc 的 device address 由框架 adapter 验证，公共 Host 库不解引用它，也不能凭 JSON 宣称已经验证真实 GPU 指针。
- controlled Session 不接受 native-reference ticket；原生 guard ticket 只在单独的无媒体审计/校准上下文中有效。

`before_tile/after_tile`只适用于PTX target。before_tile不做Host预取；after_tile在实际GPU同步成功且服务/reuse证据闭合后消费该tile成本一次。`consume_compute`只能消费非tile窗口，active tile存在时禁止；tile row不能先由通用API消费来绕过完成验证。对应父GET_ROWS的after_consumer只关闭生命周期，不重复计其整个窗口成本。失败时保留结构化上下文并清除active ticket，不能将部分target标为完整。

collector 的配套接口使用独立 handle，提供 open(绝对库路径/期望SHA/API)、flush_idle、begin(segment_id)、end(segment_id,result)、close。result 至少含 kernel/memcpy/memset 数、union_duration_ps、dropped/invalid/foreign-device records 及 native path digest；调用方在 begin 前/end 前负责 GPU 同步。

## 附录 B：交付给两端执行者的任务边界

**Linux 端任务**：按 PLAT-P0→PLAT-P4 实现公共核心、llama 桥接、目标时钟和 F1 适配；每阶段提交源码、固定 case 的 receipt 和剩余缺口。不得修改 case 的模型/范围/时间口径使失败变成通过。

**Windows 端任务**：对同一候选 commit 完成该阶段 W 项，重点定位编译目标、C ABI、加载/路径、CUPTI decoder、SM120a 产物与真实代表路径；提交可移植修复和相同 schema 的 receipt。M1 不在 Windows 本轮必测清单内。

**集成判定**：只按第10节固定集合和第11节依赖规则合并证据；既有发布结果作为历史基线，新能力依靠新契约和实际 required cases。任何自动化代理交接都须附候选 commit、已运行/已复用 case、明确未测项、错误码、对应产物路径及下一条已定义任务。

**本轮完成的判据**：PLAT-P0–PLAT-P4全部29项按各自端点完成或具有明确适用的复用证据，其中PTX target正例必须实际得到有效非空目标值。仅region可计时或PTX仍只有live/null时，不得宣布核心时间优化完成。最终使用同一规范说明“选中什么、为何完整、哪一次真实PTX读取触发服务、何时就绪、目标时间如何得到、实际推理耗时是多少、哪些组合尚未验证”。

## 附录 C：本轮审阅意见的处理结果

| 审阅项 | V2 冻结的处理 | 文档／用例 |
|---|---|---|
| 基线、分支、公开与本地布局 | V1 合法实验派生＋显式 dff 集成；三类基线；不自动回流；本地实际治理核验 | §2.0、`PLAT-P0-BASELINE` |
| 082e41b 已有 CUPTI 校准 | 先读真实增量并提取；calibrate 只是共享引擎入口；旧表按身份复用 | §2.0.3、§5.5–5.6、PLAT-P2 |
| P 编号冲突与台账 | 全部新阶段／case 用 PLAT；旧 P1–P7 保留；双向交叉引用，最新台账不覆盖 | §2.0.5、§9–10、历史路线图补记 |
| SM89／SM120a PDL 非对称 | SM89 编译定义＋预处理；SM120a 再验非空完整设备产物无 PDL 指令；env-only 按端点判定 | §5.9.3、PTC04、`PLAT-P2-PTX-PROFILE` |
| RESTRICT 全构建副作用 | 宏覆盖全 ggml-cuda；native／controlled 同配置；重建受影响 site、signature、profile | §2.1、§4.4.1、§11.1 |
| 三套事件词汇 | 唯一 16 事件、词汇 ID、状态映射与启动竞态规则；旧别名拒绝 | §5.9.6、§6.5、§7.8、PLAT-P3 证据 suite |
| 发射层新补丁规模 | 每 hook 真实前后代码独立审查；native 共用 hook 的 passthrough；错误链逐层返回 | §4.4.1、`PLAT-P1-HOOK-REVIEW` |
| 校准窗口与 EventLab 预算 | 预热不采集；4320／条件 8640 正式窗口；同 Session 256 页前缀；逐区间预算和 padding | §5.9.7、§8.4、既定 profile／target cases |
| TF32 身份 | 两端 M0 同二进制、unset／0 无媒体数值对照 | §2.1、`PLAT-P0-IDENTITY` |
| expected 结构不一致 | `PTX_TILE_PROFILE_V1.expected` 改为 `{id, description, expected}` 列表，与 suite 校验共用 resolver | 配套 JSON、`PLAT-P2-PTX-PROFILE` |
| inventory 与 C ABI | inventory 在 adapter 独立枚举；open 建空 Session，load_plan 消费清单，run 重新绑定 | §6.4、§10.3、附录 A |
| REGION 历史配置证据 | 8 GiB effective 配置新身份；H0-512MiB 的 tick 证据不可复用 | §8.1、配套 `REGION_PLATFORM_V1` |

**本次文件核查的能力边界：** 代码事实与文档／JSON 一致性检查可在当前环境完成；用户本地提交、AGENTS、实际 experiment 参数、双端编译、数值对照、CUPTI 墙钟和完整 EventLab 预算仍是计划中的执行任务。文档中所有数值预算算例、CPU 合同固定值和历史结果都与新增实测分开标识。
