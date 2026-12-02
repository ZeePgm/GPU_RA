# GPU_RA：vLLM 正式接入实验计划 r1

## 0. 文档身份与交付目标

本计划依据用户提出的 vLLM 两阶段实验方案、上一轮评审，以及实际分支源码重新制定。它是一份待实施规格；本次工作仅完成只读源码核查和计划编制，新增服务器操作、GPU 实验和仓库提交均为 0。

| 项目 | 固定值或处理方式 |
|---|---|
| 审查分支 | feat/Platform |
| 审查提交 | 1893f524117f30946624160ddb691db5f0d6fe61 |
| 承接关系 | GitHub compare 已确认承接 e81898e5b76c5f183e6d309c3af8cea8fa599a5e；领先 22 个提交、落后 0 个 |
| 计划版本 | gpu_ra.vllm_plan.r1 |
| 配套清单 | GPU_RA_vLLM_Acceptance_Cases_r1.json；12 项，全部为 planned_not_executed |
| 新阶段编号 | VLLM-S0 至 VLLM-S5；新用例 VLLM-C01 至 VLLM-C12 |
| 实施端点 | biglittle2，Linux，RTX 6000 Ada / SM89，单 GPU |
| 正式能力 | vllm.embedding_f16_i64_serial_tile.v1 |
| 执行 profile | vllm_f16_embedding_serial_v1 |
| 访问与时钟 | page_first_touch_per_epoch_v1 + ptx_serial_tile_target_v1 |
| 回流目标 | feat/Platform；本轮不安排回流 v1/v2/v3 历史线 |

**正式交付：用户通过 GPU_RA 统一入口，发起真实 vLLM 请求；对一块完整 embedding 权重存储实施 PTX 页门控，取得独立的设备读取证据、范围覆盖结论、数值对照、受控目标时间及公共回放结果。**

首轮采用“vLLM 原生模型、调度器与 worker + GPU_RA 受控 embedding 实现”。它替换选中 embedding 消费点的内核和调度组织，其余模型继续正常执行。公开能力名称必须包含受控执行配置。原生 ATen 并行 embedding 的透明 PTX 改写是另一条后续路径，本轮不以完成该路径作为交付条件。

已有 PyTorch F1 继续承担 Host C ABI / region 路径的小型回归，不扩充其模型名单。

## 1. 分支核查带来的具体修订

### 1.1 已经完成的工作直接继承

当前仓库已经包含 P0 正式勘误：Linux 现行判定为 26/26，跨 TF32 输出关系为 DIFFERENT，固定 TF32=0 的 P1–P4 仍全部通过。规则修订使用离线重评，新增 GPU 运行 0 次。下一阶段不重新申请 TF32=0 基线，不再运行跨 TF32 等价性试验。[R02]

部分历史逐区间预算日志已经按批准清理；现行报告说明了保留证据核验的范围。新计划引用这些历史报告时，必须保留执行提交、判据版本和保留状态，不能再声称被清理的大轨迹仍完整存在。[R02]

### 1.2 实际复用表

| 代码位置 | 核查到的现状 | 本轮处理 |
|---|---|---|
| src/core/target_clock.cpp | 已有 embedding_tiles、请求/完成/READY/成本递推 | 直接复用算法和协议 |
| src/ptx/tile_gate.hpp | 已有系统映射单票据 mailbox 和实际 source-load 计数 | 保留字段布局 |
| src/ptx/tile_owner.cpp | 已有真实设备请求、服务线程、EventLab、20 ms hold、GPU event 检查 | 注入模块绑定及设备/context 身份，复用实际闭环 |
| ptx/tile_site.py | READY-only 门控可复用；source selector 固定为 half→float getrows | 分离门控生成与具体源访存识别，新增 I64/F16/F16 能力 |
| ptx/compile_cuda.py、rewrite_ptx.py | 只处理 convert/mmvf/binbcast/getrows 四类 TU | 新增显式能力入口；保留旧 unit/site 编码 |
| src/ptx/serial_getrows.*、tile_consumer.* | I32 索引、F32 输出、ggml 调用约定 | 新建 vLLM 适配，不强套旧结构 |
| src/core/storage.* | 已有根存储、别名、范围选择、32 KiB 逻辑布局；origin 偏向原文件字节 | 复用区间与布局，新增加载后张量来源语义 |
| src/profiling/activity.cpp | 已有 CUPTI 活动归属、区间并集、丢记录检查 | 复用；补 worker 窗口和有界活动审计 |
| src/profiling/calibration.cpp | 已有一次 collector-off 预热、三次采样、中位数和 witness 自一致性 | 直接复用，不新建稳定性 P0 |
| src/core/evidence.cpp、replay.cpp | 已有 16 事件和独立后端/时钟回放 | 保持事件与回放算法 |
| include/gpu_ra/platform_c.h、src/ffi/page_session.hpp | 已有 tile Host 接口，但接收适配器上报的设备观察 | 保留；本轮不用它代替真实 CUDA bridge |
| scripts/gpu-ra.ps1、configure.ps1 | 按 method/clock 路由 llama executable；无 framework 路由 | 增加 framework 维度与 Python adapter 启动描述 |
| reproduction/experiment.py | 仅有 v1/v2/v3 基线映射 | 正式新增 platform→feat/Platform |

上述判断来自固定提交的源码，具体链接见文末。[R03–R17]

### 1.3 两个重要更正

第一，实际协议 epoch 使用 **1=Prefill、2=Decode**。旧评审中用 0/1 描述阶段，不能照抄为协议值：当前门控拒绝 epoch=0，公共回放也从 epoch=1 开始。展示用 phase_index 可以是 0/1，但不进入协议替代 epoch。[R04][R05]

第二，公共 Host C ABI 确实已有 before_tile/observe_tile/after_tile。其 PageSession 不负责实际 CUDA mailbox，并且要求所有 session 操作来自创建线程。现有 CPU transport fixture 不能视为设备接线证据。本轮选择复用真实 TileOwner；同一请求不再创建第二个 PageSession、EventLab 或 TargetClock。[R06]

## 2. 已确定的实现路线

### 2.1 唯一拥有关系

统一入口启动 vLLM adapter；vLLM 通过 LLM.generate、调度器与真实 GPU worker 执行请求。worker 包装选中 embedding 消费点，调用独立 CUDA bridge。bridge 以 C++ 循环发射每个 tile，TileOwner 的服务线程处理设备请求并独占 EventLab 与 TargetClock。

每个受控会话只有一个 TileOwner。Python 不逐 tile 调 ctypes，不从 CPU 预先提交页读，不另写一套等待或目标时间计算器。

公共 Host C ABI 仍服务既有 F1 / region。统一的是产品入口、存储和能力描述、服务/时钟语义及正式证据，不要求所有路径经过同一个 Host-only DLL。

### 2.2 新构件与有限公共改动

以下路径均是**拟新增**，不是当前分支已有功能：

| 新位置 | 责任 |
|---|---|
| src/adapters/vllm/cli.py | inventory/native-audit/plan/calibrate/run-plan 命令 |
| src/adapters/vllm/worker.py | 实际 worker 生命周期、step 关联、所选 embedding 接入 |
| src/adapters/vllm/inventory.py | checkpoint 与加载后存储登记、别名和 generation |
| src/adapters/vllm/plan.py | 能力、输入、消费者、tile 和成本表绑定 |
| src/adapters/vllm/bridge.py | ctypes、Tensor 生命周期和当前 CUDA stream |
| src/adapters/vllm/witness.py | embedding、完整 logits、有效 K/V 的采集与比较 |
| src/adapters/vllm/bridge.cpp | C ABI、模块验证、整个 consumer 的 tile 调度 |
| src/adapters/vllm/kernels/embedding_f16_i64.cu | 单 warp、I64 索引、F16 位复制 |
| include/gpu_ra/cuda_bridge_c.h | 新增薄 CUDA bridge ABI |
| adapters/vllm/CMakeLists.txt | 独立 CUDA bridge 与成对内核构建 |
| tests/vllm/cases-r1.json、tests/vllm/acceptance.py | 新清单和验收逻辑 |
| scripts/verify-vllm.ps1 | 新 runner；复用正式统一入口 |

公共侧只改本轮实际需要的连接点：

- TileOwner 的模块绑定/解绑与 device/context 参数化，并增加 owner 线程内只读统计快照。
- PTX 门控生成与 source selector 分离，增加一个显式能力描述。
- Inventory 增加版本化的加载后来源描述，保留历史身份算法。
- 统一入口与 adapter 注册增加 framework 与 launch argv。
- 实验管理器增加 platform 版本。
- CUPTI 有界审计导出；保持既有 union 成本与 path hash 定义。

不合并 TileOwner 与 PageSession，不把 page_service.cu 的全部 live 四 TU 接入搬入新 bridge，不重写 EventLab、TargetClock 或正式 replay。

## 3. 基线、分支和环境

### 3.1 先修复真实存在的实验入口缺口

当前 experiment.py 的 VERSIONS 固定为 v1/main、v2/codex/v2-readonly、v3/codex/v3-joint；new 没有任意 --base 参数，descriptor 还校验 base_ref。因此下面的 platform 命令在修改前不可用。[R12]

实施顺序：

1. 在 feat/Platform 的普通维护提交 G 中增加 platform→feat/Platform，同时更新 AGENTS.md、EXPERIMENTS.md、VERSION_MAP.md。G 必须先进入 new 实际检出的平台基线，确保子工作树内的 experiment.py 也认识 platform；只修改外层启动脚本不够。
2. 用现有隔离临时 Git 仓库测试验证新增映射、new/start/finish/verify，以及旧三条线的行为。此项只用 CPU。
3. 以承接审查提交 1893f52 的 G 为实际实验基线，创建唯一实验 ID，建议 platform-vllm-001，分支为 codex/exp-platform-vllm-001。
4. descriptor 保存实际 base_commit=G；另记录 review_baseline=1893f52。不能把 G 伪装成 1893f52，也不能手填不合法的 v1 descriptor。
5. 源码、脚本和实验配置形成干净提交 A 后才 start；报告提交 B 引用 A；finish/verify 沿用现有管理器。

这是一项计划内的维护改动，不需要为了创建维护提交先伪造一个 platform 实验。新成果回流 feat/Platform，旧三条线的映射和历史记录不变。

### 3.2 环境锁

vLLM 使用独立 Python 环境，保留已有 F1 环境。锁文件至少包含：

- vLLM 版本、源码/安装包身份、实际模型类与 model runner 类。
- PyTorch 版本、CUDA build 版本、实际加载的 CUDA runtime、driver、PTXAS、CUPTI 及库路径。
- GPU UUID、SM89、逻辑 CUDA0、实际 context 身份；TP=1、PP=1。
- 原生 attention 后端的解析类和库身份、KV 实际 dtype、确定性相关配置。
- GPU_RA 候选提交、bridge/native/PTX 模块哈希、PTX pass、site map 与构建参数。
- worker 注入点的模块、符号、源码哈希及参数约定。

本次没有读取端点上的 vLLM 安装，不能捏造它的版本与依赖 SHA。上述环境值由准备阶段一次解析并冻结；平台路线、数据类型、范围和验收标准已经在本文确定，不根据结果改写。

模型固定为 TinyLlama/TinyLlama-1.1B-Chat-v1.0，revision：

    fe8a4ea1ffedaf415f4da2f062534de366a451e6

该 revision 来自本次查询的官方模型元数据。模型原配置/权重为 BF16，显式按 FP16 加载。配置文件、模型文件和运行时 FP16 选中存储分别记录身份。[R18]

### 3.3 首轮执行配置

固定原生 vLLM 模型实现、eager、TF32=0；关闭 CUDA Graph、推测解码、前缀缓存、异步调度、chunked prefill、LoRA 和权重 offload。一次仅提交一个请求，max_num_seqs=1；token 预算应足够容纳完整 32-token Prefill。

KV 使用与本轮模型匹配的 FP16，始终由 vLLM 原生管理。原生 attention 后端在准备阶段选定并锁定，不把切换后端当作失败后临时放宽数值条件的方法。配置应在 worker 初始化 CUDA/相关库之前生效；单请求和 eager 不能替代后续流与窗口检查。

不同 vLLM 版本的外部参数写法由锁定版本的 adapter 翻译，worker 回执记录解析后的实际值。当前官方文档支持 model_impl=vllm、eager 同时关闭 compile/graph，以及相关缓存/调度选项；正式实现仍以冻结版本为准。[R19]

### 3.4 固定后端配置

直接沿用审查提交的 configs/platform-v1/ptx.json：backend=eventlab，pages_per_block=4，blocks_per_bank=262144，max_events_per_batch=2000000000。将文件哈希、解析后的 backend options 与 EventLab 子树身份绑定到 plan/record；两次正式运行相同。本轮不安排后端参数扫描。[R22]

保留现有 TileOwner 的区间预算检查，包括 peak_events/peak_rounds 上限 100000；配置中的 2e9 与该区间峰值不是同一指标。初始化预算直接使用本次必要初始化产生的 observer/汇总，记录实际累计、峰值和墙钟，不另起全权重慢跑证明预算。

## 4. 权重来源、绑定与范围

### 4.1 完整存储与实际读集

选择 model.embed_tokens.weight 的完整底层存储。预期连续 FP16 形状为 [32000,2048]，行跨度 4096 B，有效字节 131072000 B，即 125 MiB，共 32000 个逻辑页。

运行时核验：

- embedding 与 lm_head 的底层区间不重叠。
- tensor storage_offset、根 allocation、有效区间、shape/stride、dtype 与实际指针一致。
- 所选根存储的 parameter/buffer 别名均已列出；选择按底层存储闭包提升。
- 当前绑定指向 CUDA0 对应 context，地址有效，generation 正确。
- padding 若改变实际有效区间或行映射，应返回具体布局缺口；不静默把布局假设替换成观测结果。

完整登记不要求正式推理遍历全部词表行。正式读集由真实 token 决定。逻辑页按 storage-relative offset 计算，不额外要求 cudaMalloc 的物理基址满足 4 KiB 对齐。

### 4.2 加载后来源语义

现有 Inventory 的 source_weight_bytes_v1 将身份绑定到 model_sha256、文件 offset 和有效字节。它不能直接把 BF16→FP16 的结果解释为原模型文件字节。[R08]

新增可选 origin 描述 loaded_weight_bytes_v1，最低字段：

| 字段 | 定义 |
|---|---|
| checkpoint_identity | 仓库、revision、文件/分片哈希组成的规范身份 |
| tensor_key | checkpoint 逻辑权重名 |
| checkpoint_dtype / runtime_dtype | 分别为来源与加载后 dtype |
| transform_id | 明确的 BF16→FP16 加载转换及实现身份 |
| runtime_content_sha256 | 初始化完成后所选连续 FP16 字节的哈希 |
| logical_key | 稳定根存储键；不含物理地址 |
| valid_bytes / layout | 有效字节、形状及字节 stride |

建议在 core::View/Inventory 增加可选 origin 分支：无该字段时，旧 storage_id、旧 inventory schema 和序列化逐字保持；新来源使用独立版本化身份分支和 inventory v2。区间、别名选择、32 KiB reservation 与 row_pages 算法继续复用。不要随便填 0 作为“原文件 offset”，也不要为了凑旧接口导出并重新加载另一份模型。

登记所有权重的元信息，用于发现别名；本轮仅为所选根绑定服务。对所选权重的内容读回在正式 epoch 外完成。

### 4.3 生命周期边界

模型加载、dtype 转换、初始化、vLLM dummy/profile run、校准及诊断读回均有显式模式，不能混入正式页统计。

正式 epoch 开启后，所选权重只读。出现移动、重分配、写入或未登记转换副本时，拒绝继续使用旧 generation。相同地址再次分配不等于同一存储。正式 selected read 缺少有效 epoch/consumer 许可时拒绝，不能沿用 bootstrap 的原生放行模式。

## 5. PTX 能力与成对构建

### 5.1 新内核合同

能力 ID：vllm.embedding_f16_i64_serial_tile.v1。

| 对象 | 固定要求 |
|---|---|
| source | 连续、只读 F16，二维 [V,D]，行跨度 2D |
| indices | 真实 GPU I64 连续索引；索引值在 [0,V) |
| destination | 连续 F16 [N,D]，不与 source/indices 重叠 |
| tile | 一个 token occurrence 的至多 32 个元素；不跨逻辑页 |
| launch | grid=(1,1,1)，block=(32,1,1)，shared=0，框架当前 stream |
| source load | 每个有效 lane 恰好一次 2B 读取；无效 lane 不读源 |
| output | FP16 原始位模式复制，无浮点归约和转换 |
| 并发 | 一次只有一个目标 tile 在途，完成后才推进下一 tile |

内核接收原始权重基址、GPU 索引数组、输出地址及 tile 的 occurrence/列/有效 lane。**GPU 自己读取 indices[t] 并计算源地址**，不能由 Host 预先计算整行地址后让 GPU 只做无索引复制。

### 5.2 识别规则与门控复用

ptx/tile_site.py 的旧 source_load 只认识 half→float getrows、u32 索引和 f32 输出；compile_cuda/rewrite_ptx 只接受四类 ggml TU。[R05]

本轮把 READY-only 门控生成提取为共用逻辑，新增上述能力的 source-role selector：

- 确认 source、indices、destination 参数角色及数据流。
- 确认 I64 索引读取、由索引形成的权重地址、唯一 2B 权重 load、独立 F16 输出 store。
- 识别所有可能执行所选源读取的站点；不能只选择一个恰好命中的站点。
- 产物不满足合同，编译/plan 阶段返回具体不支持原因，不通过改文件名或 mangled 名字伪装成 getrows。

保留旧 unit/site 编码与 selector 语义。新能力产生自己的 site map；它不得宣称所有 F16 内核已经通用支持。

### 5.3 构建与加载

独立子工程构建：

- libgpu_ra_cuda_bridge.so；
- libgpu_ra_vllm_embed_native.so；
- libgpu_ra_vllm_embed_ptx.so。

kernel 两模块来自同一份编译器前端 PTX：native 直接编译原 PTX，PTX 变体应用门控后再编译、打包。复用现有 compile_cuda 的阶段性构建逻辑，但由显式能力描述选择新模块。

保存源码、原 PTX、改写 PTX、站点映射、编译命令、PTXAS、最终模块哈希及差异。native 不能是插桩模块把 root/gate 设为 null。桥接库每进程只加载所需的一个 kernel 变体，避免同名符号和设备全局变量混淆。

首轮优先采用已有 CUDA runtime object/.so 路线；无需额外实现任意 cubin 的反编译或通用 Driver JIT 替换器。worker 回执必须证明实际已加载的模块、入口和传给 launch 的函数身份与 plan 匹配。

新子工程不链接 libtorch C++ ABI、llama 或 ggml。可以继续使用固定 vendor 中的 JSON/hash 源码，并登记其身份；不要求为构建 vLLM adapter 重编全部 llama.cpp。保持现有 Host-only 工程定位。[R16]

## 6. CUDA bridge 与线程合同

### 6.1 TileOwner 的改动

将当前直接调用 gpu_ra_set_target_tile 的位置替换为显式 DeviceBindingOps，至少包含 device/context 身份、module 实例及 bind/unbind 回调。旧 llama adapter 提供原 setter 的包装；vLLM 提供新模块的包装。

服务线程使用 worker 传入并验证的 device/context，不隐含创建不同的 CUDA context。当前只支持一个逻辑 CUDA0，但仍核验其实际 UUID/context。

模块生命周期至少覆盖请求收尾、GPU 消费完成、服务线程结束、gate 解绑和 event/gate 释放。最后才卸载模块。abort 先发布终止状态唤醒 GPU；异常清理不得等待一个永远无法释放的 kernel。

### 6.2 拟新增薄 ABI

新增 ABI 独立于 platform_c.v1。函数名称在实现提交中固定；下表定义其必需语义：

| 操作 | 输入和责任 | 返回/拒绝 |
|---|---|---|
| open | 模式 native-audit/native-calibrate/ptx、device/context、成对模块与计划身份 | 原生审计/校准允许未冻结计划且不创建目标时钟；PTX 目标模式要求匹配成本表和 READY 计划；错误配置不发射 kernel |
| bind_storage | origin、storage_id、base、valid_bytes、logical、generation | 校验并保存可信范围 |
| initialize | 解析 backend 配置、准备目标 origin | native 不创建媒体后端；ptx 只创建一个 TileOwner |
| begin_epoch | epoch=1/2、phase、request/step 身份 | 重置页就绪，不清零媒体状态与时钟 |
| consume_window | 已冻结 boundary、实际窗口闭合证明 | 只消费适用成本；不接受本次墙钟充当成本 |
| embedding | source/indices/output、shape/stride、stream、consumer、计划身份 | 在 C++ 内完成全部 tile 循环；输出仍是模型输出 Tensor |
| end_epoch | 实际 step 完成、无在途 consumer | 在 owner 线程结束 epoch 并读取统计快照；由前后快照形成阶段计数/时间差 |
| profile_begin_window / profile_end_window | native-calibrate 模式、窗口身份、实际同步闭合 | 非 tile 窗口由 worker 标记，tile 窗口由 C++ 循环内部标记；返回原生活动回执 |
| profile_finish_request / profile_reduce | 一次请求的窗口与 witness；一次预热及三次正式样本 | 复用公共 acquire_profile/reducer，输出原有 frozen_compute.v1，不另写 Python 中位数算法 |
| finish/read_result | 完成全部成本与必要依赖 | 独立目标时间、墙钟和证据摘要 |
| abort/close | 唤醒、同步、收尾、解绑 | 失败仍保留原因与合法前缀诊断 |

所有 descriptor 有 abi_version/struct_size；返回值沿用现有错误类别 2–9，必要的新错误码作为版本化扩展。异步服务线程错误不能跨 C ABI 抛异常，应锁存后由下一 API/finish 返回。

会话生命周期由 worker 的受控调用线程发起；TileOwner::call 把后端/时钟工作串行交给既有 owner。CUPTI collector 的 begin/end 在其创建线程。服务线程不回调 Python，也不持有 Python GIL。Python 在 embedding 调用期间持有三类 Tensor 强引用，传实际当前 stream，并在同步完成前不复用输出或销毁绑定。

当前 TileOwner 没有中途结果 API；新增 snapshot 包装在 owner 线程调用现有 TargetClock::result(false)，不修改时钟递推或正式事件。阶段差值只在该 C++ 结果层计算，最终与 EPOCH_BEGIN/EPOCH_END 和 COMPUTE_CONSUMED 记录核对；不在 Python 中另造目标时钟。校准时由 adapter 驱动四次真实请求，公共 acquire_profile 的 sample 回调消费对应原生活动回执，复用既有采样数量、witness、身份及中位数检查。

### 6.3 不在本轮顺手修复的接口缺口

真实冻结表的 reducer 不保存 tile 布尔字段，而 Host PageSession 路径通过该字段分类。现有 llama PTX 直接构造 CostRow，因而不受该接线差异影响。[R06][R09][R10]

本轮 bridge 根据已验证 tile-plan 的 boundary 集合构造 CostRow.tile；混合 window/tile 行须逐项匹配顺序与路径，重复、漏项、错误归类在发射前拒绝。保持 frozen_compute.v1 及既有 reducer 不变；不让 Python随意给 profile 追加 tile=true，也不为本轮扩大 Host PageSession 设备接线范围。

## 7. 真实 worker 接入与范围审计

### 7.1 注入位置

通过锁定版本支持的 worker 扩展/子类接入。扩展能力只是注入手段；模型加载完成、输入准备、模型 forward、embedding、采样位置 logits、KV 导出和 step 完成的实际符号及源码哈希必须列入 binding manifest。

阶段标记基于调度器交给 worker 的实际请求 ID、已计算 token 数、当前 token 数及输入位置；不能只在 LLM.generate 外围人为标记 Prefill/Decode。正式两步中，第二步必须消费第一步实际产生的 y0。CPU 计划中来自原生参考的 y0 只用于预期核对，不能替换受控模型的采样结果。

首轮具体接入点为选中 layer 的 quant_method.embedding(layer, input_ids)，保留其真实 weight Parameter 和输出 Tensor 流向。当前公开 TP=1 实现在 VocabParallelEmbedding.forward 内先执行 input_.long() 再调用该方法。因此 I64 合同指转换后的真实 GPU Tensor；worker 的上游 input_ids 缓冲本身可以是 I32。binding manifest 分别登记原始缓冲与 bridge 实参的 dtype、指针与派生关系。保留原生转换，将它计入 embedding 前 prefix 窗口一次，stock/native-tiled/PTX-tiled 保持同一语义。[R20][R21]

仅包装该 layer 的 method 实例或代理，不全局替换同类所有层。若冻结版本没有该转换，adapter 必须显式声明并在 native/PTX 配对路径各执行一次 I32→I64 规范化，将实际成本列入 prefix；不能把 I32 指针强转为 I64，也不能让转换成本漏计。已有 I64 输入无需新增转换 kernel。

其他 embedding/未选权重正常分派。调用者必须仍是原生 vLLM 模型路径，不用孤立 Linear/embedding fixture 代替完整模型请求。

### 7.2 三层独立证据

1. 冻结代码/分派清单：模块、入口、参数角色、别名和允许路径。
2. 原生 passthrough 审计：记录本输入实际消费者、底层区间和 kernel，不依赖 PTX 命中。
3. 受控对账：父 consumer 到各 tile/subdispatch，再到模块、站点、源地址验证、页依赖和完成。

原样 vLLM 的自然 kernel 序列与受控 tile 序列可以不同；使用“父 embedding consumer→子 tile”映射，不要求它们的原始 launch 数字面相等。

### 7.3 封闭检查域与负例

完整性状态为 COMPLETE_FOR_EXECUTED_SCOPE，限定于冻结 worker/模型实现/模块/配置/输入及两个阶段。一次原生 trace 本身不能证明所有未来 vLLM 配置都受控。

准入检查覆盖本轮允许的读取入口和 Tensor 别名传播；对参数、view、generation 与选中根区间做校验。没有经过该检查域的不透明外部裸指针路径，列为具体缺口；不能宣称 Python dispatcher 能拦截任意 CUDA 访问。

具体落点是在真实 worker 的模型执行线程作用域安装 selected-storage dispatch guard，可复用现有 F1 的 TorchDispatchMode 思路。stock 审计采用 passthrough 记录；controlled 模式中，涉及选中存储的数据读取须有当前 consumer 许可，否则在 ATen 调用转发前拒绝。view 等元信息操作追踪别名，转换/复制则作为真实读取检查。独立 bridge 的原始 CUDA launch 由自身绑定与票据验证覆盖。只在 embedding wrapper 内检查参数，不能单独满足“另一路 F.embedding(alias) 被拒绝”的验收。

负例包括：保持可信选中范围但移除消费者许可；合法别名读取；指针仍指向选中存储却伪配其他 storage_id；错误 generation；计划索引与真实 GPU 索引不符；以及未选权重的正常分派对照。

Host 可判定的缺口在 launch 前拒绝，并记录“该消费者未发射”。设备索引/地址错误则允许 kernel 已发射，但必须在选中 source load 前故障；故障 tile 的实际 source-load 计数为 0。C09 将错误注入第一个 tile，从而可额外断言该负例整个 consumer 的源读取为 0。二者不可混淆。

READY 快速路径也执行当前 tile/地址/身份检查。页 READ 计数不能替代全部 tile/load 覆盖证据。

## 8. 固定工作负载与独立预期

本轮使用 raw token prompt，直接提交以下 32 个合法 ID，不添加 BOS、chat template 或二次分词：

    [100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,
     100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115]

这是一份机制验收输入，不承担文本质量评测。贪心采样；生成恰好两个 token；禁用 EOS/stop 导致的提前结束。若外部接口的 max/min token 参数与版本有关，由 adapter 显式翻译并保存实际 SamplingParams。

| 项目 | Prefill epoch 1 | Decode epoch 2 | 合计 |
|---|---:|---:|---:|
| 实际输入 token 数 | 32 | 1，必须等于 y0 | 33 |
| 逻辑冷页父请求 | 16 | 1 | 17 |
| tile 数 | 2048 | 64 | 2112 |
| 有效 source 元素读取数 | 65536 | 2048 | 67584 |
| READY 复用 tile | 2032 | 63 | 2095 |
| 有效 KV 逻辑位置 | 0–31 | 新增 32 | 33 个位置 |

每个 token 的页号等于其 storage-relative 行号；实际全局地址还需加 inventory 的逻辑基址。每阶段重置 READY，所以 Decode 即使重复 Prefill 的 token，也产生一个冷页父请求。每个重复 token 仍执行 64 个 tile。

上述均是可独立计算的预期，不从 PTX 日志反推。冷页父请求不等同于 NAND 子事件；初始化 WRITE、预热、校准和诊断读回不计入。

## 9. 时钟与成本的完整定义

### 9.1 复用现有递推

令 T 是当前目标绝对时刻，第 i 个 tile 的冻结原生成本为 C_i：

1. 消费此前已闭合的范围外窗口，冻结 A_i=T，建立 active tile；不提交媒体读。
2. 发射真实 PTX kernel，设备 source load 触发冷页请求后，才以 A_i 向 EventLab 提交。
3. EventLab 完成于 R_i，要求 R_i≥A_i 且后端 frontier=R_i；冷页等待 W_i=R_i−A_i。
4. 发布 READY，GPU 完成、同步和载入计数验证成功后，消费 C_i；冷页 T=R_i+C_i，复用页 T=T+C_i。消费成本时，由现有 TargetClock 回调同步将后端推进至新 T，成功后才允许下一 tile；done 后不得额外推进一次计算。

总目标时间：

    elapsed_ps = sum(tile_cost_ps) + sum(other_window_cost_ps) + sum(exposed_media_wait_ps)

沿用 prefix_folded_to_tile_entry_v1：tile 内首次源读取之前的工作折叠在 C_i 中；A_i 是定义的入口时间。C_i 是原生 GPU 活动成本，包含实际内存访问和输出写入，不能改称纯 ALU 时间。

Host hold、轮询、日志、CUPTI flush 和 bridge 调用耗时不推进目标时钟。READY-only 不叠加设备 deadline，也不再 sleep 一遍仿真时延。各正式运行从相同初始化状态开始；epoch 间延续同一后端和绝对时钟。

### 9.2 窗口边界

以真实 worker step 定义 prefix、selected embedding tiles、后续模型计算、GPU sampling、tail。GPU sampling 如实际在 GPU 上执行则纳入对应窗口；CPU 分词/排队/调度/返回单列墙钟。结果名称为“指定 vLLM 受控分段配置下的 GPU＋介质目标时间”。

每项模型 GPU 活动恰好归属一个窗口。父 embedding 窗口不再重复计入；非 tile 窗口内部并发使用已有 CUPTI 活动区间并集，不直接累加各 kernel duration。跨窗口活动必须由真实同步/依赖闭合。

logits/KV 的诊断拷贝、input witness 读回和调试计数器标记为诊断活动，独立于目标成本。必要的观测同步在配对参考中保持一致；记录其开销，不将其混为模型计算。

### 9.3 校准与活动审计

调用既有 profiling::acquire_profile：1 次 collector-off 预热、3 次正式采样；按相同 boundary 取整数 duration 中位数。提交完整 numerics witness 与分派 witness，复用 reducer 已有的自一致性检查。无需新增稳定性实验阶段。[R09]

现有 ActivityWindow 只导出 counts、union 和基于 kernel 名称的 path hash；这不足以单独证明模块身份、stream 或活动无重叠。[R11]

本轮补一个有界的审计输出：在三次正式采样中的一次记录关联窗口的 correlation、device/context、stream、kernel name、grid/block 和 start/end；bridge 另保存 module/function 身份及真实 launch/sync 结果。仅为本次代表请求保留这些记录；不扩大为永久全量 CUPTI 数据仓库。既有 path hash 和 union 定义保持兼容。

collector.end_after_framework_sync 不替框架执行同步。新 adapter 必须先完成所声明的同步，再关闭采集窗口。

### 9.4 时间有效性

有效目标时间要求：成本身份匹配、全部行恰好消费一次、无未归属活动、所有必需依赖闭合、请求完成时间正确、结果与回放一致。

未满足时 target_valid=false，目标值为 null，并附具体原因；实际墙钟、已成立的 PTX/范围/数值结果仍保留。不得给未建立的目标值填 0，也不得把合法前缀时间冒充完整请求结果。

## 10. 数值、完成约束与回放

### 10.1 三个参考角色

| 模式 | 作用 |
|---|---|
| stock vLLM audit | 正常模型语义、父消费者及完整输出参考 |
| native-tiled | 同分块、同同步、未插桩内核；直接数值参考和成本来源 |
| PTX-tiled | 真实页门控与 EventLab 依赖 |

embedding F16 输出与独立按 token gather 的参考逐字节一致。正式受控结果与匹配 native-tiled 的完整 logits、有效 K/V 逐字节一致，token 相同只是附加检查。stock 与 native-tiled 的语义对照也保留；若出现差异，单独定位替换/调度的影响，不把它混入 PTX 归因。

每阶段保存实际采样位置完整有效词表 logits，明确是否为采样变换前/后及相关变换；两模式相同。KV 按逻辑 token 位置、layer、K/V、head 与维度导出实际已写字节，不含物理 block padding、无关槽和未初始化空间。

TinyLlama 的 head 数和维度可从锁定配置计算，但 exporter 以实际 attention 后端布局解码。逐字节对照比较同一 dtype 的规范顺序，不要求两次请求有相同物理 KV block 地址。

若原生校准 witness 自身不稳定，沿用 NATIVE_BASELINE_UNSTABLE 的明确分类；先定位参考条件，不自动指责 PTX，也不在失败后临时放宽阈值。

### 10.2 完成约束

本轮复用 TileOwner 已支持的 hold=0 与 hold=20000000 ns，延迟每个正式冷页完成后的 READY 发布；不新增任意 hold 或选择性 hold 接口。此输入下预期 17 次 hold，同 epoch READY 复用不追加 hold。

验证同一 tile 的 device trigger→EventLab completion→READY publish→GPU completion，hold 期间已有发射的完成 event 至少获得有效 NotReady 证据，释放后所有完成 event 成功。错误或不足的 probe 证据按实际能力项报告。

固定同一成本表，base/hold 的目标结果、请求/完成/依赖语义摘要相同。墙钟及观察到的 hold 时长独立报告，不要求总墙钟差精确等于 340 ms。

### 10.3 事件语义与回放

保持：

- gpu_ra.trace.v1
- platform_target_events_v2
- gpu_ra.platform_v2.1
- ptx_serial_tile_target_v1

继续使用当前 16 个事件：

    INITIALIZATION, EPOCH_BEGIN, CONSUMER_ADMITTED, TILE_ARMED,
    TILE_LAUNCHED, PTX_PAGE_TRIGGERED, READ_SUBMITTED, READ_COMPLETED,
    READY_PUBLISHED, READY_DEPENDENCY, TILE_GPU_COMPLETED,
    COMPUTE_CONSUMED, TILE_COMPLETED, CONSUMER_COMPLETED, EPOCH_END, RUN_END

framework、origin、module pair、capability、plan 和 profile 身份放 header 的执行身份中；worker/stream/物理地址/诊断墙钟放 adapter audit，以 epoch/consumer/tile/ticket/site 关联。不要往规范事件随意加字段，也不要将物理地址或 hold 耗时加入目标语义 hash。现有回放器逐字段比较重建事件。[R04]

公共 replay 重新运行 EventLab 与 TargetClock，检查完成 tick、事件、hash 和终态；不为 vLLM 新造一套时间求和脚本。

base 和 hold 正式运行均可直接产生 record，兼任 result 摘要；不为证明 result/record 重复相同模型运行。损坏记录只在派生副本中测试：一类检测容器/hash 错配，一类使用合法容器测试缺少完成等语义错误。原记录和历史 seals 不修改。

## 11. 统一入口与命令规格

### 11.1 必须增加的路由

当前入口读取 case/plan 后仅按 method/clock 选择 scoped-native/scoped-target；还会无条件设置 GGML 路径。新 case 即使写 framework=vllm，也不能直接正确执行。[R07]

新增注册描述至少包含 framework、launcher.executable、launcher.argv_prefix、允许命令、环境差异、产品清单及能力 ID。vLLM 的 launcher 是独立环境的 Python 和固定 CLI；不能只把 python 路径当成完整 adapter。

case/plan 的 framework 是正式路由依据，显式 --framework 与其冲突时拒绝。未指定 framework 的旧调用维持 llama 行为；公共 trace replay 继续走 Host replay。vLLM 路由不注入 GGML_BACKEND_PATH，也不修改当前进程的 F1 环境。

### 11.2 拟议命令

以下为完成 VLLM-S0/S1 后新增的接口规格，**当前提交尚不能直接执行**。正式路径由端点 manifest 替换：

    gpu-ra inventory --framework vllm --case CASE --output INVENTORY
    gpu-ra native-audit --framework vllm --case CASE --reference stock --output STOCK
    gpu-ra native-audit --framework vllm --case CASE --reference native-tiled --output AUDIT
    gpu-ra plan --framework vllm --case CASE --audit AUDIT --output PLAN_PENDING
    gpu-ra calibrate --framework vllm --plan PLAN_PENDING --output PROFILE
    gpu-ra plan --framework vllm --case CASE --audit AUDIT --compute-table PROFILE --output PLAN_READY
    gpu-ra run-plan --framework vllm --plan PLAN_READY --mode record --host-hold-ns 0 --output BASE
    gpu-ra run-plan --framework vllm --plan PLAN_READY --mode record --host-hold-ns 20000000 --output HOLD
    gpu-ra replay --trace BASE_TRACE
    gpu-ra replay --trace HOLD_TRACE

新计划 schema 为 gpu_ra.vllm_target_plan.v1，不伪装成 llama target_model_plan。计划状态继续采用 NEEDS_CALIBRATION、READY、CAPABILITY_GAP、INVALID_CONFIGURATION；有错误成本表时明确拒绝，不自动换表或忽略。

计划至少绑定：case/environment/model/inventory/capability/module-pair/audit/tile-plan/profile 身份，精确窗口序列、两阶段 token 关联与 required consumers。物理指针只存在运行绑定，不进入跨运行语义身份。数值、字节、tick、地址等 uint64 在公共规范 JSON 中使用十进制字符串，由公共 canonical/hash 实现规范化。

## 12. 阶段、用例与预期产物

| 阶段 | 固定工作 | 完成标志 |
|---|---|---|
| VLLM-S0 | platform 治理映射、环境锁、framework 路由、origin/能力格式 | C01；静态/CPU部分 C02；无模型慢跑 |
| VLLM-S1 | 成对内核、独立 bridge、TileOwner 绑定注入、短 fixture | C03/C04；真实 source load 及 READY 闭环成立 |
| VLLM-S2 | 实际 worker 模型、存储和消费者审计；native 计划与校准 | C02/C05/C06；READY 计划及本机成本表 |
| VLLM-S3 | base/hold 两次正式请求、数值和范围对账、负例 | C07/C08/C09 |
| VLLM-S4 | 公共回放、损坏副本、按影响旧路径回归 | C10/C11 |
| VLLM-S5 | 报告、能力状态、报告提交、verify与路线图回填 | C12 |

S1 的短 fixture 为两行 FP16、I64 索引 [0,0,1]、F16 输出。每次受控执行预期 192 tiles、2 个冷页父读、6144 次有效源读取、190 次 READY 复用。C04 内部先运行新 native 模块，沿现有短探针方法获得该 fixture 自己的适用成本表，再执行 PTX/hold。不能借用旧 I32/F32 fixture 的成本，也不能等待 C06 的 TinyLlama 成本表；短 fixture 自己的预热和采样单独计数。

依赖只限制相关能力：未建立成本表时不执行正式目标计时，但已成立的设备 fixture 和范围证据可保留；数值不稳不抹掉已完成的设备协议定位；不能把失败阶段宣称全部完成。

12 项用例的详细 checks、依赖、失败影响与证据在配套 JSON 中。该 JSON 是新 runner 的拟议输入，不能直接追加到断言 29 条的旧 verify-platform.ps1。

## 13. 运行量与证据预算

首轮正常情况下，主模型请求预算为 8 次：

| 目的 | 请求数 |
|---|---:|
| stock native-audit | 1 |
| native-tiled audit | 1 |
| collector-off 预热＋正式三次采样 | 4 |
| base record | 1 |
| held record | 1 |

inventory 的模型加载及 vLLM 自身 bootstrap 单独记录；短 GPU fixture、旧受影响 fixture 与必要缺陷复验不混入上述主请求计数。这是预算，不是不得修复重跑的硬上限。没有新风险时不增加同义重复运行。

主校准 2112 tiles/请求，合计 8448 次 tile 执行；正式 CUPTI tile 窗口 6336 个，另加范围外窗口。仅一次正式样本保留有界活动明细。

完整选中存储初始化为 32000 个页写，正式请求为 17 个冷页父读。初始化与后端事件预算用既有 BudgetLog/observer 实测累计与峰值；不把“页数×任意常数”当成内部事件事实，不用全权重推理读来估算。

长期保留：源码/配置身份、模型来源、完整必需数值输出、计划、成本表、能力/覆盖报告、base/held 可回放记录及清单。较大的预算明细与 CUPTI 原始记录按现有保留流程处理；清理需要另行按 AGENTS 规则得到用户批准，不因计划执行自动授权删除。

## 14. 按改动选择回归

| 实际变化 | 本轮检查 |
|---|---|
| framework 路由、platform 版本映射 | CPU 路由与隔离 workflow 用例 |
| 新 origin/布局描述 | CPU 别名、内容转换身份、旧 storage_id/序列化兼容 |
| TileOwner binder 或共享门控 emitter | 旧两页 [0,0,1] tile fixture 的 native/PTX/hold，以及一个受影响错误索引/缺触页负例 |
| 时钟/正式证据算法保持不变 | 既有 CPU 合同和一份有效 tile/region 记录回放，加新 vLLM 正例 |
| Host C ABI、RegionSession、F1 helper 及二进制依赖未变 | 直接引用历史 F1 证据 |
| F1 实际运行依赖重建/改变 | 一项适用的小型 F1 smoke 或受影响能力回归 |
| 新内核和 worker 调度 | 本轮 TinyLlama 主用例与短负例 |

旧 runner 的 prior_receipts 要求同候选提交，不能直接把旧 F1 回执塞进去后删除身份检查。新 runner 用 evidence_reuse 条目记录原执行/报告身份、保留状态、当前组件匹配情况与复用理由；新运行只对实际变化补验。[R14]

不修改历史 candidate commit、成本表、manifest 或 seals。不默认重跑旧 P0–P4、所有模型、Windows 或第二张卡。

## 15. 结果状态与交付清单

最终至少输出：

- framework_entry：真实统一入口/worker 请求是否完成。
- ptx_access：模块、站点、实际 load 和完成约束证据。
- scope_coverage：声明范围、预期/实际消费者、缺口及每阶段页集合。
- numerics：stock/native-tiled/PTX 的各自比较关系和完整差异。
- target_clock：valid、适用配置、冻结计算、暴露等待、阶段/总目标时间。
- wall_clock：加载、初始化、校准、正式执行、hold及诊断耗时。
- replay：各正式记录的独立回放判定。
- regression：新跑或引用的证据及其适用理由。
- source_and_receipts：运行 A、报告 B、配置/模块/成本/记录身份与保留状态。

正式完成要求：真实请求、真实 PTX、声明范围完整、数值配对、目标时钟和公共回放均满足本 profile。时钟未建立时可交付明确的阶段成果；不把目标值清空后仍写“全部交付完成”。

实施后源码变更在前述新位置与有限公共接口；报告、case verdict、consumer coverage、module pair、环境锁和有效 plan/profile 引用回填 roadmap。新用例编号不复用历史 PLAT-P0–P4。交付前 finish/verify 显示报告已提交；本文件本身不表示这些实验已经执行。

## 16. 固定源码与公开资料

以下 R01–R17 均指向本次核查的固定提交，便于区分实际已有实现与本文拟新增接口。

- [R01 分支提交](https://github.com/ZeePgm/GPU_RA/commit/1893f524117f30946624160ddb691db5f0d6fe61)；[与 e81898e 的关系](https://github.com/ZeePgm/GPU_RA/compare/e81898e5b76c5f183e6d309c3af8cea8fa599a5e...1893f524117f30946624160ddb691db5f0d6fe61)。
- [R02 现行 Linux 勘误报告](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/reports/v1-platform-v2-linux-001/linux-v2-erratum-1.md)；[勘误清单](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/tests/platform/cases-v2-erratum-1.json)。
- [R03 TileOwner](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ptx/tile_owner.cpp)；[TileGate](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ptx/tile_gate.hpp)。
- [R04 TargetClock](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/core/target_clock.cpp)；[Evidence](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/core/evidence.cpp)；[Replay](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/core/replay.cpp)。
- [R05 PTX selector/gate](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/ptx/tile_site.py)；[编译链](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/ptx/compile_cuda.py)；[四 TU pass](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/ptx/rewrite_ptx.py)。
- [R06 Host C ABI](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/include/gpu_ra/platform_c.h)；[实现](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ffi/platform_c.cpp)；[PageSession](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ffi/page_session.hpp)。
- [R07 统一入口](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/scripts/gpu-ra.ps1)；[adapter 注册](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/scripts/configure.ps1)。
- [R08 Storage/Inventory](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/core/storage.cpp)。
- [R09 冻结计算表引擎](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/profiling/calibration.cpp)。
- [R10 现有受控模型计划与成本映射](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/matrix/scoped_model.cpp)。
- [R11 CUPTI 采集器](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/profiling/activity.cpp)。
- [R12 实验管理器](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/reproduction/experiment.py)；[AGENTS](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/AGENTS.md)。
- [R13 现有 llama 串行接口](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ptx/serial_getrows.hpp)；[调度实现](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ptx/serial_getrows.cuh)。
- [R14 现有验收 runner](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/scripts/verify-platform.ps1)。
- [R15 F1](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/adapters/torch/linear.py)；[CPU Host fixture](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/tests/platform/host_contract.py)。
- [R16 根构建](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/CMakeLists.txt)；[Host-only 构建](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/host/CMakeLists.txt)。
- [R17 llama inventory](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/adapters/llama/inventory.cpp)；[dispatch](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/adapters/llama/dispatch.cpp)。
- [R18 TinyLlama 官方元数据](https://huggingface.co/api/models/TinyLlama/TinyLlama-1.1B-Chat-v1.0)；[固定 revision 配置](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/blob/fe8a4ea1ffedaf415f4da2f062534de366a451e6/config.json)。
- [R19 vLLM 配置](https://docs.vllm.ai/en/stable/configuration/engine_args/)；[worker 扩展配置](https://docs.vllm.ai/en/stable/api/vllm/config/parallel/)。
- [R20 vLLM embedding](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/vocab_parallel_embedding/)；[PyTorch embedding 到 index_select 的实现](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Embedding.cpp)。
- [R21 vLLM 输入缓冲](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/input_batch.py)：当前 input_ids 为 I32，positions 为 I64；对应 embedding 的 .long() 转换见 R20。
- [R22 复用的 PTX 后端配置](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/configs/platform-v1/ptx.json)。

公开 vLLM/PyTorch 链接用于确认接入机制；正式实现的模块及符号以环境锁中的版本为准。
