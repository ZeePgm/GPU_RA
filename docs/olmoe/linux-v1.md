# GPU_RA：OLMoE Linux 收口实验方案 v1

日期：2026-12-03（北京时间）  
实验 ID：`platform-moe-001`  
配套清单：`GPU_RA_OLMoE_Linux_Acceptance_Cases_v1.json`  
状态：实施规格；本次编制仅核对源码与设计，新增 GPU 运行 0 次。

## 0. 本轮已经确定的选择

在 `biglittle2` 的 RTX 6000 Ada 48G 上，沿用已交付 vLLM 平台，运行 `allenai/OLMoE-1B-7B-0924` 的一个真实短请求。模型显式加载为 FP16，管理第 0 层一个真实路由命中的专家的 W2 输出投影前 8 行，共 16 KiB、4 个逻辑页。

接入方式固定为：原生 router、top-k、W13 与 SiLU 保留；第二次 W2 分成原生尾部、其他专家原生头部，以及选中专家的受控头部；受控结果写回实际中间张量，再由原生 `moe_sum` 归并，模型继续生成。

这不是待运行后再决定的多路线试探。本轮首选设计已经固定：利用原生 Triton 的 strides 和 `expert_id=-1` 提前返回来排除选中范围，新增一条单 warp 串行 CUDA 投影消费者；沿用既有 PTX 页协议、TileOwner、EventLab、目标时钟、CUPTI 和回放。

本轮交付四项能力：

1. 真实 MoE 路由驱动的受控矩阵读取。
2. 融合权重根存储上、明确子区间内的消费者完整检查。
3. 与本机匹配原生参考一致的完整模型输出及有效时间结果。
4. 可独立验证的范围、因果和公共回放证据。

范围限于 Linux、一个模型、一个层、一个专家、一个确定分块。Windows、量化、权重卸载、专家并行、完整模型 HBF 覆盖及原生并发 MoE 时钟均不属于本轮完成条件。该能力应称为“OLMoE 受控分块配置下的局部专家投影 PTX 接入”，不能称为 stock fused-MoE 全透明覆盖。

## 1. 依据、基线和证据状态

### 1.1 已有交付与可读源码分别记录

| 身份 | 本轮采用方式 |
|---|---|
| 用户已交付平台提交 `248476e` | 实施基线；前轮 VLLM-C01–C12、50/50 子项通过，来源为用户提供的交付报告 |
| 前轮执行提交 `05629f8`、报告提交 `ff16573` | 历史证据身份；保持原样，不改写为本轮提交 |
| 本次公开可读 `feat/Platform@1893f524117f30946624160ddb691db5f0d6fe61` | 用于核查公共范围、TileOwner、时钟、事件和工作流；不能当作已包含 vLLM 交付的实施起点 |
| vLLM `v0.11.2` 官方源码 | 已核对 OLMoE、未量化 FusedMoE、Triton W2 的实际参数与控制流 |

本次 GitHub 只读分支查询仍返回 `1893f52`，`248476e` 未能从公开端解析。这不否定用户的服务器／本地交付，也不要求退回旧实现。开工者在服务器本地确认完整提交身份，并把实际路径与本方案的模块角色对齐。[R01–R06]

### 1.2 分支和实验生命周期

- 集成线：`feat/Platform`。
- 工作分支：`codex/exp-platform-moe-001`。
- 用例编号：`MOE-C01` 至 `MOE-C10`；实施阶段用 `MOE-S0` 至 `MOE-S4`。旧 P1–P7、PLAT-P*、VLLM-C* 的语义保持不变。
- 本轮合回目标为 `feat/Platform`；不回流历史 V1/V2/V3 线。
- 从包含 `248476e` 的已交付基线派生，记录实际 40 位 SHA。若集成线已有后续改动，记录其差异及受影响组件，而非重新要求整个历史矩阵通过。

开工时执行的身份检查：

```bash
git rev-parse feat/Platform
git rev-parse '248476e^{commit}'
git merge-base --is-ancestor 248476e feat/Platform
```

前轮 r1 计划已经要求登记 `platform -> feat/Platform`。本轮优先使用交付版已有登记，先检查实际 `experiment.py --help`，不把公开旧版的 `v1` 映射改指平台线。公开旧版没有 `new --base`；不得把它写作现成功能。

在确认交付版具有 `platform` 条目后：

```bash
python reproduction/experiment.py new \
  --id platform-moe-001 --version platform \
  --title 'OLMoE 局部专家投影 PTX 接入' \
  --purpose '真实路由、确定子区间、目标时钟与公共回放的收口验证'
```

每次正式运行均经 `start` 登记，使用生成的 `launch.ps1` 直接执行，再 `finish`、提交报告和 `verify`。代码／判据先形成执行提交 A；报告提交 B 绑定真实 A。失败、中断和修复后的新 RUN 分开保存。最终文件完整性核验与科学能力判定分别报告。计划编制不执行这些命令，也不授权删除原始证据。

## 2. 固定模型和运行配置

### 2.1 模型

模型固定为 `allenai/OLMoE-1B-7B-0924`。在首次下载或使用已有缓存时解析并冻结不可变 revision、配置 SHA256、权重索引和使用的 shard 身份；正式配置不保留可变 `main`。

官方配置为 16 层、隐藏维度 H=2048、专家中间维度 I=1024、64 专家、top-k=8、`renormalize=False`、词表 50304。checkpoint 为 BF16；本轮显式转为已有能力支持的 FP16。16 位参数约 12.89 GiB，KV 与工作区另计。只采用这一个版本，避免同时增加 Qwen 或第二个 OLMoE 版本。[R07–R08]

### 2.2 环境和引擎

| 字段 | 固定值或冻结规则 |
|---|---|
| 端点 | `biglittle2`，Linux，RTX 6000 Ada，SM89，单个获分配 GPU |
| CUDA / vLLM | 沿用交付环境的 CUDA 13.2 / vLLM 0.11.2 |
| PyTorch / Triton / driver | 从前轮实际环境记录并冻结，不猜测版本、不为本轮升级 |
| TP / PP / EP | TP=1，PP=1，不启用 EP |
| 权重 / KV | 权重 FP16；KV dtype=auto，并核实实际为 FP16 |
| 算术 | `NVIDIA_TF32_OVERRIDE=0`；沿用前轮已接受的新基线 |
| Attention | 固定 `FLASH_ATTN`，记录实际实现和模块身份；不能在执行中静默换后端 |
| 执行 | eager，`compilation_config.level=0`，关闭 CUDA Graph |
| 调度 | `max_num_seqs=1`，异步调度、chunked prefill、prefix caching 关闭 |
| 长度 | `max_model_len=64`，`max_num_batched_tokens=64` |
| KV 预算 | `kv_cache_memory_bytes=536870912`，即 512 MiB；记录实际分配和峰值 |
| 其他 | 不启用 LoRA、推测解码、量化、CPU offload、KV offload |
| bootstrap | 模型装载、JIT／配置预热不进入正式 epoch；正式 arm 后不许 native 回退读取选中范围 |

vLLM 0.11.2 已有 `kv_cache_memory_bytes`，非空时按该值限制 KV 分配，不用 `gpu_memory_utilization` 推算 KV 容量。[R09] 512 MiB 是本轮短请求的资源配置，不是平台支持模型容量的上限。48G 设备具有参数容量余量；实际可用显存、工作区及其他进程占用由开工快照记录，资源不足归为环境问题。

EventLab 直接继承前轮 `platform-vllm-001` 正式 base 记录使用的介质配置、几何、子树版本和参数，将原文件及 SHA256 绑定到本轮计划。检查选中逻辑地址在其容量内；不开展介质参数扫描，也不为 MoE 另外指定一组未经依据的延迟。文中的 `compute-profile` 指本机新采集的计算成本表，和继承的 `backend-profile` 分开命名、分别校验。

### 2.3 固定请求

通过真实 `LLM.generate` 提交 raw token prompt，不添加 BOS 或 chat template：

```text
[100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,
 100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115]
```

采样：`temperature=0`、`max_tokens=2`、`min_tokens=2`、`ignore_eos=True`、seed=0。以 worker／调度回执确认恰有一次 32-token Prefill，以及一次消费第一个生成 token 的单 token Decode。PAD、profiling token、排序 padding 不得计为实际模型消费。

### 2.4 专家选择是一次确定性审计，不是运行时凑命中

一次 stock 原生请求记录第 0 层完整 Prefill 路由。对 0..63 的每个 expert 统计真实 token 命中数，选择“正命中数最少、并列时 expert ID 最小”的 e，写入 `resolved-case.json`。这是低成本代表案例的确定性选样，不作统计代表性声明。

随后所有 native-partitioned、校准、base、hold 都使用同一个 e。真实 `topk_ids` 和系数不改变。正式 tile 计划由 native-partitioned 审计生成；它自己的 Decode 输入和路由作为配对参考。Stock 与分块算法若有舍入差异，不把 stock 的 Decode 序列硬塞给新的模型运行。

Prefill 保证至少一次自然命中。Decode 是否命中由真实路由决定：未命中即零 tile／零消费 READ，属于正确结果。无需搜索多个 prompt 来强求两个阶段都非零。

## 3. 存储、子区间和逻辑地址合同

### 3.1 实际权重身份

目标根：`model.layers.0.mlp.experts.w2_weight`。

在未量化、TP=1 条件下核实实际 GPU 张量：

```text
shape             = [64, 2048, 1024]
dtype             = FP16
element_strides   = [2097152, 1024, 1]
root_valid_bytes  = 268435456
selected          = W2[e, 0:8, 0:1024]
root_byte_offset  = e * 4194304
range_bytes       = 16384
```

地址先由实际 storage offset／strides 推导，再与上述适用条件比较。未知 packing、量化、副本或尺寸不属于此能力，不按名字强行套入公式。

### 3.2 新增 `storage_subrange_v1`，保留旧 root 闭包

已有按张量或别名选择整个 root 的语义继续有效。本轮新增显式子区间选择类型，不改变旧 `ALIAS_STORAGE_CLOSURE` 判据。

范围描述包含：`root_storage_id`、根来源及有效字节、`generation`、`root_byte_offset`、`range_bytes`、`managed_range_id`、projection/expert/row interval、根逻辑基址、选中内容身份。

`managed_range_id` 是带父根关系的服务范围身份，不是新的独立模型参数。任何 view 与该区间的交集都属于检查域；只选择一个 view 名称不能隐藏其他别名消费者。

实际绑定：

```text
physical_range_base = actual_root_base + root_byte_offset
logical_range_base  = declared_root_logical_base + root_byte_offset
root_page           = root_byte_offset / 4096 + range_page
range_page          = 0..3
```

要求 `declared_root_logical_base % 4096 == 0` 且 `logical_range_base % 4096 == 0`。逻辑根的稳定 reservation 只是在 inventory 地址空间中保留真实尺寸，不触发 EventLab 对整根初始化；介质只服务被选的 4 页。逻辑页是 HBF 地址空间中的页，不要求 PyTorch 的物理 GPU 指针恰好 4 KiB 对齐。

本轮只有一个管理根，在新 session 的声明地址空间中固定 `declared_root_logical_base=0`，因此 selected 逻辑起点为 `e*4194304`。其他模型根仍登记来源和别名，不为它们初始化介质。校验该范围处于继承的 backend 容量内。

### 3.3 TileOwner 只初始化选中范围

公开 `TileOwner::initialize()` 会按传入的 `bytes` 调用 `reserve_layout`。因此 owner 的服务绑定必须是选中起点、16384 字节、选中逻辑起点，不能把整个 256 MiB 根传入后仍宣称只初始化 4 页。[R10]

每个全新正式 session 初始化 4 个页 WRITE，结束后的 backend frontier 是目标时钟 origin。初始化单列统计，不计入推理消费 READ 和推理目标时间。epoch 之间保持同一个 EventLab 实例和绝对时钟，不重新写入权重。

在正式 arm 前验证选中 FP16 内容与冻结来源一致。模型、根、view、派生副本和加载转换关系进入 inventory；正式 epoch 内权重只读。移动、重分配、内容变化或 generation 失效均使绑定失效。

## 4. 实际 MoE 接入：固定第二次 W2 的分拆

### 4.1 已核对的原生调用链

vLLM 0.11.2 的 `OlmoeMoE.forward` 计算真实 router logits；`UnquantizedFusedMoEMethod.forward_cuda` 的 `layer.select_experts` 产生真实 top-k；普通 CUDA 路径进入 `fused_experts`。[R04–R06]

固定采用该版本 `fused_experts_impl` 的未量化执行路径。目标层的 adapter 在这条函数等价实现中加入唯一 W2 hook，其他层继续原生。若安装环境实际使用模块化 `TritonExperts.apply`，必须显式把目标层绑定到本方案的受控路径并记录该变化；不能同时静默放行两个入口。

能力适用条件还包括：`activation=silu`、`apply_router_weight_on_input=False`、`renormalize=False`、无 W2 bias、无 expert_map／EP 重映射、全部量化开关关闭。真实 top-k 系数核实为 FP32，索引 dtype 和布局按实际冻结。条件不符时在分派前报具体不支持条件，不能强制修改模型路由来迁就消费者。

```text
真实 router / top-k
W13 原生计算          -> cache1 [M,8,2048]
原生 silu_and_mul     -> cache2 [M*8,1024]
W2 分拆              -> cache3 [M,8,2048]
原生 moe_sum         -> [M,2048]
后续模型、logits、采样
```

W13 与 cache3 复用部分工作区，但 cache2 为独立张量。hook 在激活已完成、cache2 有效之后，`moe_sum` 之前。[R06]

### 4.2 原生调用 A：全部专家尾部

以原生第二次 W2 的其余参数调用：

```python
B_body = w2[:, 8:, :]                 # [64,2040,1024], 保留根的 expert stride
C_body = cache3[:, :, 8:]             # 保留原始 q stride=2048
invoke_fused_moe_kernel(
    A=cache2, B=B_body, C=C_body,
    expert_ids=expert_ids,
    top_k=1, mul_routed_weight=True,
    # sorted_token_ids、topk_weights、config 等沿用原 W2 参数
)
```

仅建立 view，不调用 `.contiguous()` 复制权重。真实 B 起点为根起点加 16 KiB；`N=2040`，每个 expert 的有效行均为原始 `[8,2048)`，与选中范围无交集。

### 4.3 原生调用 B：其他专家头部

```python
head_expert_ids = torch.where(expert_ids == e, -1, expert_ids)
invoke_fused_moe_kernel(
    A=cache2, B=w2[:, :8, :], C=cache3[:, :, :8],
    expert_ids=head_expert_ids,
    top_k=1, mul_routed_weight=True,
    # 真实 topk_ids / topk_weights 不改变
)
```

这里改变的是此子调用的计算分工。原始 top-k 的 selected expert 仍由调用 C 计算。

v0.11.2 原生 kernel 在 `off_experts == -1` 时写零并提前返回；该分支在 B 地址构造和 B-load 之前。因此 B 对其他 expert 计算前 8 行，对选中 expert 的对应槽写零且不读取其权重。[R06]

### 4.4 调用 C：选中专家真实计算

从真实 `topk_ids` 得到：

```text
Q = {(t,s) | topk_ids[t,s] == e, t 是有效 token, s ∈ [0,8)}
q = t*8+s
```

受控 CUDA 用真实 `cache2[q,:]`、`W2[e,0:8,:]` 和真实 `topk_weights[t,s]` 计算，再覆盖 `cache3[t,s,0:8]`。所有选中消费完成后才允许 `moe_sum`。整个序列使用同一个已登记 stream；C 的每个 tile 完成后再发射下一 tile。

第二次 W2 的 `top_k=1` 是其扁平输入 q 的寻址参数，模型 top-k 仍为 8。误把 W2 的 q 再除以 8，会读取错误激活，必须由 fixture 拦截。

### 4.5 原生补集的独立排除证据

覆盖判据不能仅由受控 kernel 的命中数构成。必须同时核对：

1. A/B 的实际 view 基址、shape、stride、根关系、C 输出关系。
2. 有效 `sorted_token_ids`、`expert_ids`、`head_expert_ids`；只有 e 被改为 -1，padding 不产生消费。
3. 原生模块／函数／PTX／cubin 与冻结的 source 身份；检查所有 B-load 的地址形式及 -1 早返回控制流。
4. body 地址只映射原行 `[8,2048)`；head 中任何执行 B-load 的 expert 均不等于 e。
5. controlled q 集合与原始 top-k 独立计算的集合完全一致；`moe_sum` 在全部填回之后。

这是“经源码、产物和运行参数核验的无交集证明”，不能冒称获得了 stock kernel 的逐 load 动态地址 trace。若编译产物存在未能归类的 B 读取、越界向量读取或其他入口，就报告具体覆盖缺口并拒绝正式 selected 消费。

### 4.6 补丁边界

不修改 Triton `fused_moe_kernel` 的算法或 B-load。新增受控 wrapper 使用已固定源码的 W13、激活、对齐和归并流程，只在目标层的 W2 调用点分拆。源码审查交付“hook 清单＋每点前后代码”，同时覆盖 stock、native-partitioned、PTX 的实际入口。

native-partitioned 与 PTX 使用完全相同的 A/B/C 分派和同步结构；区别限于 C 的原生／改写模块及服务约束。原生 kernel 先读完整选中权重、再额外补扫的做法不满足本方案。

## 5. 串行投影 kernel 与 PTX 合同

能力 ID：`vllm.olmoe_w2_f16_rowblock_serial.v1`。

消费者是一个真实阶段内、目标层 W2 的选中范围消费，包含该阶段的全部 Q。Python 每个消费者调用一次 C++ bridge，C++ 执行 tile 循环；不逐 tile 跨 Python/ctypes 调用。

### 5.1 算术和状态

按 `(t,s,r,j)` 字典序执行，`r=0..7`、`j=0..31`。每次发射 `grid=(1,1,1), block=(32,1,1)`。lane l 处理 `k=32*j+l`：

```text
w = W2[e,r,k]                       // 唯一受管理 F16 load
x = cache2[t*8+s,k]                 // 原生激活，普通 GPU 读取
a_l = fma.rn.f32(float(w), float(x), a_l)
```

`j=0` 从 FP32 零开始；其他段从普通 scratch 读取该 lane 的部分和。非末段保存 FP32 partial；末段使用固定 shuffle-down 顺序 16,8,4,2,1 做 FP32 归约，lane0 乘真实 FP32 路由系数，再一次性 round-to-nearest 转 FP16 写回 cache3。禁止逐段 FP16 截断，禁止先把点积转 FP16 再乘系数。

scratch 的 8×32 个 FP32 元素只是计算状态，不登记为 HBF 权重。native 和 PTX 的 FMA、归约、转换、分段与 ABI 必须一致。

两种模块均不启用 `--use_fast_math`，固定 FTZ=false；核对 `fma.rn.f32`、shuffle 后 `add.rn.f32`、route 的 `mul.rn.f32` 及最终 FP16 RN 转换。该条件是下文误差界的算术前提。

### 5.2 地址合同

```text
tile_offset = 2 * (r*1024 + 32*j)
lane_addr   = physical_range_base + tile_offset + 2*lane
range_page  = floor(tile_offset / 4096)
```

每个 tile 恰有 32 次、每次 2 字节的受管理读取，64 字节在同一逻辑页内。激活、route、scratch、输出访问分别标明角色，不用“第一个 half load”之类启发式确定权重位点。

复用已有 source gate emitter；新增矩阵 tile planner 和 source selector。保留旧 embedding planner。不得把新消费者伪装为 `scalar_f16_getrows=true` 来绕过能力检查。

### 5.3 设备与运行绑定

在权重 load 之前检查 active ticket、range/generation、q/r/j、源地址与当前真实 route。错误应先置明确错误状态，并保持受管理 source read 为零。发射前可识别的错误在 Host 拒绝；设备运行时错误由短 fixture 验证。

PTX 产物需绑定源 CUDA、编译参数、SM 目标、native/rewritten PTX、cubin、函数 ABI、load site、实际加载模块以及实际 launch。编译器更换或 load 形式超出 manifest 时不能静默继续。

PDL、Graph 与构建算术条件沿用 Linux 已交付基线。SM89 的 PDL 开关不是新的行为对照；不重做跨 TF32 历史等价性试验。

## 6. 范围检查和拒绝语义

### 6.1 正式允许的路径

| 路径 | 允许依据 | 范围状态 |
|---|---|---|
| 原生 body W2 | 经验证的 view 地址集合与选中区间相离 | `PROVEN_DISJOINT` |
| 原生 head W2 | 经验证的 e→-1 早返回，其余 expert 区间相离 | `PROVEN_DISJOINT` |
| 受控 C | 有效 consumer/tile ticket，全部 selected load 由 PTX 门控 | `CONTROLLED` |
| 实际未路由至 e | 原始 top-k 中没有对应有效 q | `NO_CONSUMPTION` |
| bootstrap 内容读取 | 正式 arm 之前，明确初始化／诊断身份 | 不计正式覆盖 |
| 正式期其他相交读取 | 没有适用能力或有效许可 | `REJECTED_BEFORE_SELECTED_READ` |

正式检查域与前轮一致：实际 worker 中已登记的 ATen 分派、原生 A/B launch 和 CUDA bridge。未登记扩展通过裸指针绕过这些入口不在本轮闭合域中，必须在能力状态中公开；不能宣称具备进程级任意 CUDA 访存拦截。

### 6.2 最小负例

- 通过别名对选中 16 KiB 做未经许可的直接读取：在转发前拒绝。
- 选中范围之外的相邻行 view：允许原生执行，证明范围不会扩大到整个 root。
- 错误 storage 或 generation：受控 source read 为零。
- 首 tile 的设备 q／expert 不匹配：受控 source read 为零，不把错误访问当作合法冷页。
- 非法 head 描述仍包含 e、body view 起点退回 row0：admission 在相应原生 launch 前拒绝。
- 同形状 inactive route fixture：不发 selected tile，不产生消费 READ。

这些负例使用短 fixture 或 CPU 合同，不新增六次完整模型推理。

## 7. 时钟合同：复用递推，新增适用能力和成本

### 7.1 固定语义

沿用 `page_first_touch_per_epoch_v1`、`ptx_serial_tile_target_v1`、`ready_only_v1` 和 `prefix_folded_to_tile_entry_v1`。协议 epoch 为 1=Prefill、2=Decode，0 不合法。

epoch 开始清 READY，保留 EventLab 介质状态和绝对目标时钟；同 epoch 同页复用，跨 epoch 重新首触。某阶段没有 selected q 时，不创建虚假消费或虚假 READ。[R11]

对 tile i，当前目标时刻为 T，本机冻结原生成本为 C_i：

1. 先消费此前已闭合的非 tile 窗口；arm 时冻结 A_i=T。
2. 发射真实 CUDA，设备实际权重 load 的 miss 才触发 READ(A_i)。
3. EventLab 返回完成 F_i，要求 F_i≥A_i，且 backend frontier 与完成一致。
4. 发布 READY；GPU 真实完成，地址／次数／依赖验证后消费 C_i 一次。

```text
冷页：T_next = F_i + C_i
复用：T_next = T + C_i
```

Host bridge、轮询、日志、CUPTI flush、hold 不推进 T。READY-only 不再叠加设备 deadline。C_i 包含实际原生 tile 的激活／scratch／权重访存、算术和输出写入，不能叫纯 ALU 时间；目标请求入口时间是上述合同定义，不宣称恢复了硬件 load 的精确发出周期。

### 7.2 窗口划分与输出指标

每阶段以真实同步闭合下列窗口：

| 窗口 | 包含内容 |
|---|---|
| prefix | 阶段开始至 layer0 的 W13、激活、路由描述准备，以及原生 W2 A/B 完成 |
| selected tiles | 全部 Q 的串行 8 行投影，逐 tile 计一次 |
| suffix_model | 从 `moe_sum` 到后续模型与 logits 计算结束 |
| sampling | 实际 GPU 采样活动；无活动时为合法零成本 |
| tail | 剩余属于该阶段的 GPU 输出活动；无活动时为合法零成本 |

这意味着每阶段 4 个非 tile 窗口，两个阶段合计 K=8。若现有 worker hooks 进一步拆分，冻结后的 K 可以不同，须更新计划边界及预算公式；不得漏计或重计。父 MoE 窗口不能再整体相加。

非 tile 窗口内部沿用 CUPTI 活动时间区间并集；跨窗口活动必须通过同步／依赖闭合。构造 Q、核对发射前置条件所必需的 GPU→CPU route 传输，以及生成 `head_expert_ids` 的 GPU 计算，计入 prefix；Host 判断和 API 开销仍单列墙钟。

只有不参与实际执行决策的纯数值 witness、附加 route 见证和调试计数器传输，才可作为诊断排除。它们必须位于目标窗口已经关闭并同步闭合的独立诊断区间，不能先混入 CUPTI union 再按用途从结果中删除。top-k=8 时 `ops.moe_sum` 实际调用 `at::sum_out`，suffix 应登记真实 ATen reduction 活动，不能预设一定执行专用 `moe_sum_kernel`。[R16]

正式报告同时给出：

- `request_wall_ns`：真实 LLM.generate 单请求墙钟，装载／编译另列。
- `controlled_gpu_media_target_ps`：这份受控分段配置下，全部模型 GPU 窗口＋tile 成本＋暴露介质等待。
- `selected_projection_target_ps`：selected tile 成本与其暴露等待之和，是选中 8 行的累计贡献，不包含其余 MoE 计算。
- Prefill/Decode 各自的 compute、exposed wait、target 与墙钟。

该目标时间保留本机 GPU 成本中的 HBM 访问，再施加已定义的介质依赖；不声称预测 HBF 替换 HBM 后的任意并发微架构性能，也不包含 CPU 排队、调度和返回时间。

若所有模型窗口未闭合，只能将已成立的局部时间标为局部；完整请求目标值为 null 并给原因。若 tile 的时钟合同本身失效，其局部目标值也为 null。实际墙钟和其他已经取得的能力证据仍报告；不能用 0 或前缀累计冒充有效完整时间。

### 7.3 成本表与校准

只对 native-partitioned（同分拆、同同步、未插桩消费者）采集。沿用 1 次 collector-off 预热＋3 次 CUPTI 正式采样，按同一 boundary 的整数成本取中位数。首次预热兼顾必要编译；正式采样中不允许惰性编译改变被测路径。

每条成本绑定 GPU、driver、CUDA、Torch/Triton、模块、kernel 参数、原生算术、输入及 route/tiles/window 计划。不能借用 TinyLlama embedding 表或 stock fused-MoE 父 kernel 时长。

每次采样检查窗口完整、活动归属、丢记录和 stream；三次样本中的一次保留完整有限活动审计。复用原有 collector／reducer，不引入每次微调都全量校准的规则。只有身份或实际执行路径变化才使对应成本表失效。

## 8. 数值正确性：两个独立问题

### 8.1 新分块算法的数学正确性

对实际捕获的 FP16 输入 z、FP16 权重 w、FP32 route 系数 α，用独立 CPU FP64 参考计算：

```text
y_ref = alpha * sum(float64(w[k]) * float64(z[k]), k=0..1023)
S     = abs(alpha) * sum(abs(float64(w[k])*float64(z[k])))
gamma(n,u) = n*u/(1-n*u)
```

受控 kernel 明确使用 FP32 RN FMA、32 段 lane 累加、5 级 shuffle、一次 route 乘。冻结分量级工程检查：

```text
E_serial = [gamma(40,2^-24) + gamma(1025,2^-53)] * S
B_serial = E_serial + ulp16_interval_max(y_ref, E_serial)
abs(y_serial - y_ref) <= B_serial
```

`ulp16_interval_max(y,E)` 定义为覆盖 `[y-E,y+E]` 的有限 FP16 相邻值的最大间距。实现可按 `abs(y)+E` 取保守 spacing；零／subnormal 至少使用 2^-24，超过有限端点时使用最大有限邻接间距，并单独拒绝非预期 Inf。必须覆盖误差区间，避免强抵消时只按接近零的 y_ref 计算 ULP，误拒绝合法结果。参考、输入和输出要求有限。比较使用 FP64，不在 F16 中计算误差界。

对短 fixture 的原生 body/head 与完整 cache3，再用保守的 `gamma(2048,2^-24)` 替代 gamma(40) 检查其 FP32 累加／FP16 输出。该界是本配置的预声明工程检查，须结合实际生成 PTX 算术审阅，不冒称对任意 NVIDIA 内核的形式化证明。

归并单独检查：以实际 FP16 cache3 为输入，沿 8 个 slot 做独立 FP64 求和；核对本机 ATen 归并为 FP32 累加、FP16 输出后，使用 `E_sum=[gamma(8,2^-24)+gamma(9,2^-53)]*sum(abs(cache3))`，界为 `E_sum+ulp16_interval_max(sum_ref,E_sum)`。若实际归并精度不同，必须先记录并明确其能力合同，不能把 W2 的界直接当归并误差界。

检查完整 fixture 的 q、row、route 乘和归并结果，并保存 max absolute error、ULP 差异及有界误差比。正式模型保存所有 selected q 的原始输入、16 KiB 权重、系数和输出，允许完全离线重新计算。

Stock 与分块算法的归约顺序不同：保存 stock 的 token/logits 和同输入投影比较，差异记为独立的 `stock_relation`。Stock 与分块逐字节相等不是继续 PTX 实验的门槛；`DIFFERENT` 不能自动改判协议失败。真正的数学检查失败仍需修正算法。

### 8.2 PTX／EventLab 是否扰动同一算法

native-partitioned、PTX-base、PTX-hold 使用匹配模块算术和分派，严格比较：

- selected 投影输出；
- 目标层完整 `moe_sum` 输出；
- 两阶段实际采样位置的完整有效词表 logits；
- 各层本请求已写的有效 K/V，按逻辑 token/layer/head/dim 规范化；
- 生成 token、真实 route 与消费计划。

这些同机配对要求 bitwise 一致。只对有效 KV 比较，不纳入物理块 padding、未初始化槽、其他请求数据。Token 一致只是附加见证，不能替代张量比较。

Native 校准自身不稳定，归类为参考条件问题；不在失败后临时放宽严格配对判据，也不改写原始失败记录。

## 9. 事件、回放和证据语义

### 9.1 只使用现有规范事件

保持 `gpu_ra.trace.v1`、`platform_target_events_v2` 和公共回放语义。事件集合：[R12]

```text
INITIALIZATION, EPOCH_BEGIN, CONSUMER_ADMITTED, TILE_ARMED,
TILE_LAUNCHED, PTX_PAGE_TRIGGERED, READ_SUBMITTED, READ_COMPLETED,
READY_PUBLISHED, READY_DEPENDENCY, TILE_GPU_COMPLETED,
COMPUTE_CONSUMED, TILE_COMPLETED, CONSUMER_COMPLETED, EPOCH_END, RUN_END
```

MoE 的 expert、token、top-k slot、row、chunk 进入冻结 tile plan 和 adapter audit。规范 `tile_occurrence` 唯一关联这五项；不再引入另一套 `MOE_READY` 等时间事件。

header 绑定：真实 root/range 映射、case/model/env、原生补集证明、native/rewritten 模块对、capability、tile/window plan、profile、EventLab 配置和版本。64 位字节数、地址、计数和 ps/ns 在规范 JSON 中使用十进制字符串。

物理地址、run ID、Host hold、真实墙钟不进入目标语义 hash；逻辑地址、范围、算术与目标依赖进入语义身份。不同 GPU 虚拟地址不应导致同配置 base/hold 语义不一致。

### 9.2 范围证据不能由命中日志自我生成

| 独立预期来源 | 与之核对的实际证据 |
|---|---|
| 实际 root/view 元信息与 frozen selector | 服务 binding、generation、逻辑区间 |
| 原始真实 top-k | 完整 selected Q、tile 计划、受控消费者列表 |
| Q 与矩阵几何公式 | tile/source-load/cold-page/reuse 计数与页集合 |
| A/B 地址形式与 head 排除描述 | 实际模块、实参、view、早返回证明 |
| 独立 FP64 算子参考 | 选中输出与 fixture 归并结果 |
| native-partitioned witness/profile | PTX 数值、成本身份及目标递推 |

范围内消费数正确但没有原生补集证明，不能判完整覆盖。

### 9.3 完成约束

正式 base 使用 hold=0；hold 使用已支持的每个冷页完成后延迟 `20000000 ns` 发布 READY。每个冷页都需关联设备触发、EventLab 完成、READY 发布和对应 GPU tile 完成。

hold 期间，对已发射的 tile 完成 event 获取有效 `NotReady` 证据；释放后完成。全请求仍正常输出。固定同一 profile 后，base/hold 的目标值、语义摘要和配对数值完全一致。

只要求测得墙钟及实际 hold 时长，不要求两次总墙钟差精确等于指定延迟总和；装载、JIT 和诊断开销不能混入该等式。

### 9.4 独立回放

base/hold 各生成一次完整 record，兼任 result 摘要，不再为 result 重跑完整模型。公共 replay 重新驱动既有 EventLab／TargetClock 验证记录，重现目标与终态。

本轮在公共 replay 初始化 EventLab **之前**新增 `storage_subrange_v1` 语义检查：复算根包含关系、expert/行区间对应的 offset/length、根与 range 的逻辑基址和对齐、range_id 与 selection/capability 的绑定。公开旧回放器不会自动检查额外 root 字段；仅把它们放入 header 不构成该能力。先验证 manifest hash，再验证字段间的语义关系；一个完全自洽但身份不同的范围应报告为另一个实验，不冒充原记录。

负例在派生副本中进行：错 profile、缺完成事件、篡改 root/range 绑定。区分容器 hash 错误与合法容器下的语义错误；后者通过测试专用重封装产生，绝不改原始 seals。回放只能验证既有记录／配置，不宣称支持任意后端参数的反事实模拟。

## 10. 运行、事件和文件预算

令 mP 为真实 Prefill 对 e 的命中 token 数，mD 为 Decode 命中数。top-k 内专家唯一，因此 1≤mP≤32，mD∈{0,1}。令 m=mP+mD、A 为有命中的 epoch 数。

| 量 | 精确公式 | 上限 |
|---|---|---:|
| 受控 tile N | 256m | 8448 |
| F16 权重 source load | 8192m | 270336 |
| 累计受控 source 字节 | 16384m | 540672 B |
| 不同被选字节 | 16384（本案例至少命中一次） | 16384 B |
| 每正式 session 冷页父 READ R | 4A | 8 |
| 同 epoch READY 复用 tile | N-R | 由路由确定 |
| 每 session 初始化页 WRITE | 4 | 4 |
| hold 指定延迟总和 | 20 ms × R | 160 ms |
| 校准 tile 执行 | 4N | 33792 |
| CUPTI 正式 tile 采样窗口 | 3N | 25344 |

在当前 16 事件词汇、每非空 epoch 一个 consumer、K 个非 tile 成本窗口下，正式记录规范事件数为 `6N + 4R + 2A + K + 6`。以 K=8、m=33 计，上限 50738。实现若增加合法规范事件，要先更新公式和 catalog，再冻结正式计划；不能用未解释的额外事件满足对账。

正常主模型预算为 8 次请求，其中仅 2 次接入 EventLab：

| 用途 | 次数 |
|---|---:|
| stock audit＋专家选择 | 1 |
| native-partitioned audit＋完整数值参考 | 1 |
| collector-off 预热＋三次正式采样 | 4 |
| base record | 1 |
| hold record | 1 |

Inventory 合并进 audit 的模型装载，不再为它单独加载／运行模型。短 fixture 与受影响旧回归另计。必要修复允许新 RUN，不把 8 次变成阻止修复的硬上限；没有新风险时不增加同义重复运行。

短 fixture 使用同一矩阵几何、3 个 token 的真实形状输入、top8 中 2 个有效 selected q，另含 inactive token。其单 epoch 预期为 512 tile、16384 source load、4 个冷页父读、508 次 READY 复用。fixture 自己采集 1+3 原生成本，不能借用模型或 embedding 表；base/hold 可同时承载数值和机制检查。

运行时长不预填未经测量的分钟数。用短 fixture 已执行的 CUPTI 窗口／bridge 耗时，按冻结 N 和 K 输出预计成本；估算不改变范围或科学判据。

EventLab 内部事件数不等于页 WRITE/READ 数，使用已有 BudgetLog/observer 记录初始化、单页服务、累计及峰值。沿用现行 backend 事件预算并检查实际占用，不凭“4 页”推断 `max_events_per_batch` 必然足够。

记录字节预算在运行前按冻结事件数、同构事件最大序列化长度和必要 witness 大小计算，预留文件空间。若超过旧静态日志上限，调整明确的存储预算，不因历史 64 MiB 限制宣称模型不支持。原始记录不截断。

## 11. 实施阶段与 10 项验收

| 阶段 | 固定工作 | 交付 |
|---|---|---|
| MOE-S0 | 核实交付基线、冻结环境模型；stock audit 选择 e | C01、C02 的来源部分；resolved case |
| MOE-S1 | 子区间选择、W2 A/B/C 分拆、serial kernel、短 fixture | C02–C04；hook 审查与独立数学证据 |
| MOE-S2 | 实际 worker native-partitioned audit、计划和本机校准 | C05；READY 计划、完整参考、成本表 |
| MOE-S3 | base、hold 两次正式请求及范围负例 | C06–C08；GPU 因果、数值、时钟证据 |
| MOE-S4 | 公共回放、受影响回归、提交与离线核验 | C09、C10；最终能力报告 |

| 用例 | 验收重点 | GPU 运行范围 |
|---|---|---|
| MOE-C01 | 基线、环境、模型和入口身份 | 静态／CPU，引用既有基线 |
| MOE-C02 | 真实 root 子区间、路由选样、别名和初始化范围 | 一次 stock audit；CPU 合同 |
| MOE-C03 | W2 分拆与数学正确性、原生补集证明 | 短 native fixture |
| MOE-C04 | 成对 PTX 产物、真实 source load、READY 与设备负例 | 短 PTX fixture，复用其成本 |
| MOE-C05 | 真实 worker 的匹配原生参考、成本与固定计划 | native audit＋1+3 校准 |
| MOE-C06 | 正式 base：完整请求、范围、数值与目标时间 | 一次完整受控请求 |
| MOE-C07 | 正式 hold：冷页等待因果、时钟隔离 | 一次完整受控请求 |
| MOE-C08 | 未许可读取、错误绑定／head 描述、合法补集 | CPU 和短 fixture |
| MOE-C09 | base/hold 独立回放与损坏副本拒绝 | 公共 Host replay，无新增模型 GPU 请求 |
| MOE-C10 | 按变更选择回归、报告提交及证据核验 | 仅受影响的旧短用例，其余离线 |

配套 JSON 给出每项 checks、expected、evidence、依赖和失败影响。状态采用 PASS、FAIL、NOT_RUN、CAPABILITY_GAP；历史证据复用单列 REUSED_EVIDENCE，不伪装本次重新执行。

数学实现失败阻止宣称新消费者正确；覆盖缺口阻止宣称范围完整；成本／活动条件失败使相应目标时间无效。已经成立的其他能力分别保留。最终“本轮全部完成”要求全部必做能力成立，不能靠改名或删除失败项获得。

## 12. 预期代码落点与最小回归

以下是模块角色／新增文件建议。先在真实 `248476e` checkout 对应实现，不把公开旧快照不存在的 vLLM 文件当成已读代码。

| 模块 | 本轮工作 |
|---|---|
| vLLM inventory/plan | 新增 root 子区间、专家路由证据、resolved case 与矩阵 tile/window 计划 |
| `src/adapters/vllm/moe_adapter.py`（建议新增） | 仅目标 layer 的 W2 分拆与原生补集 admission |
| vLLM worker/witness | Prefill/Decode 路由、cache2/cache3、logits、有效 KV 的见证与边界 |
| `src/adapters/vllm/kernels/moe_w2_rowblock.cu`（建议新增） | FP16 权重、FP32 串行部分和、route 乘、F16 填回 |
| vLLM C++ bridge／TileOwner binder | 每消费者一次调用，范围绑定、循环发射、READY 与完成 |
| PTX selector/planner | 精确权重 load 识别；复用门控 emitter；保留 embedding 能力 |
| `src/core/storage.*`／scope contract | 版本化子区间选择，旧 root 闭包保持 |
| target clock／evidence／replay | 递推和规范事件优先不改；新增能力／范围描述的验证 |
| `tests/moe/acceptance.py`（建议新增） | 消费本轮 catalog，按真实证据逐项判定 |

按实际变化执行回归：

- 子区间层：CPU 检查边界、别名、generation、逻辑地址、旧 root 闭包。
- 共享 PTX emitter／TileOwner／bridge 变化：一个既有短 embedding fixture。
- vLLM worker 通用分派变化：一次短 TinyLlama 真实请求配对，重点看旧路径是否受影响；不自动重做全部成本校准。
- 公共 C ABI／F1 helper 或其依赖改变：一项 F1 B8；完全未变则引用历史证据。
- evidence/replay 改变：一个保留完整原始证据的旧记录兼容检查。

不默认重跑旧 P0–P4、全部 VLLM-C01–C12、Windows、第二 GPU 或所有模型。复用证据保留原 source/report/profile 身份，并写明当前对应组件是否改变。

## 13. 命令和产物接口

下列是本轮完成 adapter 后必须具备的命令规格。公共动词沿用现有入口；`native-partitioned`、OLMoE capability 与子区间 case 是本轮新增，不能声称当前 TinyLlama 入口已直接支持。

```text
gpu-ra native-audit --framework vllm --case seed-case.json --reference stock --output STOCK
  -> stock-audit.json, resolved-case.json, model/env/inventory identities
gpu-ra native-audit --framework vllm --case resolved-case.json --reference native-partitioned --output NATIVE
  -> audit.json, native numerical witness, route/tile/window plan
gpu-ra plan --framework vllm --case resolved-case.json --audit NATIVE --output PLAN_PENDING
gpu-ra calibrate --framework vllm --plan PLAN_PENDING --output PROFILE
gpu-ra plan --framework vllm --case resolved-case.json --audit NATIVE --compute-table PROFILE --output PLAN_READY
gpu-ra run-plan --framework vllm --plan PLAN_READY --mode record --host-hold-ns 0 --output BASE
gpu-ra run-plan --framework vllm --plan PLAN_READY --mode record --host-hold-ns 20000000 --output HOLD
gpu-ra replay --trace BASE_TRACE
gpu-ra replay --trace HOLD_TRACE
```

Linux 实际通过 `pwsh -NoProfile -File scripts/gpu-ra.ps1 ...` 执行，并由 `experiment.py start` 封装每个 RUN。路径取自端点 manifest，不把 Windows E: 路径写进脚本。计划只有解析完模型 revision、专家 e、全部真实模块、成本和来源后才进入 READY；源模板不能被直接作为 READY 执行。

生命周期命令形态：

```text
experiment.py start  --id platform-moe-001 --run RUN --input INPUT... -- COMMAND...
pwsh -NoProfile -File GENERATED_LAUNCH_PS1
experiment.py finish --id platform-moe-001 --run RUN --verdict passed|failed|inconclusive --conclusion TEXT
experiment.py verify --id platform-moe-001 --run RUN
```

实际参数以交付版 `--help` 为准，不能新增一个长期驻留包装进程代替已验证执行方式。

## 14. 最终交付与收口判定

Git 中保存源码、patch、配置、case、报告、清单和源身份；模型、完整 record、CUPTI 与 witness 位于既有实验数据根，报告记录路径和 SHA256。清理单独按既有规则处理，不是科学验收前置条件。

最终报告至少包含：

```text
README.md
case-matrix.json
capability-status.json
environment.json / model-identity.json
selection.json / scope-coverage.json
native-exclusion-proof.json / hook-review.md
route-and-tile-plan.json / compute-profile.json
numeric-comparison.json / stock-relation.json
base 与 hold 的回执、record 清单和 replay 回执
evidence-reuse.json / artifact-inventory.json
```

最终结论需准确区分：

- 完整模型确实运行；介质管理范围是一个专家 W2 的 16 KiB。
- 管理范围内实际消费者完整；没有宣称全部专家或全部权重经过 HBF。
- 原生补集为经过证明的原生执行；受控区间为真实 PTX 读取，二者没有重复计算或漏接。
- 目标时间属于冻结的受控分段配置；墙钟属于真实实验；二者单独报告。
- 完成本轮无需 Windows、新模型名单、量化或完整 MoE 并发模拟。

完成 C01–C10 所声明的必做能力、保留每项真实证据并提交最终核验后，本轮结束。后续研究者可以在该能力边界内配置模型信息、选定范围和后端；本轮不代替他们开展参数／策略研究。

## 参考资料与已核对身份

- [R01 GPU_RA 分支只读列表](https://api.github.com/repos/ZeePgm/GPU_RA/branches)。本次公开可读平台 HEAD 为 `1893f524117f30946624160ddb691db5f0d6fe61`；用户交付基线另列。
- [R02 GPU_RA AGENTS.md，公开快照](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/AGENTS.md)。
- [R03 GPU_RA 实验生命周期入口，公开快照](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/reproduction/experiment.py)。
- [R04 vLLM 0.11.2 OLMoE 实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/models/olmoe.py)，文件 blob `499eb05de76e45249fd4dc3a938ffb0d400b2382`。
- [R05 vLLM 未量化 MoE 实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py)，blob `ce56887f1c26d1ea918d2c58e3dec35f60e58345`。
- [R06 vLLM Triton fused MoE](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/fused_moe.py)，blob `2e042d85fcfcf051ec97717fece7f843a03c1008`；重点是 -1 早返回、strides、W2 route 乘和两次 invoke。
- [R07 OLMoE-0924 官方配置](https://huggingface.co/allenai/OLMoE-1B-7B-0924/raw/main/config.json)。实施时锁定 revision，不把此 main URL 当冻结身份。
- [R08 OLMoE 权重索引](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/main/model.safetensors.index.json)，16 位参数元数据 `total_size=13838323712`。
- [R09 vLLM 0.11.2 CacheConfig](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/config/cache.py)，blob `864cf1be81b201f58209e76de66a7de002de5791`。
- [R10 GPU_RA TileOwner，公开快照](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/ptx/tile_owner.cpp)。
- [R11 GPU_RA TargetClock，公开快照](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/core/target_clock.cpp)。
- [R12 GPU_RA 规范事件实现，公开快照](https://github.com/ZeePgm/GPU_RA/blob/1893f524117f30946624160ddb691db5f0d6fe61/src/core/evidence.cpp)。
- [R13 HBFSim Qwen3 局部 16 KiB 实验](https://github.com/SlugLab/HBFSim/blob/main/docs/proofs/2026-08-11-vllm-exact-live-delay.md)。本轮借鉴固定范围与诚实结论口径，不继承其覆盖或数值证据。
- [R14 OCP HBF v0.7，§13.2.3 MoE Example](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)。作为应用场景依据，不作为本模型的指定要求。
- [R15 vLLM block 对齐与 expert 映射](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)，blob `7f6155997264d89cf46f502328d0696098401399`。
- [R16 vLLM MoE 归并入口](https://github.com/vllm-project/vllm/blob/v0.11.2/csrc/moe/moe_align_sum_kernels.cu)，blob `b3d0c0aa58e9efb188b55ba4e100107490f0fe58`；top-k=8 走 `at::sum_out`。

另继承用户提供的 `platform-vllm-001` 交付报告，以及前轮 `GPU_RA_vLLM_Implementation_Plan_r1.md` 的公共接口与证据口径；这些与本次已直接读取的公开源码分别标识。
