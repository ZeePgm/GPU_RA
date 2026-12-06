# OLMoE Linux 平台验收

**MOE-C01 至 MOE-C10 全部通过，47/47 个必做子项通过。** 完整模型在阿里云杭州的 NVIDIA L20 上运行。受控范围为第 0 层专家 30 的 W2 前 8 行，共 16 KiB。Prefill 命中该范围，Decode 自然未命中。正式 base、hold 及两次独立回放的受控分段目标时间均为 **13.195628888 ms**。[逐项矩阵](l20/case-matrix.json) · [能力与时钟](l20/capability-status.json)

## 逐项判定

| 用例 | 结果 | 本轮证据 |
|---|---|---|
| MOE-C01 基线与环境 | 通过 · 4/4 | vLLM 0.11.2、FP16、TF32=0、eager、TP=PP=1。固定模型 revision、软件包、SM89 模块和后端配置。[环境](l20/environment.json) · [模型身份](l20/model-identity.json) |
| MOE-C02 路由与子区间 | 通过 · 5/5 | 原始 32-token Prefill 的真实 top-8 选出专家 30，命中位置为 token 19、slot 7。Decode 消费第一个输出 187，命中数为 0。W2 根内偏移 125,829,120 B；每个正式会话只初始化 4 页。[选择记录](l20/selection.json) |
| MOE-C03 W2 分拆与数学 | 通过 · 5/5 | 两阶段的 native head/body 均有实参与 PTX 无交集证明。短用例 49,152 个 cache3 元素满足 FP64 误差界，与舍入参考最多相差 1 ULP。[调用审阅](l20/hook-review.md) · [数值比较](l20/numeric-comparison.json) |
| MOE-C04 PTX 短用例 | 通过 · 5/5 | 2 个选中 q 完成 512 个 tile、16,384 次 FP16 源读、4 个冷页父读和 508 次 READY 复用。4 次延迟发布均观察到 NotReady；首 tile 的错误 q 触发拒绝，源读为 0。[短用例回执](ali-short-003.json) |
| MOE-C05 原生参考与成本 | 通过 · 5/5 | 真实 worker 完成 1 次关闭采集和 3 次打开采集的校准，每次 266 个成本窗口。保留的逐活动样本含 898 条 GPU 活动。成本包含实际归并、采样和尾段。[冻结成本表](l20/compute-profile.json) · [正式计划](l20/route-and-tile-plan.json) |
| MOE-C06 完整模型 base | 通过 · 5/5 | 256 个 tile 覆盖全部命中分块，8,192 次实际权重读取、4 个冷页、252 次复用、256 个 GPU 完成，终态 pending=0。选中输出、归并、完整 logits 和有效 KV 逐字节匹配原生参考。[base 回执](ali-base-002.json) · [数值比较](l20/numeric-comparison.json) |
| MOE-C07 完整模型 hold | 通过 · 4/4 | 4 个冷页的 READY 均延后 20 ms，释放前全部观测到 NotReady。hold 与 base 的数值、请求、完成、依赖和目标语义哈希均相同。[hold 回执](ali-hold-002.json) · [计时与哈希](l20/model-acceptance.json) |
| MOE-C08 范围与拒绝 | 通过 · 6/6 | 越界别名、错 storage/generation、重叠 head/body、错 q 均触发预期拒绝；相邻第 8 行可正常读取。短 inactive 和真实 Decode 均为零消费。[范围覆盖](l20/scope-coverage.json) · [CPU 回执](ali-cpu-001.json) |
| MOE-C09 公共回放 | 通过 · 4/4 | 两份正式记录独立复原目标、终态及语义哈希。将有效容器内的首个成本提高 1 ps 后明确拒绝；范围错配、缺必需完成和容器损坏也分别触发预期拒绝。[回放及负例](l20/replay.json) |
| MOE-C10 兼容与交付 | 通过 · 4/4 | 重跑旧 embedding 短用例和公共回放。PyTorch F1 B8 引用原回执。31 次云端运行在 ECS 和工作站均通过提交后完整核验。[复用依据](l20/evidence-reuse.json) · [双端核验](l20/final-verify.json) |

## 数值、范围与显存

模型为 `allenai/OLMoE-1B-7B-0924`，revision 为 `6d84c48581ece794365f2b8e9cfb043c68ade9c5`。W2 的 FP16 根形状为 `[64,2048,1024]`，共 256 MiB。选中范围绑定专家 30 的前 8 行；已证明相离的 head/body 补集使用原生 Triton。输入为 ID 100 至 115 顺序重复两遍，Prefill 和 Decode 各生成 `187`。固定 KV 缓存预算为 512 MiB。正式请求进程的 PyTorch 峰值分配为 13.41 GiB，峰值预留为 13.45 GiB。[模型与来源](l20/model-identity.json) · [范围覆盖](l20/scope-coverage.json) · [运行回执](l20/model-acceptance.json)

验收基准为同一 L20 和同一配置上的 `native-partitioned`。两个阶段分别保存完整 `[1,50304]` logits，有效 KV 形状为 `[16,2,32,16,128]` 和 `[16,2,33,16,128]`。本机复核逐字节比较了 base、hold、四个校准请求的七类张量，共 84 对。stock 与分拆原生在本次输入的选中输出、归并、路由、系数、logits、KV 也相同，此项保留为观察值。[匹配配置比较](l20/numeric-comparison.json) · [stock 对照](l20/stock-relation.json)

## 目标时间与请求墙钟

| 阶段 | 冻结 GPU 计算（ms） | 暴露介质等待（µs） | 目标时间（ms） | 其中选中 W2 的目标贡献（ms） |
|---|---:|---:|---:|---:|
| Prefill | 9.030486 | 0.868888 | 9.031354888 | 0.329294888 |
| Decode | 4.164274 | 0 | 4.164274000 | 0 |
| 完整请求 | 13.194760 | 0.868888 | **13.195628888** | **0.329294888** |

每个阶段分别登记 prefix、选中 tile、真实归并、其余模型后段、sampling、tail。校准按窗口取 3 次采集的中位数，3 次各自的计算合计为 13.205525、13.197952、13.185290 ms。校准核对窗口顺序及实际 GPU 活动后冻结成本。目标时钟从四页初始化完成后起算。正式 base 墙钟为 161.114479 ms，hold 为 241.351316 ms；4 次实际 hold 共 80.157956 ms。该计时覆盖本轮的单请求、受控分段调度。[冻结成本](l20/compute-profile.json) · [阶段时间与逐页观测](l20/model-acceptance.json)

首份公共回放报告 `ali-replay-001` 的摘要将成本错误一并归入了有效容器负例。该次的 `PROFILE_IDENTITY_MISMATCH` 实际来自独立的成本表身份检查。`ali-cost-replay-002` 补足了公共回放路径上的有效容器检查，`1/prefix` 的成本从 599,074,000 ps 改为 599,074,001 ps 后收到 `PROFILE_BOUNDARY_MISMATCH`，未产生有效目标时间。两份记录保留各自的执行身份。[首份回执](ali-replay-001.json) · [成本补测](ali-cost-replay-002.json)

## 执行历史与归档

biglittle2 的 RTX 6000 Ada 完成了预备阶段的 6 次运行，5 次通过、1 次失败，当时完整模型请求数为 0。迁移到阿里云 L20 后，共登记 31 次运行，24 次通过、7 次失败。云端两轮 GPU 实验合计执行了 15 个完整模型请求，其中 8 个属于最终使用的 stock、匹配原生、4 次校准、base 和 hold。正式结果取自 `ali-base-002`、`ali-hold-002`。[biglittle2 预备报告](preparation-report.md) · [云端逐运行清单](l20/artifact-inventory.json)

| 保留的云端运行 | 原因与处理 |
|---|---|
| `ali-stock-001` | 启动器的 PowerShell 路径为符号链接，身份检查在请求启动前拒绝。使用实际可执行文件后，`ali-stock-002` 完成 stock 请求。 |
| `ali-ready-001`、`ali-base-001`、`ali-hold-001` | 首版 READY 放行后，两份正式记录均发现四页有效范围被补齐为 8 次初始化 WRITE。三份均保留失败判定。新布局按选中页初始化，旧记录仍可按原布局回放。 |
| `ali-short-001`、`ali-short-002` | 第一次短回归只观测到 3 次初始化写，第二次捕获了 4 次写，但到首读之间的预算观测有缺口。最终候选在原绝对预算内连续观测，短用例与完整模型均通过。 |
| `ali-cost-replay-001` | 纯 CPU 补测首次生成派生容器时，写入器拒绝重复创建已复制的 header。`ali-cost-replay-002` 单独生成新 header/footer 后，公共回放按预期拒绝了改动 1 ps 的成本。 |

平台集成基线为 `5ce17ec6b9904e0a86e0b48a93085ae29c6846f3`，最终正式执行提交 A 为 `f2c1f65f9e948367265acce374634318918f1577`；stock 保留其原候选身份。首批 29 份报告的提交 B 为 `f6e6ccfda05b70d56e4679076ed2e13c26e5eb7f`。两份纯 CPU 补测的报告提交分别为 `27f1d514` 和 `08489b8d`。每套副本核验了 1,065 个运行文件、165,194,236 字节。运行、外部 seals 与输入分主包和增量包归档，实际模块及构建依据另存。原始载荷、失败样本、历史报告和封存锚点均已保留。下一步仅待决定是否清理两份成功运行的逐区间预算日志，共 6,720 字节。[归档目录与哈希](l20/artifact-inventory.json) · [提交后完整核验](l20/final-verify.json)
