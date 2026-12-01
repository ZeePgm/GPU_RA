# GPU_RA 双平台 V2 的 Linux P0 实测

2026-12-01，在 `biglittle2:~/GPU_RA_platform` 完成 SM89 构建和五项 P0 验收。**四项通过，原生数值身份检查失败。** 在同一候选上交换两个精度环境的运行顺序后，每个环境自身都逐字节复现。Linux 清单共 26 项，本轮记录 4 项通过、1 项失败、21 项未运行。[逐项回执](p0-sm89-002.cases.json) · [完整数字与哈希](linux-p0-comparison.json)

## 测试条件

| 项目 | 实际条件 |
|---|---|
| 实验与候选 | `v1-platform-v2-linux-001`，主测试与两次复测的代码 A 为 `2c4f832bd9f242970175fa322c944e776a9735d6` |
| 来源 | V1 `082e41b` 与产品 `dff8017` 双父合并为 `66fe0f3`。V2 已验证的 Linux 启动器移入本实验线 |
| 构建与 GPU | RTX 6000 Ada，SM 8.9，驱动 595.99.02，CUDA 13.2，GCC 13.3，PowerShell 7.6.10。PTX、matrix、publish 均从独立构建目录登记 |
| 工作负载 | Qwen3-0.6B F16，固定提示的 44 个 token 做一次 Prefill，再以原生 argmax 32 做一次 Decode。两阶段均保留全词表 151,936 个 F32 logits 和序列结束时的 KV |
| 对照 | 两个新进程使用同一可执行文件、llama 和 ggml-cuda 模块。同一 F32 compute 配置。进入 CUDA 前读取的 `NVIDIA_TF32_OVERRIDE` 分别为缺省与 `0`。数值对照关闭介质服务 |
| 第二模型 | 已在 Linux 核对锁定的 M1 文件，4,069,679,200 字节，SHA-256 为 `f116fb8bb3237b7ee6acb2ea5058f4459ec6eb83f9bdbc890035935d45086a72`。M1 推理尚未运行 |

## P0 判定

| 案例 | 判定 | 实测依据 |
|---|---|---|
| PLAT-P0-BASELINE | 通过 | 核实管理基线、三线源码身份、双父合并树、实际实验命令和已有 CUPTI 首用校准来源 |
| PLAT-P0-ENV | 通过 | 模型与提示哈希、已安装模块与实际加载库、固定 llama 补丁树和两份介质配置经核对。两个 resolver 均得到 32 KiB 块组及 8 GiB 逻辑容量 |
| PLAT-P0-RULES | 通过 | 4 个 PTX 规则与编译夹具测试通过，核对 convert、mmvf、binbcast、getrows 四个构建回执 |
| PLAT-P0-PROTOCOL | 通过 | 2 页、3 个 epoch，6 个父请求。在线和独立回放的终点均为 7,441,541 ps。空 epoch 与错误会话探针均按预期拒绝 |
| PLAT-P0-IDENTITY | 失败 | argmax 与 Decode 输入一致，完整 logits 和 KV 在两种 TF32 环境间不同 |

## 原生数值差异

| 对象 | 变化量 / 总量 | 最大绝对差 | 两组 argmax |
|---|---:|---:|---:|
| Prefill logits | 151,928 / 151,936 个值 | 0.01395321 | 32 |
| Decode logits | 151,918 / 151,936 个值 | 0.01136351 | 6366 |
| 序列 KV | 1,878,841 / 5,162,204 字节 | 首个差异字节偏移 586 | — |

主运行先测缺省、再测 `0`。复测先测 `0`、再测缺省。在同一设置内，Prefill logits、Decode logits、整份序列 KV 三个文件与主运行均逐字节相同。两种设置各有两次独立进程观测。主运行两组生成阶段墙钟分别为 157.532 ms、146.808 ms，复测分别为 141.228 ms、145.274 ms。这组采样用于检查数值重复性。[复测 0](p0-repeat-zero-001.md) · [复测缺省](p0-repeat-unset-001.md)

实际编译的 llama 源码在 `ggml/src/ggml-cuda/common.cuh` 第 1534 行给 cuBLAS 句柄设置 `CUBLAS_TF32_TENSOR_OP_MATH`，在 `ggml-cuda.cu` 第 1715 行起另行读取 F32 compute 选项。源码中的这两个设置与实验观测相符。归因到某一次具体矩阵乘法需要逐调用证据。

## 证据与后续范围

原判据要求两个精度环境的完整数值逐字节相等。PLAT-P0 在此条件下未通过。PLAT-P1 至 PLAT-P4 尚无本轮实测判定，PTX 与 region 模型目标时间尚未取得。若为后续正式 TF32=0 配置另立同端原生基线，应保留本次失败判定，并给新口径和后续候选单独登记。

本轮所有运行保存在 `~/GPU_RA-local-data/runs/v1-platform-v2-linux-001/`。首次登记因 PowerShell 路径为符号链接，在启动科学程序前被管理器拒绝。主运行改用该程序的真实路径。四个运行各有唯一 ID、外部封存锚点和报告。[首次登记](p0-sm89-001.md) · [正式 P0 运行](p0-sm89-002.md)
