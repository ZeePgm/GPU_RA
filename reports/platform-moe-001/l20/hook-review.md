# OLMoE 第 0 层 W2 接入审阅

## 原始调用和权重边界

工作进程为 `src.adapters.olmoe.worker.Worker`，运行 `OlmoeForCausalLM` 和 `GPUModelRunner`。接入点按第 0 层 W2 的实际 `data_ptr()` 识别目标调用。W13 和 SILU 生成真实 cache2；W2 的输出填回同一 cache3，再通过原生 `moe_sum` 进入后续模型。[分拆实现](../../../src/adapters/olmoe/partition.py) · [worker 实现](../../../src/adapters/olmoe/worker.py) · [原生请求](../ali-native-002.json)

Prefill 的路由命中专家 30，`q=19×8+7=159`。body 使用 `w[:,8:,:]`，实测 shape 为 `[64,2040,1024]`。head 使用 `w[:,:8,:]`，实测 shape 为 `[64,8,1024]`。二者的 W2 元素步长均为 `[2097152,1024,1]`，输出步长为 `[16384,2048,1]`。head 的有效描述将专家 30 映射为 −1，原始路由与系数保留。两阶段均保存了实参、已加载函数、源代码及 PTX/cubin 身份。PTX 审阅按来源分类全局读取，验证无效专家在读取 W2 前返回。[原生排除证明](native-exclusion-proof.json) · [范围与路由](selection.json)

## 受控读取与归并

每个命中位置包含 8 行，每行 32 个分块。每个分块由 1 个 32-lane block 执行，每 lane 读取 1 个 FP16 权重。首触页通过实际设备触发、EventLab READ 完成和 READY 发布约束后续 GPU 执行；其余 tile 复用已就绪页。FP32 部分和跨分块保留，输出写回后才进行 top-8 的原生归并。Decode 的真实路由未命中该专家，原生补集继续完成整步推理。[GPU 内核](../../../src/adapters/vllm/kernels/olmoe_w2.cu) · [正式数值比较](numeric-comparison.json) · [冷页因果记录](../ali-hold-002.json)

## 可声明的覆盖范围

受检对象包括该配置中的注册 worker、目标层 W2 的原生 head/body、选中 CUDA 消费者及经张量分派进入的别名访问。短用例验证了未登记的相交访问在算子转发前拒绝，第 8 行的不相交读取正常执行。绕开张量分派、直接使用裸指针的第三方扩展位于本次检查域外。[范围覆盖](scope-coverage.json) · [短用例回执](../ali-short-003.json)
