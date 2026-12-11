# 多通道 HBF 与外部权重实验

实验在 `feat/Platform` 上运行。Host、PTX、Tile、Region 和 Publish 共用 EventLab 的配置解析。真实 GPU 负责执行算子，EventLab 负责介质时序。RAM 和 SSD 模式在消费边界读取已保存的权重，并在发布就绪状态前完成 Host 到 GPU 的复制。

## 配置

在会话 JSON 中指定 `eventlab_ini`，相对路径以该 JSON 所在目录为基准。也可以通过 `eventlab_ini_text` 传入完整 INI。示例使用 64 B 的 PTX 门控和 128 个 MSHR。

```json
{
  "eventlab_ini": "device.ini",
  "gpu_remap": "c10",
  "gpu_mshrs": 128,
  "gpu_max_outstanding": 128,
  "gpu_merge_reads": true,
  "gpu_read_window_ps": 0,
  "gpu_request_bytes": 64,
  "data_mode": "timing_only"
}
```

- `gpu_request_bytes` 可取 32、64、4096。控制器按 64 B 地址合并细粒度读取。Region 由框架提交张量范围，Tile 由当前加载指令的有效 lane 决定请求范围。
- `gpu_remap` 可取 `identity`、`c10`、`c11`、`c12`、`c10_b11`、`channel_xor22`。INI 设置通道数、条带、Bank 缓存、MOCS、缓冲区和读调度。小于 4 KiB 的条带配合 `host.write_mode=fragment64`。
- `data_mode` 可取 `timing_only`、`ram_store`、`ssd_store`。SSD 测试可指定新文件路径 `store_path`。运行目录应位于支持直接 I/O 的文件系统上。
- 记录头保存解析后的 `effective_ini` 与桥接参数。统计区间从预加载全部完成后开始，`elapsed_ps = completed_ps - origin_ps`。`effective_read_GBps` 使用请求字节数和这段模拟时间。每通道读数以设备接受的命令计，`repeated_senses` 为该区间的感测数减去访问过的物理页数。

## 运行与回放

五个科学入口都接受新的输出目录。实验管理器的 `start` 命令把 `{run_dir}` 传给相应的 `--out` 参数。输入、参数、代码提交、生成的启动脚本及实际结果一同封存。各组命令及输入路径可在对应运行的 `run.json` 中查阅。

| 入口 | 输入与验收 |
| --- | --- |
| `run.py --bin HOST_BIN_DIR --model MODEL --out NEW_DIR` | 从 Qwen3-1.7B 的第 10 层下投影提取 48 个页。对两套确定性地址序列扫描 74 组配置，并逐组比较全部父请求完成时刻和统计。另验 RAM/SSD 字节往返、Region 和 Tile 录制。 |
| `inference.py --bin PUBLISH_EXE --model MODEL --out NEW_DIR` | Qwen3-0.6B 在原生、纯时序、RAM、SSD 模式下各生成一个 token，核对每个 FP32 logit 和传输计数。 |
| `protocol.py --bin PTX_EXE --out NEW_DIR` | 真实 CUDA 内核在三个 epoch 中各转换同一段 8 KiB 数据两次。回放进程隐藏 GPU，逐条核对请求和完成时刻。 |
| `tiles.py --native NATIVE_PTX --result GATED_PTX --cupti CUPTI_LIB --out NEW_DIR` | 以原生 GPU 的切片和整行嵌入输出校准，核对 192 个受控 Tile 的数值以及首次读取和复用次数。 |
| `regression.py --cli HOST_EXE --ctest-build EVENTLAB_BUILD --out NEW_DIR` | 运行 542 项 EventLab CTest、PTX 地址测试以及旧 Region、Tile 录制回放。 |

单独回放参数矩阵的一个样本可运行以下命令。第三个命令重新计算覆盖参数下的结果，输出 `exact_replay=false`。

```bash
gpu-ra-host-cli bridge-run session.json sample.json > record.json
gpu-ra-host-cli bridge-replay record.json
gpu-ra-host-cli bridge-replay record.json override.json
```

平台的 Region 和 Tile 用 `gpu-ra-host-cli replay --trace DIR`，PTX 介质记录用原构建的 `gpu-ra-ptx replay --trace DIR`。批量推理和 PTX 运行在每个用例前检查 GPU 计算进程和利用率，忙时写入 `resource-deferred.json` 并退出 75，以便先运行独立的 CPU 实验。
