# Model-selected immutable weights on a real GPU — cross01

- Code commit A: `2e4fea41c5c76dec526eb374da6fcf817c6c8d80`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/cross01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `27a10a8480cf147a161afbb00a09be49ab9a86714807e4af841ab380d229aa03`

从同一份 GPU 基准记录出发，只改有效 HBF 配置或 remap，在 CPU 上独立生成慢 sense、16 通道 64 B、16 通道 4 KiB 三组结果。每组 7 个父请求、448 条选源记录、逻辑到达、完成和计数全部对齐各自已封存的真实 GPU 运行。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
