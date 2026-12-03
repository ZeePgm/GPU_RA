# Windows SM120a vLLM r1 平台接入验收 — stock-sm120a-002

- Code commit A: `18e4b5611a5a360a38e65b38266a8a7021876b5e`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/stock-sm120a-002`
- Process status / exit: `failed` / `-1`
- Author verdict: `failed`
- Data manifest SHA-256: `d1342e8cb8efd0ee879cb3e589cb165d28ba16420e323fa570e153beaa879b07`

单机 worker 选到虚拟网卡的 198.18.0.1，TCPStore 套接字连接失败并持续重试。结束该次子进程以保留启动失败记录，未执行请求。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
