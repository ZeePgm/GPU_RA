# Windows SM120a vLLM r1 平台接入验收 — stock-sm120a-003

- Code commit A: `d7b94d5f240344e22b3238630c0af6ae53ebdf1f`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/stock-sm120a-003`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `10729b96c14f8cb9eea1f98ee84e9bbd2869ee95afb49dcc70b9bc1385be1f04`

worker 建立回环通信后，框架默认显存预留 92% 超过启动时空闲显存，启动检查拒绝。未执行模型请求。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
