# Windows SM120a vLLM r1 平台接入验收 — stock-sm120a-004

- Code commit A: `d97b84550035514c96a1688a87375eec52aaf928`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/stock-sm120a-004`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `8f7140ef2429f99636a43b083fd2c1adcd93e8eb52be3d9c5e08fe2854062e34`

真实 vLLM stock 请求完成。保存 Prefill 和 Decode 的 ATen/GPU 消费者、embedding、完整 logits、有效 KV 和采样 token。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
