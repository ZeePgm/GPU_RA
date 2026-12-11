# Configured multi-channel HBF and external weight delivery — inference01

- Code commit A: `8ec1fcdc022f0454d4346fe901bfc5de5738e133`
- Base: `feat/Platform` / `87d5bbedb8f764b214261b01d6119167435a789c`
- Run: `platform-hbf-integration-001/inference01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `28f7b0d5479e208fbbf5423b1a145904e9fc9b514c236477d9d5c92ec33b83ee`

Qwen3-0.6B 的四种模式生成相同 token 12 和 607744 字节 logits。RAM 和 SSD 各向 GPU 交付 18874368 字节真实权重。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
