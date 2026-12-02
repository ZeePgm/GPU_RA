# vLLM Linux SM89 platform acceptance r1 — calibration-sm89-001

- Code commit A: `fd00adab8da451462aaee5329117a41633e6e2ae`
- Base: `feat/Platform` / `372ccbe5ce3b232faa715169b58cb393e50c4bb2`
- Run: `platform-vllm-001/calibration-sm89-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `a6fc521badbf59e1ff4f3e0c12c26783a62c1e39f70760b0d66ae38a637ed426`

One uninstrumented warmup and three CUPTI requests yielded a model-specific frozen profile with 2120 rows.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
