# vLLM Linux SM89 platform acceptance r1 — calibration-sm89-002

- Code commit A: `05629f8957a7901deb8c15937365fa8a203bdec8`
- Base: `feat/Platform` / `372ccbe5ce3b232faa715169b58cb393e50c4bb2`
- Run: `platform-vllm-001/calibration-sm89-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `3c96ba45721e633edfb21328ab383b325af69fa78aedacfa92820c720d392b52`

One uninstrumented warmup and three CUPTI requests yielded a model-specific frozen profile with 2120 rows.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
