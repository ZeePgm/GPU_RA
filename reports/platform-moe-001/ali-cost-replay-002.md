# OLMoE Linux selected expert W2 projection — ali-cost-replay-002

- Code commit A: `e5adbf9c2ee3ee50fb9ba4f3299094443493449b`
- Base: `feat/Platform` / `5ce17ec6b9904e0a86e0b48a93085ae29c6846f3`
- Run: `platform-moe-001/ali-cost-replay-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `a4d826d7142aa9c4c5fc89221e89886e971c1a28b5181217ca0391b9cd72d8a4`

在有效派生容器中将首个冻结计算窗口增加 1 ps，完整事件分块不变。公共 Host 回放明确拒绝 PROFILE_BOUNDARY_MISMATCH；原始 header、footer 未改变。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
