# OLMoE Linux selected expert W2 projection — ali-cost-replay-001

- Code commit A: `fec59c99805a38cb5ec475d90c73d5d8a48ee537`
- Base: `feat/Platform` / `5ce17ec6b9904e0a86e0b48a93085ae29c6846f3`
- Run: `platform-moe-001/ali-cost-replay-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `f6d9ed050298259ed8b0900478de984d3c0df3bed3be23db199f4944e84752d9`

派生副本生成器把 header/footer 复制到新目录后再次使用只创建写入，FileExistsError 在调用回放前触发。保留本次失败；原始记录未变。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
