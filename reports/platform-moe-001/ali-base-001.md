# OLMoE Linux selected expert W2 projection — ali-base-001

- Code commit A: `f7a13fbcf3c851d28965c371e32ddc2122d9aae9`
- Base: `feat/Platform` / `5ce17ec6b9904e0a86e0b48a93085ae29c6846f3`
- Run: `platform-moe-001/ali-base-001`
- Process status / exit: `completed` / `0`
- Author verdict: `failed`
- Data manifest SHA-256: `056f0173e134559c82a70bf0915d40e913a8dde4acce08b203db4cd567e1dab4`

完整模型进程正常结束，但选中范围为四页，实际执行了八次初始化 WRITE（含四页填充），不满足初始化边界。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
