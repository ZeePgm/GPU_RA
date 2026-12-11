# Model-selected immutable weights on a real GPU — tiny01

- Code commit A: `2ab118223c7e23913e8d70d3ccff790f90a60743`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/tiny01`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `9b914ba51e9d7fd9516bcc7c58954e6bcaacbecb303bda451971fcaa5c3575d0`

TinyLlama 原生、RAM 和 SSD 数值对齐。首轮故意清零的选区本身只有有符号零，完整 logits 与 KV 未产生预期变化，负对照判失败。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
