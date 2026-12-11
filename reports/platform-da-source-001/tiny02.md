# Model-selected immutable weights on a real GPU — tiny02

- Code commit A: `a99261dc0638e022629c775d8e4ee9c6e2b70a6a`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/tiny02`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `7d8307b51573b01508131eb97db0dcb372ce64a51c2abfd4a4a9af27301cf1de`

TinyLlama 改用非零错误权重后能检出输出差异。RAM 和 SSD 的 embedding、两步完整 logits、有效 KV 和 token 均与原生逐字节一致。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
