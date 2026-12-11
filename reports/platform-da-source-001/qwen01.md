# Model-selected immutable weights on a real GPU — qwen01

- Code commit A: `d29f09341de777afb83f6e6845b7abf67a1625fa`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/qwen01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `7b19afdb3365f1e4aa69132c2e0319791011072e7c6b772dcb1d438f55e3d514`

llama.cpp 实际 Qwen3 投影的前 4 行使用 24,576 字节。RAM 与 SSD 的两次算子输出、每步 151,936 项 logits、token 和 KV 位置均与原生一致，错误权重改变了两步 token。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
