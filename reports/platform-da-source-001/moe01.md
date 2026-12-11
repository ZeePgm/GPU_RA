# Model-selected immutable weights on a real GPU — moe01

- Code commit A: `a99261dc0638e022629c775d8e4ee9c6e2b70a6a`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/moe01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `738d2787fda149bb013cb99a876055454b71e0a5f931c1cabf49001addf6ce0d`

vLLM 实际选中第 0 层专家 30，预填充命中一次，解码命中零次。RAM 与 SSD 在选中算子、完整 logits、有效 KV 和 token 上均与原生相同；错误权重改变了专家输出、logits 和 KV。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
