# Model-selected immutable weights on a real GPU — weights01

- Code commit A: `ee3df23aca686f91f061b5b36aaeccdabdca366a`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/weights01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `50a83923be0a3de631ec9dde2b0bb1ce35043699927632af8d9b7cfc60a11689`

从 OLMoE 已登记的 BF16 权重分片读取第 0 层专家 30 的 W2 前 8 行并转为 FP16。16,384 字节的选区用作 GPU 参考，并与 vLLM 实际分配逐字节匹配。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
