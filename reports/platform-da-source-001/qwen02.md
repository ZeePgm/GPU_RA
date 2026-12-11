# Model-selected immutable weights on a real GPU — qwen02

- Code commit A: `c5d04612b5243db57473c579334295c14191668f`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/qwen02`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `18da095fdeb023a409e93ed85e92c4a4a899f9ff7a0abb7c8c2d0d5ca6301a9b`

同一 Qwen3 适配器二进制只更换选区配置。起始行 17 的 3 行共 18,432 字节，两个介质恢复原生两步投影、完整 logits、token 与 KV 位置。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
