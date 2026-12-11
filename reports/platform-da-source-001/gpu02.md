# Model-selected immutable weights on a real GPU — gpu02

- Code commit A: `04d40ec945c1dee21494c1abb0b6f688836236a1`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/gpu02`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `564f35e439f33d5f2a5287e31dce34dd2f17fb93844f69c187db7bef704e0c2e`

OLMoE 四页选区在 7 组条件下完成真实 CUDA 依赖读取。7 次读取的字节和投影均与原生一致。延迟 Host 通知或 H2D 前供数只延长执行墙钟，RAM/SSD 目标耗时均为 194,643,550 ps。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
