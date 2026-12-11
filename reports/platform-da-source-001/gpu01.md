# Model-selected immutable weights on a real GPU — gpu01

- Code commit A: `ee3df23aca686f91f061b5b36aaeccdabdca366a`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/gpu01`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `2e8ee632513fbc8af69acf9fd99b5316261ab57d1195a2d2fcbfeb6083e40d6a`

CUDA 门控库未导出 ra_gate_close，科学程序在装载接口时退出；已另开 gpu02。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
