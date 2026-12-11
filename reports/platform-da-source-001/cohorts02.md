# Model-selected immutable weights on a real GPU — cohorts02

- Code commit A: `d29f09341de777afb83f6e6845b7abf67a1625fa`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/cohorts02`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `897da599309fb3a3effd3eae90942102d9896f8b4c5b8f50aa83ba88448f7297`

上游 serial 和 parallel CUDA 程序分别核验 128 个结果。共同工作负载的构造 32 B sector 请求在 MOCS=256 时，将 MSHR 从 2 提高至 16，串行建模区间不变，并行从 240,019,138 ps 降至 120,011,138 ps。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
