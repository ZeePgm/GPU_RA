# Configured multi-channel HBF and external weight delivery — tiles01

- Code commit A: `8ec1fcdc022f0454d4346fe901bfc5de5738e133`
- Base: `feat/Platform` / `87d5bbedb8f764b214261b01d6119167435a789c`
- Run: `platform-hbf-integration-001/tiles01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `3b26e60db9bc3ee0127360201f5a38bd9a478a999b33d97166d4d081827151a9`

192 个 Tile、6144 次真实 F16 加载和 128 次 64 B 首次触碰得到预期结果，三种模式输出与原生整行和切片逐字节相同。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
