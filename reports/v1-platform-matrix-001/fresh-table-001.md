# Platform matrix adapter — fresh-table-001

- Code commit A: `1cc01c7468b4444f6e76def0e5f63b28c97e0c0d`
- Base: `main` / `21568c83074a3edaf273ff798187ab5ba7c8ec0b`
- Run: `v1-platform-matrix-001/fresh-table-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `7553eaabf7a8921acaa3de00765a87439cd0a02ed71d573e94e7ed58fdd45be4`

首次从已安装入口调用 matrix，无计算表、诊断或输出目录。在同一进程内以 524.596 ms 自动采集 2,259 段 CUPTI 表，随即完成 4,608 个子请求和三个矩阵放行，正常返回 32，入口墙钟 25.814 s。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
