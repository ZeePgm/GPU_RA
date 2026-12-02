# Windows SM120a two-weight platform validation — win-region-workspace-001

- Code commit A: `f02c09309d555ee2fe15d481106afb3d05ce14f7`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-win-subset-001/win-region-workspace-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `89e68a01bb287bbe0bd56eaec9086197ed2f7a486d7e36212aa0e9ba13a62837`

保留首版二进制、模型、输入及 TF32 设置，固定 CUBLAS_WORKSPACE_CONFIG=:4096:8。三次正式采集和基准及延迟组均通过数值核对。两个阶段各有一次父读，该次冻结表的两组目标时钟均为 21612759604 ps。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
