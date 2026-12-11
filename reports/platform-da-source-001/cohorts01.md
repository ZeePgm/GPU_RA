# Model-selected immutable weights on a real GPU — cohorts01

- Code commit A: `02bbd19a4c531e5126722c9e7d2d4630c3693a8e`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/cohorts01`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `261beed03819afd7092f703c7542ecfb618f430e387d3c418bdef5d617f2ee8d`

核心按原参数校验拒绝 MOCS=32，中止该组配置。有效对照使用 MOCS=1 和 256，另开 cohorts02。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
