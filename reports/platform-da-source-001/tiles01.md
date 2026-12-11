# Model-selected immutable weights on a real GPU — tiles01

- Code commit A: `c5d04612b5243db57473c579334295c14191668f`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/tiles01`
- Process status / exit: `failed` / `75`
- Author verdict: `inconclusive`
- Data manifest SHA-256: `dbfd5741826c4888f227838050f4af382d88ccf8aa470683bc936d59567e97a9`

timing-only 和 RAM 各完成 192 个 tile、6144 次实际读取，原生数值对齐，目标耗时均为 268,724,653 ps。SSD 组开始前检测到另一个计算进程，GPU 利用率为 100%，资源守卫退出 75。该运行未取得 SSD 结果。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
