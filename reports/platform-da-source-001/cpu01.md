# Model-selected immutable weights on a real GPU — cpu01

- Code commit A: `8193e82b457104388cc7ca8a3e5588d93296f56b`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/cpu01`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `2736bb1b89d0d40a05c3b8f869cb72a577cdf8cdac82330c53043e44802b1e51`

RAM/SSD 读回 byte ramp、跨页和合并子请求均正确。关闭观察输出和关闭 sink 的逻辑时序一致。缓存槽 1/2/4、Host 校验失败、取消、旧版本保留及 1 ps 篡改拒绝均通过。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
