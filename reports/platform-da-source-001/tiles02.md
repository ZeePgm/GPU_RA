# Model-selected immutable weights on a real GPU — tiles02

- Code commit A: `189a52912a7774428f272b4457a76aad2902de6a`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/tiles02`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `4c95d75b05f822d70ae3ec59c8ba86f9a19de2352607cca610e3dff790169764`

生产 getrows 单 warp tile 按匹配的原生 CUPTI profile 在 timing-only、RAM 和 SSD 中完成。192 个 tile、6144 次实际读取、128 次冷请求及 64 次复用均通过，受控输出与原生切分和未切分结果逐字节相同。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
