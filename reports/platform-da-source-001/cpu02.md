# Model-selected immutable weights on a real GPU — cpu02

- Code commit A: `49ca46194d98e1fd5df71d78b1f1c5abb38415d2`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/cpu02`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `87cd8be73a30b33de907646e38027b518bd4247d758058febba2ed36af3fb705`

最终公共数据目录通过同一 CPU 验收。新增 RAM 与 SSD 隔离用例在复用同一通道命令号、替换同一缓存槽后读回两个对象的正确版本，校验尾部 32 字节补零及重叠拒绝。部分请求拒绝后合法请求可继续。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
