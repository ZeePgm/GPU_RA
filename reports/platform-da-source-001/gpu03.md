# Model-selected immutable weights on a real GPU — gpu03

- Code commit A: `c5d04612b5243db57473c579334295c14191668f`
- Base: `feat/Platform` / `1e37889966f6cfa6e246bb5a27baec7526711afe`
- Run: `platform-da-source-001/gpu03`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `45a4f94d54a924ff4ed79647e3dc00955f10a20f6b75c270730c643c299dbae2`

用支持多对象的最终公共数据目录重测 7 组 CUDA 依赖读取。选源回放、7 次门控及完整投影均通过；每组复制 28,672 字节。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
