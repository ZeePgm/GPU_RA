# Windows SM120a vLLM r1 平台接入验收 — modules-sm120a-002

- Code commit A: `d7b94d5f240344e22b3238630c0af6ae53ebdf1f`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/modules-sm120a-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `c3d9cbe77d54dea9630d110168a386464d494fde3754590a74ab997a36e13a2a`

从两份最终 PE 各提取并核对唯一对应设备映像，独立重建了权重 load 的 PTX 改写。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
