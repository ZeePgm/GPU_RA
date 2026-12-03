# Windows SM120a vLLM r1 平台接入验收 — modules-sm120a-001

- Code commit A: `6c4f708897f48622790c5375ea6a83bf4ac2dfb3`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/modules-sm120a-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `09722e0cb13af1d2296995a0699e51b68d8784af6da9bbe90e1717f00dbad1d3`

从两份最终 PE 各提取并核对唯一对应设备映像，独立重建了权重 load 的 PTX 改写。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
