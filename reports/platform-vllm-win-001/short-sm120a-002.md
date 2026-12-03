# Windows SM120a vLLM r1 平台接入验收 — short-sm120a-002

- Code commit A: `18e4b5611a5a360a38e65b38266a8a7021876b5e`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/short-sm120a-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `8ae4f2ca4db94d3d35ebafab349bc38c77474ade0213ee30dd7c28e053b0b915`

本机两行 GPU fixture 验证 192 tiles、6144 次有效读取、2 个冷页和 190 次复用；校准、门控与错误拒绝见回执。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
