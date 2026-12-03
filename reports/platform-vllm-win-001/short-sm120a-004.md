# Windows SM120a vLLM r1 平台接入验收 — short-sm120a-004

- Code commit A: `d97b84550035514c96a1688a87375eec52aaf928`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/short-sm120a-004`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `1afe34ceef19ec3d596f58d677d6da371676e23664ffe9eabf115f9bf1d718cc`

本机两行 GPU fixture 验证 192 tiles、6144 次有效读取、2 个冷页和 190 次复用；校准、门控与错误拒绝见回执。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
