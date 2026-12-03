# Windows SM120a vLLM r1 平台接入验收 — short-sm120a-001

- Code commit A: `aeba7777f2b3ba7cc2a3865b2483f4d71a44a92d`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/short-sm120a-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `f12ae45b8f9cb09db340105f0fbb982d50ca76424eefba3d31b2bf7138ffd200`

未插桩预热在跨 Windows CUDA 运行时查询宿主函数属性时返回 invalid resource handle，尚未取得有效短测。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
