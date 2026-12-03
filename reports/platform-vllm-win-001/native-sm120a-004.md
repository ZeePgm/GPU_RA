# Windows SM120a vLLM r1 平台接入验收 — native-sm120a-004

- Code commit A: `d97b84550035514c96a1688a87375eec52aaf928`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/native-sm120a-004`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `975d5b8e0f2184d7c3b6c91cd1ef4238d84274c7bc4b12e89a7cda53874b43a3`

真实 worker 使用同源未插桩模块完成两阶段请求，保存未插桩参考和实际模块身份。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
