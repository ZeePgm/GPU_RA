# Windows SM120a vLLM r1 平台接入验收 — stock-sm120a-001

- Code commit A: `aeba7777f2b3ba7cc2a3865b2483f4d71a44a92d`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/stock-sm120a-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `b163904c707f677b98b701b8574537e34d9017e55753aeed16c54098569ecd15`

原 xgrammar 原生库无法在冻结的 TVM FFI 0.1.9 下加载，未进入模型请求。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
