# vLLM Linux SM89 platform acceptance r1 — acceptance-offline-001

- Code commit A: `f95c6af81e6a5aaca7420bc95d0ee48cc0ddbc64`
- Base: `feat/Platform` / `372ccbe5ce3b232faa715169b58cb393e50c4bb2`
- Run: `platform-vllm-001/acceptance-offline-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `7a54888df873241713b7cb8c9b62e3db250166d206ae04b5efb8eea936848cbc`

45 of 46 scientific subchecks passed. C05 assumed the same stock kernel at both shapes; Decode actually used indexSelectSmallIndex. The original two dispatch and GPU receipts are preserved.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
