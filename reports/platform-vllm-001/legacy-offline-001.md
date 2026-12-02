# vLLM Linux SM89 platform acceptance r1 — legacy-offline-001

- Code commit A: `874fb6d9f2c6b7fa00a0ca79f304325d8b711f6a`
- Base: `feat/Platform` / `372ccbe5ce3b232faa715169b58cb393e50c4bb2`
- Run: `platform-vllm-001/legacy-offline-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `2b6d12a11e920d900ffe234f27dee717c148f1fa53e2cf8c6ab73c03a2ebca52`

Verified the relinked legacy GPU and F1 outputs from legacy-sm89-002 and reproduced the original REGION and live PTX replay receipts with their respective clock semantics. CPU only.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
