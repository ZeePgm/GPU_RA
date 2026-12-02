# vLLM Linux SM89 platform acceptance r1 — legacy-sm89-001

- Code commit A: `bcd6d870ac4861a1cef15b9719a1e21a13361e45`
- Base: `feat/Platform` / `372ccbe5ce3b232faa715169b58cb393e50c4bb2`
- Run: `platform-vllm-001/legacy-sm89-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `30de6c31285805da8a663142d672f885e9bb479158725b38987e4eb84d4a26a0`

The legacy smoke front end could not compile without the two published ELF SONAME defines. No model or fixture was launched.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
