# GPU_RA platform V2 Linux SM89 — p2-stable-003

- Code commit A: `1b360d955ce7a99b9dfecc67fef4c64ed3762a2a`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-stable-003`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `adfdb630f3026d8aa4e09ea7a407a792008ea8666b738ea8349b5ad0c8d74b65`

Both M0 target models including delayed publication, the region clock suite and the CUPTI collector passed. The PTX CPU negative fixture supplied a malformed native sample without collector_enabled, so the expected NATIVE_BASELINE_UNSTABLE rejection was not tested and the short probe prerequisite was blocked. Preserve this attempt.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
