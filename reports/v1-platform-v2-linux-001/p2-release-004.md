# GPU_RA platform V2 Linux SM89 — p2-release-004

- Code commit A: `551b417c56f0497e90b396008afa43b70f29f8ed`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-release-004`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `26c306e542a9edb9dc8f0887393595b6311cc9472a32a4daa6026980b4ffeda0`

All six P2 release cases passed. All 22 PTX negative probes returned their catalog codes, including NATIVE_BASELINE_UNSTABLE. The short GPU tile probe and both M0 models matched their numeric witnesses. Embedding base and delayed READY had an identical 18450476104 ps target, with 32 physical not-ready CUDA events in the held leg.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
