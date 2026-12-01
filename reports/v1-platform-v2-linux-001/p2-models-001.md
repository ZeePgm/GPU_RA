# GPU_RA platform V2 Linux SM89 — p2-models-001

- Code commit A: `0a7da76cc9dad8729f6c9277fc425a5f7d624572`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-models-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `d9db13d6ba0e2a094a84332fc716a3dc7a3d1902ffe45c3c5a83115e50c8bdff`

The complete M0 S-D3 region model passed on the fixed TF32=0 reference, including both epochs, full numerical witnesses, two parent reads and equal target/semantic hash under base and 20 ms holds. M0 S-E PTX native audits matched, but calibration rejected an invalid CUPTI activity interval and produced no accepted model target result. Preserve both case verdicts and the failed run.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
