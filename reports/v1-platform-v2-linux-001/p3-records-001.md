# GPU_RA platform V2 Linux SM89 — p3-records-001

- Code commit A: `bc5d008d79b0169b66c41078e0890c09704fea72`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p3-records-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `8fdd4389ed56ac9efe3ec117eae8985fcfe28cc5d0642a60fbfa3e440ae6f41c`

Four of five cases passed, including real live PTX record/replay, Region record/replay, ABI and negative evidence validation. The M0 target PTX base refused the calibrated plan with PROFILE_BOUNDARY_MISMATCH; its record/replay remains unqualified in this run.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
