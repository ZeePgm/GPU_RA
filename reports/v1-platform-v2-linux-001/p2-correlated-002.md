# GPU_RA platform V2 Linux SM89 — p2-correlated-002

- Code commit A: `78dde8c1b2e98f26aec68d364450ac7c00e16e5e`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-correlated-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `4b6d5ddf268ce6fb77ccea3b56d26fcbf3891ebe498c471d38fdb38578ce1f38`

All six frozen Linux P2 cases passed. With GPU activity assigned by actual CUDA API correlation and the verified CUPTI mapping retained through driver teardown, M0 S-E completed 1440 tiles, 32 cold reads and 1408 ready reuses. Base and 32 observed delayed device releases both measured 18384406104 target ps. M0 S-D3 independently passed its two native witnesses, calibration, two parent reads and both hold checks. The previously failed calibration and collector candidates remain sealed.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
