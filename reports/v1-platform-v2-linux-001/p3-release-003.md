# GPU_RA platform V2 Linux SM89 — p3-release-003

- Code commit A: `d2ab60d43e0f8122305205373f240b6dc5dab94c`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p3-release-003`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `04503014f01f48e96dac99cff6739b801ec622ccb9104122b596dd1bdc17ea34`

All five release P3 cases passed. Live PTX replay reconstructed 3072 page requests in 213 actual cohorts at terminal tick 1635694227 ps. M0 embedding and region matched result, record and independent replay at 18450610104 and 16832603604 ps respectively, including all semantic hashes. ABI and 21 evidence negatives passed.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
