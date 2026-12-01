# GPU_RA platform V2 Linux SM89 — p3-stable-002

- Code commit A: `3487c8e9f401399586782a10c014d4e4c2b86e8a`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p3-stable-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `dc413275c803a14bfda7fa2e4d18aca6d2ee839c07f9860ef70c60a4e7c11fa2`

All five P3 cases passed on the target Linux GPU and independent host. The M0 embedding target matched in result, recorded execution and CPU EventLab replay at 18173877104 ps, with 13286 semantic events and complete hashes. ABI, live page and region replay, and all corruption negatives passed.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
