# GPU_RA platform V2 Linux SM89 — p4-release-002

- Code commit A: `e66c9234e720c69e756186ec06cdd8d73a027fd9`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p4-release-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `686faed29f43b3bdea9c338f3666ba132cb9f6efbe9d8e9547d19891154b0215`

All six final P4 cases passed on the release products. M1 live served 6176/6145 pages; embedding target was 45242540326 ps (2880 tiles, 33 cold) and region target was 42662084212 ps (2 parents). PyTorch batch one kept 338302604 ps across base, held, recorded and independently replayed execution. Batch eight produced 169359302 ps with one parent. Direct and alias missing-ticket reads were rejected before forwarding.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
