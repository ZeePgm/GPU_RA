# GPU_RA platform V2 Linux SM89 — p2-tile-probe-002

- Code commit A: `f54cdd9bec35e5c49845df63cf062ba52b4c7fec`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-tile-probe-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `788389b43908848531ddcb33ef29621c2fdf02652205dc1424e8300cfe2517ed`

All three selected cases passed. The repaired compiler argument map allowed the native and gated 192-single-warp-tile probe to run on SM89. Base and delayed publication retained identical complete conversion output and target clock, with two physical page requests and successful negative admission/fault fixtures.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
