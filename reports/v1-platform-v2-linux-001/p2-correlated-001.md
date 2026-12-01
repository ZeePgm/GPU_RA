# GPU_RA platform V2 Linux SM89 — p2-correlated-001

- Code commit A: `bb252a57914bf7c62a188851dd7950715322f523`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-correlated-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `6884f7728cfc38a41120820e1cd5ee22844d0b639c4d67bf7a97fab9492d5038`

The PTX clock contract passed. The new CUDA-callback collector process terminated with SIGSEGV (exit 139) in the short collector fixture and in the two model calibration attempts. The dependent short tiled profile was blocked. No model target time was accepted for this build. Earlier successful region and short probe runs remain sealed.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
