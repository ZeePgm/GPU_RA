# GPU_RA platform V2 Linux SM89 — p2-tile-probe-001

- Code commit A: `615cb7942cc9616ec0a0d8e22162621b80ffb5df`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-tile-probe-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `9c06d87c0252f0f43022a53308950068bb425e315851ab2a68affc1a1a2940ac`

PLAT-P2-COLLECTOR and PLAT-P2-PTX-CLOCK passed, including all 22 prescribed PTX negative contracts. PLAT-P2-PTX-PROFILE rejected its preplan before GPU samples. Compiler gate-map parameter indices were still JSON numbers at the canonical semantic identity boundary. Preserve the failed run and use a new candidate/run after correcting the conversion.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
