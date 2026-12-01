# GPU_RA platform V2 Linux SM89 — p2-collector-001

- Code commit A: `9c729444b61d48c6575f602f0bd34a3b29c9f495`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-collector-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `d4064c963dcf1549891044999fd56fb41b3fc9a559e18a4f8ff2120bfb0f8f3a`

Linux PLAT-P2-COLLECTOR passed the 25000 ps union, real nonempty then empty activity windows, four precise rejection cases and the independent shared-library dependency inspection. Existing first-use and explicit native calibration both ran the migrated matrix engine on M0 with matching numerical witnesses and verified local CUPTI provenance.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
