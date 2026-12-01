# GPU_RA platform V2 Linux SM89 — p2-region-clock-001

- Code commit A: `e8d1215cdfc373d0b0aff162a52ec03a894f7960`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-region-clock-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `5958cead92a47882386933f6458936ed15a49ab08f2f5a3f3dc0b86f00bd4495`

Linux PLAT-P2-CLOCK passed C01 through C04. C01 gives exactly 100000 ps. The EventLab region fixture gives 464444 ps including 30000 ps of compute. The fixed host hold preserved target semantics. This run covers the region clock fixture.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
