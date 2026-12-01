# GPU_RA platform V2 Linux SM89 — p4-m1-torch-001

- Code commit A: `395c280a8fccd1a96f7ed7051ebc0b308c2af7a4`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p4-m1-torch-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `0a205427c2576e4e6957de4d9d029aede6543451f4ad15e56b350fa236a8df02`

All six Linux P4 cases passed. M1 live reads served 6176/6145 distinct pages. The 2880 M1 embedding tiles produced 33 cold pages and a valid 45178484326 ps target. Two region parent reads produced 42655935212 ps. Both F1 batch shapes matched complete native outputs, the delayed batch-one trace replayed independently, and both missing-ticket attempts refused the first selected read.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
