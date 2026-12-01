# GPU_RA platform V2 Linux SM89 — p0-repeat-zero-001

- Code commit A: `2c4f832bd9f242970175fa322c944e776a9735d6`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p0-repeat-zero-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `d4e31f1cc37bf2fa12b91f22b7c9c65d314c31b3c10c21428b1f7190355a1d1d`

The TF32=0 repeat on the same candidate reproduced the primary zero arm byte-for-byte for complete prefill logits, decode logits and serialized KV. This repeat checks within-setting reproducibility only.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
