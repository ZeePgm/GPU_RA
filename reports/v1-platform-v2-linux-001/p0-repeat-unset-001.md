# GPU_RA platform V2 Linux SM89 — p0-repeat-unset-001

- Code commit A: `2c4f832bd9f242970175fa322c944e776a9735d6`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p0-repeat-unset-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `5de2c72a671bb6d370e9dff6669a43e6bad900401c9cd123225a373a79974aef`

The TF32-absent repeat on the same candidate reproduced the primary absent arm byte-for-byte for complete prefill logits, decode logits and serialized KV. The reversed execution order preserved the cross-setting numerical mismatch.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
