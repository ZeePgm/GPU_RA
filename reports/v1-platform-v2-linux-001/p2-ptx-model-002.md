# GPU_RA platform V2 Linux SM89 — p2-ptx-model-002

- Code commit A: `a4dcd20d329403acd93e4ab247867e51b0bea295`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p2-ptx-model-002`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `66a6388444ac575e0ad5891e73cbfd986881638c3fe6391fcfa594d53f7fca50`

Both native M0 S-E reference runs matched exactly. On the calibration path CUPTI delivered concurrent-kernel record correlation ID 76319, with positive duration 1408 ns but a GPU start timestamp 76 ns earlier than the separate host window marker. The strict collector refused it. No frozen cost table or controlled M0 PTX target was accepted.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
