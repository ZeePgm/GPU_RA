# GPU_RA platform V2 Linux SM89 — p1-stable-002

- Code commit A: `4d6d29e325928ccada816089376581c540a686e5`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-linux-001/p1-stable-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `d392aba2e4ff8db789eb949960dd712280629a1b9bf0430535bdf47195214d1b`

Final paired CUDA builds passed all four P1 scope, hook review, admission and M0 live model cases. The uncontrolled selected marker was refused before submission, the unselected control actually submitted, and both model phases matched the fixed-TF32 native witnesses.

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
