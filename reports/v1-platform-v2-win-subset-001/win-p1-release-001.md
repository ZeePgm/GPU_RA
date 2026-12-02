# Windows SM120a two-weight platform validation — win-p1-release-001

- Code commit A: `f3858d66af2876444b8e91e08a63726f36747753`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-win-subset-001/win-p1-release-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `653af239df8fe4b65102b34a89b19e2eacdfcfc73a1b01a57c44be435a047fc2`

最终候选的 PLAT-P1-M0-W 通过。选定 blk.10.ffn_gate.weight，prefill 与 decode 各服务 1,536 个预期页，请求排空，完整 logits 和 KV 与本机原生参考逐字节一致。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
