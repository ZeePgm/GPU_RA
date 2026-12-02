# Windows SM120a two-weight platform validation — win-p2-release-001

- Code commit A: `f3858d66af2876444b8e91e08a63726f36747753`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-win-subset-001/win-p2-release-001`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `324f44ef1bf294f505941259783e468fa6206994205357de477c5e8f3f609207`

最终候选的 PLAT-P2-REGION-W 和 PLAT-P2-PTX-W 均通过。区域门控两次父读，基准与 20 ms 延迟组目标时钟均为 18626507604 ps。embedding 的 1,440 个 tile 产生 32 次首次读和 1,408 次复用，两个组的目标时钟均为 20030188104 ps。两项的完整 logits 和最终 KV 均与各自匹配的本机原生参考逐字节一致。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
