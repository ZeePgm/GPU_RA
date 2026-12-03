# Windows SM120a vLLM r1 平台接入验收 — replay-sm120a-004

- Code commit A: `d97b84550035514c96a1688a87375eec52aaf928`
- Base: `feat/Platform` / `248476ef549f8982c10aef41f8c097f65f76ea19`
- Run: `platform-vllm-win-001/replay-sm120a-004`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `92438c672ae68b10c90fb25f4dece97074d8166a7c54a421ea822a4c4ee407fa`

公共入口回放 base 与 hold；篡改头部与删除完成事件的副本按各自错误码被拒绝。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
