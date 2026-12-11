# Configured multi-channel HBF and external weight delivery — ptx03

- Code commit A: `8ec1fcdc022f0454d4346fe901bfc5de5738e133`
- Base: `feat/Platform` / `87d5bbedb8f764b214261b01d6119167435a789c`
- Run: `platform-hbf-integration-001/ptx03`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `88a09f41ea4942352dd7c6566e11d369d61913c96b288f290a94b1b059bd6bbe`

真实 CUDA 在 4 KiB、64 B、32 B 门控下录制 6、384、768 个请求。隐藏 GPU 的回放逐条匹配并达到相同完成时刻。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
