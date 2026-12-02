# Windows SM120a two-weight platform validation — win-region-recheck-001

- Code commit A: `f02c09309d555ee2fe15d481106afb3d05ce14f7`
- Base: `main` / `082e41bfc3926e6d0085b4c37ed01ca15c4359a4`
- Run: `v1-platform-v2-win-subset-001/win-region-recheck-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `e511b0d5d40090b5bf9b0fa772eb376e0500d85194165e5e6110e4bafe41456b`

使用首版二进制与相同输入复测区域用例，默认 cuBLAS 工作区下的原生正式采集再次发生 logits 逐位差异，成本冻结中止。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
