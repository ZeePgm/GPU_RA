# Platform matrix adapter — windows-002

- Code commit A: `8534feefd5dbf608d71493b2ca07cf748947b907`
- Base: `main` / `21568c83074a3edaf273ff798187ab5ba7c8ec0b`
- Run: `v1-platform-matrix-001/windows-002`
- Process status / exit: `completed` / `0`
- Author verdict: `passed`
- Data manifest SHA-256: `d7d20dde832864c25ace330480a88557588dd11b82b70c2de795d5292fa3e689`

统一入口运行 Qwen 44-token 短例，同构建原生、结果、记录的 151,936 个 logits 逐字节一致，均返回 32。4,608 个介质子请求结束后释放 3 个矩阵；离线逐段重算匹配，计算 6,062,728,000 ps，等待 491,949,906 ps。复用绑定计算表的无诊断入口为 25.035 s。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
