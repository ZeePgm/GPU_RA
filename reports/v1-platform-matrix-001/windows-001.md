# Platform matrix adapter — windows-001

- Code commit A: `2ea99885aa7a9df0ae442326479b429064b4e21c`
- Base: `main` / `21568c83074a3edaf273ff798187ab5ba7c8ec0b`
- Run: `v1-platform-matrix-001/windows-001`
- Process status / exit: `failed` / `1`
- Author verdict: `failed`
- Data manifest SHA-256: `f5db8d15d68c00d8acf7479be7ecbb7dd78468595e8b8a083d3855c7004c134e`

原生 CUPTI 计算表采集遭遇 Windows 访问异常 0xC0000005，未生成参考 logits。检查发现首次 cuptiActivityGetNextRecord 的前序记录指针未初始化。保留失败现场，修复后采用新构建和运行。

Traceability checks do not replace scientific acceptance. Commit this report separately; its code reference remains A.
