# Offline verification under the interpreter frozen for this vLLM execution.
$ErrorActionPreference='Stop'
$lock=Get-Content -LiteralPath $env:GPU_RA_VLLM_ENV -Raw | ConvertFrom-Json
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $lock.python.path).Hash.ToLowerInvariant() -ne $lock.python.sha256) {
    throw 'Interpreter differs from the recorded vLLM environment'
}
& $lock.python.path -B (Join-Path $PSScriptRoot '../tests/vllm/acceptance.py') @args
exit $LASTEXITCODE
