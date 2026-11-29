#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$Entry = (Join-Path $PSScriptRoot '../build/install/gpu-ra.ps1'),
    [Parameter(Mandatory)][string]$Output,
    [string]$Model,
    [ValidateSet('ptx', 'matrix', 'publish')][string[]]$Methods = @('ptx', 'matrix', 'publish')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$entryPath = (Resolve-Path -LiteralPath $Entry).Path
$outDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $outDir) { throw "Choose a new verification directory: $outDir" }
[void](New-Item -ItemType Directory -Path $outDir)
function Invoke-Adapter([string]$Name, [string[]]$Arguments) {
    $log = Join-Path $outDir "$Name.log"
    $lines = & $entryPath @Arguments 2> $log
    if ($LASTEXITCODE) { throw "$Name failed. See $log" }
    $value = ($lines -join [Environment]::NewLine) | ConvertFrom-Json -AsHashtable
    if ($null -eq $value) { throw "$Name returned no JSON result. See $log" }
    $value | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $outDir "$Name.json") -Encoding utf8NoBOM
    return $value
}
function Assert-Check([bool]$Condition, [string]$Reason) {
    if (-not $Condition) { throw $Reason }
}

$caps = Invoke-Adapter 'capabilities' @('capabilities')
Assert-Check ($caps.default_method -eq 'ptx' -and $caps.default_mode -eq 'result') 'Unexpected defaults'
$probeTrace = Join-Path $outDir 'protocol-trace'
$probe = Invoke-Adapter 'protocol' @('check-protocol', $probeTrace)
$replayed = Invoke-Adapter 'protocol-replay' @('replay', '--trace', $probeTrace)
Assert-Check ($probe.status -eq 'passed' -and $probe.trace_complete -and $probe.empty_epoch_rejected -and $probe.erroneous_session_rejected) 'Page protocol validation failed'
Assert-Check ($replayed.status -eq 'passed' -and $replayed.drained -and $replayed.requests -eq 6 -and $replayed.epochs -eq 3 -and $replayed.model_end_ps -eq $probe.final_model_ps) 'Protocol trace differed on replay'
$checks = [ordered]@{ protocol = 'passed'; protocol_requests = $replayed.requests; methods = [ordered]@{} }
if ($Model) {
    $modelPath = (Resolve-Path -LiteralPath $Model).Path
    foreach ($method in $Methods) {
        $extension = if ($method -eq 'matrix') { 'ini' } else { 'json' }
        $profile = Join-Path $root "configs/$method.$extension"
        $common = @('run', '--model', $modelPath, '--prompt-file', (Join-Path $root 'examples/prompt.txt'),
                    '--max-new-tokens', '1', '--media-config', $profile)
        if ($method -ne 'ptx') { $common += @('--method', $method) }
        $nativeDir = Join-Path $outDir "$method-native-values"
        $onlineDir = Join-Path $outDir "$method-online-values"
        $trace = Join-Path $outDir "$method-trace"
        $native = Invoke-Adapter "$method-native" ($common + @('--native-reference', '--verify-dir', $nativeDir))
        $online = Invoke-Adapter "$method-online" ($common + @('--mode', 'record', '--trace-scope', 'media', '--trace-dir', $trace, '--verify-dir', $onlineDir))
        Assert-Check ($native.status -eq 'passed' -and $online.status -eq 'passed' -and $online.drained -and $online.record.complete) "$method did not finish the model and recording"
        Assert-Check ($online.prompt_tokens.Count -eq 44 -and $online.tokens.Count -eq 1 -and $online.tokens[0] -eq 32 -and $native.tokens[0] -eq $online.tokens[0]) "$method token mismatch"
        $file = 'logits-0.f32'
        $logits = Get-Item -LiteralPath (Join-Path $onlineDir $file)
        $hash = (Get-FileHash -LiteralPath $logits.FullName).Hash
        Assert-Check ($logits.Length -eq 607744 -and $hash -eq (Get-FileHash -LiteralPath (Join-Path $nativeDir $file)).Hash) "$method full-logit mismatch"
        $again = Invoke-Adapter "$method-replay" @('replay', '--trace', $trace)
        Assert-Check ($again.status -eq 'passed' -and $again.drained) "$method replay failed"
        $media = if ($method -eq 'ptx') { $again } else { $again.media }
        $expected = @{ptx=291152; matrix=4608; publish=36864}
        $live = if ($method -eq 'ptx') { $online.epochs[0] } else { $online.media }
        Assert-Check ($media.requests -eq $expected[$method] -and $media.requests -eq $live.requests -and $media.model_end_ps -eq $live.model_end_ps) "$method media terminal mismatch"
        $check = [ordered]@{ status='passed'; token=$online.tokens[0]; logit_count=$logits.Length / 4; logits_sha256=$hash.ToLowerInvariant(); requests=$media.requests; model_end_ps=$media.model_end_ps }
        if ($method -eq 'ptx') {
            $kv = Get-Item -LiteralPath (Join-Path $onlineDir 'kv.bin')
            $kvHash = (Get-FileHash -LiteralPath $kv.FullName).Hash
            Assert-Check ($kv.Length -gt 0 -and $kvHash -eq (Get-FileHash -LiteralPath (Join-Path $nativeDir 'kv.bin')).Hash) 'PTX serialized KV mismatch'
            $check.kv_sha256 = $kvHash.ToLowerInvariant()
        } elseif ($method -eq 'publish') {
            Assert-Check ($again.media.publications -eq 3 -and $online.verified_published_bytes -eq 18874368) 'Published bytes mismatch'
        } else {
            Assert-Check ($again.matrix_releases -eq 3) 'Matrix release count mismatch'
        }
        $checks.methods[$method] = $check
    }
}
$summary = $checks | ConvertTo-Json -Depth 8
$summary | Set-Content -LiteralPath (Join-Path $outDir 'verification.json') -Encoding utf8NoBOM
$summary
