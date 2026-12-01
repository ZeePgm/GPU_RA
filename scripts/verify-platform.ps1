#Requires -Version 7
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('PLAT-P0','PLAT-P1','PLAT-P2','PLAT-P3','PLAT-P4')][string]$Stage,
    [Parameter(Mandatory)][ValidateSet('linux-sm89','windows-sm120a')][string]$Endpoint,
    [Parameter(Mandatory)][string]$Manifest,
    [Parameter(Mandatory)][string]$Entry,
    [Parameter(Mandatory)][string]$Output,
    [string]$Case
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$catalogPath=Join-Path $root 'tests/platform/cases-v2.json'
$catalog=Get-Content -Raw -LiteralPath $catalogPath | ConvertFrom-Json -AsHashtable -Depth 100
$local=Get-Content -Raw -LiteralPath $Manifest | ConvertFrom-Json -AsHashtable
$record=Get-Content -Raw -LiteralPath $env:GPU_RA_RUN_RECORD | ConvertFrom-Json -AsHashtable
$python=$record.host.python_executable
$pwsh=(Get-Process -Id $PID).Path
$helper=Join-Path $root 'tests/platform/inspect_platform.py'
function Assert-That([bool]$Value,[string]$Why) { if (-not $Value) { throw $Why } }
function Hash([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant() }
function Save-Json($Object,[string]$Path) {
    [IO.File]::WriteAllText($Path, (ConvertTo-Json -InputObject $Object -Depth 90)+"`n",[Text.UTF8Encoding]::new($false))
}
Assert-That ($record.status -eq 'running' -and $record.cwd -ceq $root -and $record.code_commit -eq (git rev-parse HEAD)) 'Runner requires the active registered code identity'
Assert-That ($Endpoint -ceq $local.endpoint -and (($IsLinux -and $Endpoint -ceq 'linux-sm89') -or ($IsWindows -and $Endpoint -ceq 'windows-sm120a'))) 'Endpoint differs from the actual host or its manifest'
$out=[IO.Path]::GetFullPath($Output)
Assert-That ($out -ceq $env:GPU_RA_RUN_DIR -and -not (Test-Path -LiteralPath $out)) 'Expected the fresh registered output directory'
$Entry=(Resolve-Path -LiteralPath $Entry).Path
$Manifest=(Resolve-Path -LiteralPath $Manifest).Path
$cases=@($catalog.cases | Where-Object { $_.stage -ceq $Stage -and $Endpoint -cin $_.endpoints -and (-not $Case -or $_.id -ceq $Case) })
Assert-That ($catalog.cases.Count -eq 29 -and $cases.Count -gt 0) 'Invalid catalog, endpoint or case selection'
[void][IO.Directory]::CreateDirectory($out)
$receipt=[ordered]@{schema='gpu_ra.stage_receipt.v2';experiment_id=$record.experiment_id;run_id=$record.run_id;stage=$Stage;endpoint=$Endpoint;candidate_commit=$record.code_commit;catalog_sha256=Hash $catalogPath;manifest_sha256=Hash $Manifest;cases=@()}
$passed=@{}
foreach ($ref in @($local.prior_receipts | Where-Object { $_ })) {
    $prior=Get-Content -Raw -LiteralPath $ref.path | ConvertFrom-Json -AsHashtable
    Assert-That ((Hash $ref.path) -ceq $ref.sha256 -and $prior.candidate_commit -ceq $record.code_commit -and $prior.experiment_id -ceq $record.experiment_id -and $prior.endpoint -ceq $Endpoint -and $prior.catalog_sha256 -ceq $receipt.catalog_sha256) 'Prior receipt identity differs'
    foreach ($p in $prior.cases) { if ($p.state -cin @('executed','reused') -and $p.verdict -ceq 'passed') { $passed[$p.case_id]=$p.dependency_fingerprint } }
}
function Invoke-Recorded([string]$Name,[string]$Exe,[string[]]$Argv,[switch]$Json) {
    $stdout=Join-Path $caseDir "$Name.stdout"
    $stderr=Join-Path $caseDir "$Name.stderr"
    $started=[DateTimeOffset]::UtcNow
    & $Exe @Argv > $stdout 2> $stderr
    $rc=$LASTEXITCODE
    $cmd=[ordered]@{argv=@($Exe)+$Argv;started_utc=$started.ToString('o');elapsed_ms=([DateTimeOffset]::UtcNow-$started).TotalMilliseconds;exit_code=$rc;stdout_sha256=Hash $stdout;stderr_sha256=Hash $stderr}
    $current.commands+=@($cmd)
    Assert-That ($rc -eq 0) "$Name exited $rc. See $Name.stderr"
    if ($Json) { return Get-Content -Raw -LiteralPath $stdout | ConvertFrom-Json -AsHashtable -Depth 100 }
}
function Invoke-Entry([string]$Name,[string[]]$Argv) {
    Invoke-Recorded $Name $pwsh (@('-NoProfile','-File',$Entry)+$Argv) -Json
}
foreach ($item in $cases) {
    $caseDir=Join-Path $out $item.id
    [void][IO.Directory]::CreateDirectory($caseDir)
    $deps=[ordered]@{}
    foreach ($id in $item.requires.prior_case_refs) { $deps[$id]=$passed[$id] }
    $identity=[ordered]@{candidate=$record.code_commit;catalog=$receipt.catalog_sha256;manifest=$receipt.manifest_sha256;case_id=$item.id;dependencies=$deps}
    $fingerprint=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($identity|ConvertTo-Json -Compress -Depth 10)))).ToLowerInvariant()
    $current=[ordered]@{case_id=$item.id;stage=$Stage;endpoint=$Endpoint;experiment_id=$record.experiment_id;candidate_commit=$record.code_commit;dependency_fingerprint=$fingerprint;dependencies=$deps;state='not_run';verdict='pending';commands=@()}
    try {
        $missing=@($deps.Keys | Where-Object { -not $deps[$_] })
        if ($missing.Count) {
            $current.state='blocked'; $current.reason="Unsatisfied catalog prerequisites: $($missing -join ', ')"
        } else {
            switch -CaseSensitive ($item.id) {
                'PLAT-P0-BASELINE' {
                    $current.result=Invoke-Recorded 'baseline' $python @($helper,'baseline','--manifest',$Manifest) -Json
                }
                'PLAT-P0-ENV' {
                    [void](Invoke-Entry 'capabilities' @('capabilities'))
                    [void](Invoke-Entry 'ptx-resolve' @('contract-test','resolve-media','ptx','configs/platform-v1/ptx.json'))
                    [void](Invoke-Entry 'region-resolve' @('contract-test','resolve-media','region','configs/platform-v1/region.ini'))
                    $current.result=Invoke-Recorded 'environment' $python @($helper,'env','--manifest',$Manifest,'--output',$caseDir) -Json
                }
                'PLAT-P0-RULES' {
                    Invoke-Recorded 'unittest' $python @('-m','unittest','discover','-s','ptx','-p','test_*.py','-v')
                    $log=Get-Content -Raw -LiteralPath (Join-Path $caseDir 'unittest.stderr')
                    Assert-That ($log -match 'Ran (\d+) tests?' -and $log -match '(?m)^OK\s*$') 'Missing unittest completion'
                    $count=[int]([regex]::Match($log,'Ran (\d+)').Groups[1].Value)
                    $receipts=@(Get-ChildItem -LiteralPath (Join-Path $local.build_root 'result') -File -Filter manifest.json -Recurse | Where-Object { $_.Directory.Parent.Name -ceq 'platform-ptx' })
                    $units=[ordered]@{}
                    foreach ($file in $receipts) {
                        $build=Get-Content -Raw -LiteralPath $file.FullName | ConvertFrom-Json -AsHashtable
                        Assert-That ($build.variant -ceq 'result' -and $build.source.sha256 -ceq (Hash $build.source.path) -and $build.header.sha256 -ceq (Hash $build.header.path)) 'PTX compiler evidence identity differs'
                        $units[$build.unit]=Hash $file.FullName
                    }
                    Assert-That ((($units.Keys | Sort-Object) -join ',') -ceq 'binbcast,convert,getrows,mmvf') 'Missing compiled PTX unit'
                    $current.result=@{tests=$count;compiler_fixtures=$units}
                }
                'PLAT-P0-PROTOCOL' {
                    $trace=Join-Path $caseDir 'trace'
                    $live=Invoke-Entry 'live' @('check-protocol',$trace)
                    $again=Invoke-Entry 'replay' @('replay','--trace',$trace)
                    Assert-That ($live.status -ceq 'passed' -and $live.trace_complete -and $live.epochs -eq 3 -and $live.trace_records -eq 6 -and $live.empty_epoch_rejected -and $live.erroneous_session_rejected) 'Live two-page protocol or its negative probes failed'
                    Assert-That ($again.status -ceq 'passed' -and $again.drained -and $again.requests -eq 6 -and $again.epochs -eq 3 -and $again.model_end_ps -eq $live.final_model_ps) 'Incomplete or unequal replay'
                    $current.result=@{parents=$again.requests;epochs=$again.epochs;live_end_ps=$live.final_model_ps;replay_end_ps=$again.model_end_ps;empty_epoch_rejected=$live.empty_epoch_rejected;erroneous_session_rejected=$live.erroneous_session_rejected}
                }
                'PLAT-P0-IDENTITY' {
                    $priorTf32=[Environment]::GetEnvironmentVariable('NVIDIA_TF32_OVERRIDE')
                    try {
                        foreach ($leg in 'tf32-unset','tf32-zero') {
                            if ($leg -ceq 'tf32-unset') { Remove-Item Env:NVIDIA_TF32_OVERRIDE -ErrorAction SilentlyContinue }
                            else { $env:NVIDIA_TF32_OVERRIDE='0' }
                            [void](Invoke-Entry $leg @('contract-test','--suite','p0_ptx_numeric_reference_v1','--native-reference','--model',$local.m0,'--prompt-file','examples/prompt.txt','--max-new-tokens','2','--media-config','configs/platform-v1/ptx.json','--verify-dir',(Join-Path $caseDir $leg)))
                        }
                    } finally {
                        if ($null -eq $priorTf32) { Remove-Item Env:NVIDIA_TF32_OVERRIDE -ErrorAction SilentlyContinue }
                        else { $env:NVIDIA_TF32_OVERRIDE=$priorTf32 }
                    }
                    $current.result=Invoke-Recorded 'numerical-check' $python @($helper,'numeric','--output',$caseDir) -Json
                }
                default { $current.state='not_run';$current.reason='No implemented route for the requested case in this candidate' }
            }
            if ($current.Contains('result')) { $current.state='executed';$current.verdict='passed';$passed[$item.id]=$fingerprint }
        }
    } catch { $current.state='failed';$current.verdict='failed';$current.reason=$_.Exception.Message }
    if ($current.state -cin @('blocked','not_run')) { $current.verdict='inconclusive' }
    Save-Json $current (Join-Path $caseDir 'receipt.json')
    $receipt.cases+=@($current)
    Save-Json $receipt (Join-Path $out 'stage-receipt.json')
    Write-Output "$($item.id) $($current.state) $($current.verdict) $($current.reason)"
}
if (@($receipt.cases | Where-Object { $_.verdict -cne 'passed' }).Count) {exit 1}
exit 0
