#Requires -Version 7
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('PLAT-P0','PLAT-P1','PLAT-P2','PLAT-P3','PLAT-P4')][string]$Stage,
    [Parameter(Mandatory)][ValidateSet('linux-sm89','windows-sm120a')][string]$Endpoint,
    [Parameter(Mandatory)][string]$Manifest,
    [Parameter(Mandatory)][string]$Entry,
    [Parameter(Mandatory)][string]$Output,
    [string]$Case,
    [ValidateSet('v2-erratum-1')][string]$AcceptanceVersion='v2-erratum-1'
)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$false
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$catalogPath=Join-Path $root 'tests/platform/cases-v2.json'
$local=Get-Content -Raw -LiteralPath $Manifest | ConvertFrom-Json -AsHashtable
$record=Get-Content -Raw -LiteralPath $env:GPU_RA_RUN_RECORD | ConvertFrom-Json -AsHashtable
$python=$record.host.python_executable
if ($IsWindows -and $Endpoint -ceq 'windows-sm120a') {
    $configFile=Join-Path $root ("experiments/" + $record.experiment_id + "/config.json")
    $settings=Get-Content -Raw -LiteralPath $configFile | ConvertFrom-Json -AsHashtable
    if ($settings.parameters.tf32_override -cne '0') {throw 'Expected the fixed local native baseline'}
    $env:NVIDIA_TF32_OVERRIDE=$settings.parameters.tf32_override
    if ($Stage -ceq 'PLAT-P2') {
        $workspace=$settings.parameters.target_cublas_workspace
        if($workspace -cne ':4096:8'){throw 'Unexpected local cuBLAS workspace policy'}
        $env:CUBLAS_WORKSPACE_CONFIG=$workspace
    }
    $env:VSCMD_SKIP_SENDTELEMETRY='1'
    $env:PYTHONUTF8='1'
    $env:VSLANG='1033'
    $vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs=& $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
}
$policy=Join-Path $root 'tests/platform/acceptance_rules.py'
$resolved=& $python $policy catalog
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve versioned acceptance rules' }
$catalog=$resolved | ConvertFrom-Json -AsHashtable -Depth 100
if ($catalog.acceptance_revision -cne $AcceptanceVersion) { throw 'Unexpected acceptance revision' }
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
$ids=@($Case -split ',' | Where-Object { $_ })
$cases=@($catalog.cases | Where-Object { $_.stage -ceq $Stage -and $Endpoint -cin $_.endpoints -and (-not $ids.Count -or $_.id -cin $ids) })
if ($ids.Count) {
    Assert-That ($ids.Count -eq $cases.Count) 'Unknown, duplicate or inapplicable case selection'
    $selected=@{}; foreach($item in $cases){$selected[$item.id]=$item}
    $cases=@(foreach($id in $ids){$selected[$id]})
}
Assert-That ($catalog.cases.Count -eq 29 -and $cases.Count -gt 0) 'Invalid catalog, endpoint or case selection'
[void][IO.Directory]::CreateDirectory($out)
$receipt=[ordered]@{schema='gpu_ra.stage_receipt.v2';experiment_id=$record.experiment_id;run_id=$record.run_id;stage=$Stage;endpoint=$Endpoint;candidate_commit=$record.code_commit;catalog_sha256=Hash $catalogPath;manifest_sha256=Hash $Manifest;cases=@()}
$passed=@{}
$verifiedWindowsHooks=$null
$receipt.acceptance_revision=$catalog.acceptance_revision
$receipt.acceptance_rules_sha256=Hash (Join-Path $root 'tests/platform/cases-v2-erratum-1.json')
foreach ($ref in @($local.prior_receipts | Where-Object { $_ })) {
    $prior=Get-Content -Raw -LiteralPath $ref.path | ConvertFrom-Json -AsHashtable
    Assert-That ($prior.acceptance_rules_sha256 -ceq $receipt.acceptance_rules_sha256) 'Prior receipt uses a different acceptance revision'
    Assert-That ((Hash $ref.path) -ceq $ref.sha256 -and $prior.candidate_commit -ceq $record.code_commit -and $prior.experiment_id -ceq $record.experiment_id -and $prior.endpoint -ceq $Endpoint -and $prior.catalog_sha256 -ceq $receipt.catalog_sha256) 'Prior receipt identity differs'
    foreach ($p in $prior.cases) { if ($p.state -cin @('executed','reused') -and $p.verdict -ceq 'passed') { $passed[$p.case_id]=$p.dependency_fingerprint } }
    if($IsWindows -and $prior.stage -ceq 'PLAT-P1') {
        $hook=@($prior.cases | Where-Object { $_.case_id -ceq 'PLAT-P1-HOOK-REVIEW' -and $_.verdict -ceq 'passed' })
        $marker=@($prior.cases | Where-Object { $_.case_id -ceq 'PLAT-P1-ADMISSION' -and $_.verdict -ceq 'passed' })
        if($hook.Count -eq 1 -and $marker.Count -eq 1) {
            $file=Join-Path (Split-Path -Parent $ref.path) 'PLAT-P1-HOOK-REVIEW/hook-manifest.json'
            Assert-That ((Hash $file) -ceq $hook[0].result.hook_manifest_sha256) 'Prior review content differs'
            foreach($variant in 'result','ptx-native','native') {
                $product=Join-Path $local.build_root "$variant/bin/ggml-cuda.dll"
                Assert-That ((Hash $product) -ceq $hook[0].result.products[$variant].sha256) 'Prior review uses another Windows module'
            }
            Assert-That ($marker[0].result.selected.refused_subdispatch_launches -ceq '0' -and $marker[0].result.unselected.subdispatch_launches -ceq '1') 'Prior CUDA admission probes differ'
            $verifiedWindowsHooks=@{stage_sha256=$ref.sha256;hook_manifest_sha256=Hash $file;source_run=$prior.run_id}
        }
    }
}
function Invoke-Recorded([string]$Name,[string]$Exe,[string[]]$Argv,[switch]$Json,[int]$ExpectedExit=0) {
    $stdout=Join-Path $caseDir "$Name.stdout"
    $stderr=Join-Path $caseDir "$Name.stderr"
    $started=[DateTimeOffset]::UtcNow
    & $Exe @Argv > $stdout 2> $stderr
    $rc=$LASTEXITCODE
    $cmd=[ordered]@{argv=@($Exe)+$Argv;started_utc=$started.ToString('o');elapsed_ms=([DateTimeOffset]::UtcNow-$started).TotalMilliseconds;exit_code=$rc;stdout_sha256=Hash $stdout;stderr_sha256=Hash $stderr}
    $current.commands+=@($cmd)
    Assert-That ($rc -eq $ExpectedExit) "$Name exited $rc, expected $ExpectedExit. See $Name.stderr"
    if ($Json) { return Get-Content -Raw -LiteralPath $stdout | ConvertFrom-Json -AsHashtable -Depth 100 }
}
function Invoke-Entry([string]$Name,[string[]]$Argv) {
    Invoke-Recorded $Name $pwsh (@('-NoProfile','-File',$Entry)+$Argv) -Json
}
$p1Helper=Join-Path $root 'tests/platform/inspect_p1.py'
function Get-CuptiLibrary {
    if($IsWindows){return (Resolve-Path -LiteralPath $local.cupti_library).Path}
    return (Get-Item -LiteralPath (Join-Path $local.cuda_root 'lib64/libcupti.so')).ResolveLinkTarget($true).FullName
}
function Invoke-ModelTarget($Item,[bool]$WithHold) {
    $isTile=$Item.profile.clock -ceq 'ptx_serial_tile_target_v1'
    $adapter=if($isTile){'ptx'}else{'region'}
    $config=(Resolve-Path -LiteralPath $(if($isTile){'configs/platform-v1/ptx.json'}else{'configs/platform-v1/region.ini'})).Path
    $model=$local[$Item.model.ToLowerInvariant()]
    $cupti=Get-CuptiLibrary
    $scopeId=if($Item.scope.ref){$Item.scope.ref}else{$Item.scope.by_endpoint[$Endpoint]}
    $scope=@{};foreach($key in $catalog.scopes[$scopeId].Keys){$scope[$key]=$catalog.scopes[$scopeId][$key]};$scope.phases=@('prefill','decode')
    $work=@{};foreach($key in $catalog.workloads.LLAMA_TWO_STEP.Keys){$work[$key]=$catalog.workloads.LLAMA_TWO_STEP[$key]};$work.prompt_file=(Resolve-Path -LiteralPath 'examples/prompt.txt').Path
    $caseFile=Join-Path $caseDir 'case.json'
    $def=[ordered]@{schema='gpu_ra.case.v1';id=$Item.id;framework='llama';adapter=$adapter;
        model=@{path=$model;sha256=$catalog.models[$Item.model].sha256};scope=$scope;workload=$work;
        execution_profile=$Item.profile.execution;logical_layout='stable_weight_storage_32k_v1';access_semantics=$Item.profile.access_semantics;
        clock_mode=$Item.profile.clock;backend=@{config_file=$config;sha256=Hash $config};collector=@{library=$cupti;sha256=Hash $cupti}}
    Save-Json $def $caseFile
    $first=$null
    foreach($leg in 'native','native-repeat'){
        $observed=Invoke-Entry $leg @('native-audit','--case',$caseFile,'--model',$model,'--output',(Join-Path $caseDir $leg))
        if($null -eq $first){$first=$observed}else{
            Assert-That ($first.audit_sha256 -ceq $observed.audit_sha256) 'Native repeat changed dispatch, inventory or numerical witness'
        }
    }
    $audit=Join-Path $caseDir 'native/audit.json'
    $pre=Invoke-Entry 'plan-for-calibration' @('plan','--case',$caseFile,'--native-audit',$audit,'--output',(Join-Path $caseDir 'for-calibration'))
    Assert-That ($pre.status -ceq 'NEEDS_CALIBRATION') 'Target was ready before calibration'
    $cal=Invoke-Entry 'calibrate' @('calibrate','--plan',(Join-Path $caseDir 'for-calibration/plan.json'),'--output',(Join-Path $caseDir 'profile'))
    $table=Join-Path $caseDir 'profile/compute-profile.json'
    $plan=Invoke-Entry 'plan-ready' @('plan','--case',$caseFile,'--native-audit',$audit,'--compute-table',$table,'--output',(Join-Path $caseDir 'ready'))
    Assert-That ($plan.status -ceq 'READY' -and $plan.compatibility -ceq $pre.compatibility) 'Frozen target plan did not close'
    $variants=if($WithHold){@('base','held')}else{@('base')}
    $results=@{}
    foreach($leg in $variants) {
        $delay=if($leg -ceq 'held'){'20000000'}else{'0'}
        $result=Invoke-Entry $leg @('run-plan','--plan',(Join-Path $caseDir 'ready/plan.json'),'--compute-table',$table,'--mode','result',
            '--host-hold-ns',$delay,'--output',(Join-Path $caseDir $leg))
        $r=$result.execution
        $t=if($isTile){$r.target}else{$r}
        Assert-That ($result.target_valid -and $result.scope_status -ceq 'COMPLETE_FOR_EXECUTED_SCOPE' -and $result.required_exercised -ceq 'ALL_REQUIRED' -and
            $result.epochs.Count -eq 2 -and $result.profile_cursor -ceq $cal.rows -and [uint64]$t.elapsed_ps -eq ([uint64]$t.compute_ps+[uint64]$t.exposed_media_wait_ps) -and
            $t.pending -ceq '0' -and ($isTile -or $t.parent_reads_completed -ceq '2')) 'Model scope, numerical witness or target equation failed'
        if($isTile) {
            $cold=0
            foreach($epoch in $r.verified_pages_by_epoch.Keys) {
                $expected=@($r.verified_pages_by_epoch[$epoch])
                $served=@($r.served_pages_by_epoch[$epoch])
                Assert-That ($expected.Count -gt 0 -and ($expected -join '|') -ceq ($served -join '|')) 'Tile page set differs'
                $cold+=$expected.Count
            }
            Assert-That ($r.verified_pages_by_epoch.Count -eq 2 -and $r.served_pages_by_epoch.Count -eq 2 -and
                $cold -eq [uint64]$t.parent_reads_completed -and [uint64]$t.ready_reuses -gt 0 -and
                [uint64]$r.tiles -eq ($cold+[uint64]$t.ready_reuses) -and [uint64]$r.actual_source_loads -ge [uint64]$r.tiles) 'Incomplete first-touch, reuse or tile consumption'
        }
        if($leg -ceq 'held') {
            $baseExecution=$results.base.execution
            $baseClock=if($isTile){$baseExecution.target}else{$baseExecution}
            foreach($field in 'semantic_request_hash','semantic_completion_hash','tile_dependency_hash') {
                Assert-That ($baseExecution.hashes[$field] -ceq $r.hashes[$field]) "Hold changed $field"
            }
            Assert-That ($baseClock.elapsed_ps -ceq $t.elapsed_ps) 'Hold changed target elapsed time'
            Assert-That ($results.base.execution.semantic_sha256 -ceq $r.semantic_sha256 -and $r.holds.Count -eq [uint64]$t.parent_reads_completed -and
                @($r.holds|Where-Object {[uint64]$_.observed_ns -lt 20000000}).Count -eq 0) 'Host hold changed target or lacked per-read observations'
        }
        $results[$leg]=$result
    }
    if($Item.stage -ceq 'PLAT-P3') {
        $trace=Join-Path $caseDir 'trace';$scopeName=if($isTile){'target'}else{'media'}
        $recorded=Invoke-Entry 'record' @('run-plan','--plan',(Join-Path $caseDir 'ready/plan.json'),'--compute-table',$table,
            '--mode','record','--trace-scope',$scopeName,'--trace-dir',$trace,'--output',(Join-Path $caseDir 'recorded'))
        $replayed=Invoke-Entry 'replay' @('replay','--trace',$trace)
        $ref=$results.base.execution
        $target=if($isTile){$ref.target}else{$ref}
        Assert-That ($replayed.replay_complete -and $replayed.target_valid -and $replayed.target_gpu_media_time_ps -ceq $target.elapsed_ps -and
            $ref.semantic_sha256 -ceq $recorded.execution.semantic_sha256 -and $ref.semantic_sha256 -ceq $replayed.hashes.target_semantic_hash) 'Independent EventLab replay differs from result/record'
        foreach($field in 'semantic_request_hash','semantic_completion_hash','tile_dependency_hash') {
            Assert-That ($ref.hashes[$field] -ceq $recorded.execution.hashes[$field] -and $ref.hashes[$field] -ceq $replayed.hashes[$field]) "Mismatch in $field"
        }
        $results.recorded=$recorded;$results.replay=$replayed
    }
    return @{audit=$first;plan=$plan;calibration=$cal;variants=$results}
}
if ($Stage -cin @('PLAT-P1','PLAT-P2','PLAT-P3','PLAT-P4')) {
    $caseDir=Join-Path $out 'prerequisites'
    [void][IO.Directory]::CreateDirectory($caseDir)
    $current=[ordered]@{commands=@()}
    [void](Invoke-Entry 'capabilities' @('capabilities'))
    [void](Invoke-Entry 'ptx-resolve' @('contract-test','resolve-media','ptx','configs/platform-v1/ptx.json'))
    [void](Invoke-Entry 'region-resolve' @('contract-test','resolve-media','region','configs/platform-v1/region.ini'))
    $prereq=Invoke-Recorded 'prerequisites' $python @($p1Helper,'dependencies-current','--manifest',$Manifest,'--output',$caseDir) -Json
    if($verifiedWindowsHooks){$current.prior_windows_hooks=$verifiedWindowsHooks}
    elseif($Stage -cin @('PLAT-P2','PLAT-P3','PLAT-P4') -and @($cases|Where-Object {$_.requires.prior_case_refs -contains 'PLAT-P1-ADMISSION'}).Count) {
        $dir=Join-Path $caseDir 'hook-review';[void][IO.Directory]::CreateDirectory($dir)
        [void](Invoke-Recorded 'hook-review' $python @($p1Helper,'review','--manifest',$Manifest,'--output',$dir) -Json)
        $inside=Invoke-Recorded 'marker-in' $pwsh @('-NoProfile','-File',$Entry,'contract-test','admission','selected_unknown') -ExpectedExit 3 -Json
        $outside=Invoke-Entry 'marker-out' @('contract-test','admission','unselected_unknown')
        Assert-That ($inside.refused_subdispatch_launches -ceq '0' -and $outside.subdispatch_launches -ceq '1') 'Candidate dispatch probe failed'
        $passed['PLAT-P1-HOOK-REVIEW']=Hash (Join-Path $dir 'hook-manifest.json')
        $passed['PLAT-P1-ADMISSION']=Hash (Join-Path $caseDir 'marker-in.stdout')
    }
    $current.result=$prereq
    Save-Json $current (Join-Path $caseDir 'receipt.json')
    $dependencyHash=Hash (Join-Path $caseDir 'receipt.json')
    $passed['PLAT-P0-BASELINE']=$dependencyHash
    $passed['PLAT-P0-ENV']=$dependencyHash
    $receipt.reference_decision=$prereq.reference_decision
}
foreach ($item in $cases) {
    $caseDir=Join-Path $out $item.id
    [void][IO.Directory]::CreateDirectory($caseDir)
    $deps=[ordered]@{}
    foreach ($id in $item.requires.prior_case_refs) { $deps[$id]=$passed[$id] }
    $identity=[ordered]@{candidate=$record.code_commit;catalog=$receipt.catalog_sha256;manifest=$receipt.manifest_sha256;case_id=$item.id;dependencies=$deps}
    $identity.acceptance_rules_sha256=$receipt.acceptance_rules_sha256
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
                    Save-Json $current (Join-Path $caseDir 'receipt.json')
                    $current.result=Invoke-Recorded 'numerical-comparison' $python @($policy,'p0','--folder',$caseDir,'--run-id',$record.run_id) -Json
                    if ($current.result.verdict -cne 'passed') { $current.state='blocked'; $current.reason=$current.result.reason }
                }
                'PLAT-P1-SCOPE' {
                    $current.result=Invoke-Entry 'scope-contract' @('contract-test','scope',$catalogPath)
                    Assert-That ($current.result.status -ceq 'passed' -and $current.result.executed -eq 18) 'Incomplete S01..S18 fixture set'
                }
                'PLAT-P1-HOOK-REVIEW' {
                    $current.result=Invoke-Recorded 'review' $python @($p1Helper,'review','--manifest',$Manifest,'--output',$caseDir) -Json
                    Assert-That ($current.result.hooks -eq 9) 'Incomplete dispatch hook review'
                }
                'PLAT-P1-ADMISSION' {
                    $inside=Invoke-Recorded 'selected' $pwsh @('-NoProfile','-File',$Entry,'contract-test','admission','selected_unknown') -ExpectedExit 3 -Json
                    $outside=Invoke-Entry 'unselected' @('contract-test','admission','unselected_unknown')
                    Assert-That ($inside.error_code -ceq 'UNKNOWN_SELECTED_DISPATCH' -and $inside.error_category -ceq 'UNSUPPORTED_SCOPE_OR_CLOCK' -and $inside.scope_status -ceq 'REJECTED_BEFORE_LAUNCH' -and $inside.marker_after -ceq '0' -and $inside.refused_subdispatch_launches -ceq '0') 'Selected GPU marker or rejection mismatch'
                    foreach($key in 'stage','storage','consumer','subdispatch') { Assert-That (-not [string]::IsNullOrEmpty($inside[$key])) "Empty rejection context $key" }
                    Assert-That ($outside.marker_after -ceq '1' -and $outside.subdispatch_launches -ceq '1' -and -not $outside.expanded_selected_scope) 'Unselected GPU marker mismatch'
                    $current.result=@{selected=$inside;unselected=$outside}
                }
                {$_ -cin @('PLAT-P1-M0-L','PLAT-P1-M0-W')} {
                    $scopeId=$item.scope.ref
                    $modelArgs=@('--model',$local.m0,'--prompt-file','examples/prompt.txt','--max-new-tokens','2','--media-config','configs/platform-v1/ptx.json')
                    $inventory=Join-Path $caseDir 'inventory'
                    $inv=Invoke-Entry 'enumerate' @('inventory','--model',$local.m0,'--output',$inventory)
                    foreach($leg in 'native','native-repeat') {
                        [void](Invoke-Entry $leg (@('native-audit','--catalog',$catalogPath,'--scope-id',$scopeId,'--output',(Join-Path $caseDir $leg))+$modelArgs))
                    }
                    $ref=Invoke-Recorded 'fixed-reference' $python @($p1Helper,'compare-native','--manifest',$Manifest,'--output',$caseDir) -Json
                    $current.fixed_tf32_reference=$ref
                    Save-Json $current (Join-Path $caseDir 'native-reference-receipt.json')
                    $planDir=Join-Path $caseDir 'plan'
                    $plan=Invoke-Entry 'plan' @('plan','--inventory',(Join-Path $inventory 'inventory.json'),'--catalog',$catalogPath,'--scope-id',$scopeId,'--native',(Join-Path $caseDir 'native'),'--output',$planDir)
                    $resDir=Join-Path $caseDir 'controlled'
                    $got=Invoke-Entry 'controlled' (@('run-plan','--plan',(Join-Path $planDir 'plan.json'),'--output',$resDir)+$modelArgs)
                    $budget=Get-Content -Raw -LiteralPath (Join-Path $resDir 'initialization-budget.json') | ConvertFrom-Json -AsHashtable -Depth 32
                    $launches=@($got.epochs.dispatch.events | ForEach-Object { $_ } | Where-Object { $_.kind -ceq 'launch' } | ForEach-Object { $_.path } | Sort-Object -Unique)
                    $want=@(($item.expected.checks | Where-Object { $_.id -ceq 'actual_capability_families' }).expected | Sort-Object -Unique)
                    Assert-That (($launches -join ',') -ceq ($want -join ',')) 'Actual CUDA capability families differ from the endpoint case'
                    Assert-That ($got.drained -and $got.scope_status -ceq 'COMPLETE_FOR_EXECUTED_SCOPE' -and $got.epochs.Count -eq 2 -and -not $got.target_valid -and $null -eq $got.target_gpu_media_time_ps) 'Incomplete execution or inappropriate live target'
                    Assert-That ($budget.prefix_intervals.Count -eq 256 -and $budget.initialization_write_parents -ceq $budget.reservation_pages -and $budget.max_events_per_batch -ceq '2000000000' -and [uint64]$budget.peak_events_per_tick -le 100000 -and [uint64]$budget.peak_rounds_per_tick -le 100000) 'Initialization or interval budget evidence incomplete'
                    $current.result=@{inventory=$inv;reference=$ref;plan_sha256=$plan.plan_sha256;tokens=$got.tokens;capabilities=$launches;
                        page_counts=@($got.epochs|ForEach-Object {$_.expected_and_served_pages});phase_wall_ns=@($got.epochs|ForEach-Object {$_.model_phase_wall_ns});
                        init_writes=$budget.initialization_write_parents;budget_sha256=Hash (Join-Path $resDir 'initialization-budget.json');kv_sha256=Hash (Join-Path $resDir 'kv.bin')}
                }
                'PLAT-P2-CLOCK' {
                    $current.result=Invoke-Entry 'region-clock' @('contract-test','clock',$catalogPath,'configs/platform-v1/region.ini')
                    Assert-That ($current.result.status -ceq 'passed' -and $current.result.C04.Count -eq 7) 'Incomplete clock fixture evidence'
                }
                {$_ -cin @('PLAT-P2-REGION-L','PLAT-P2-REGION-W')} { $current.result=Invoke-ModelTarget $item $true }
                'PLAT-P3-REGION-RECORD' { $current.result=Invoke-ModelTarget $item $false }
                'PLAT-P3-PTX-TARGET-RECORD' { $current.result=Invoke-ModelTarget $item $false }
                'PLAT-P3-ABI' {
                    $current.result=Invoke-Recorded 'abi' $python @('tests/platform/host_contract.py','abi','--build',(Resolve-Path $local.build_root).Path,'--output',$caseDir,'--catalog',$catalogPath) -Json
                }
                'PLAT-P3-EVIDENCE' {
                    $current.result=Invoke-Recorded 'evidence' $python @('tests/platform/host_contract.py','evidence','--build',(Resolve-Path $local.build_root).Path,'--output',$caseDir,'--catalog',$catalogPath) -Json
                }
                {$_ -cin @('PLAT-P2-PTX-L','PLAT-P2-PTX-W')} { $current.result=Invoke-ModelTarget $item $true }
                'PLAT-P4-M1-REGION' { $current.result=Invoke-ModelTarget $item $false }
                {$_ -cin @('PLAT-P4-TORCH-B1','PLAT-P4-TORCH-B8','PLAT-P4-TORCH-GUARD')} {
                    $torchRoot=(Resolve-Path -LiteralPath $local.torch_env).Path
                    $torchPython=Join-Path $torchRoot 'venv/bin/python'
                    [void](Invoke-Entry 'source-inventory' @('inventory','--model',$local.m0,'--output',(Join-Path $caseDir 'inventory')))
                    $weight=Join-Path $caseDir 'f1';$meta=Invoke-Recorded 'export' $python @('src/adapters/torch/export_weight.py','--model',$local.m0,
                        '--inventory',(Join-Path $caseDir 'inventory/inventory.json'),'--catalog',$catalogPath,'--output',$weight) -Json
                    foreach($asset in 'weight.f16','metadata.json','source-inventory.json','environment.json'){
                        $expected=@($record.inputs | Where-Object {[IO.Path]::GetFileName($_.original_path) -ceq $asset})
                        $actualPath=if($asset -ceq 'environment.json'){Join-Path $torchRoot $asset}else{Join-Path $weight $asset}
                        Assert-That ($expected.Count -eq 1 -and $expected[0].sha256 -ceq (Hash $actualPath)) "F1 regenerated input differs from the registered snapshot for $asset"
                    }
                    $batch=if($item.id -ceq 'PLAT-P4-TORCH-B8'){'8'}else{'1'}
                    $cupti=Get-CuptiLibrary
                    $argv=@('src/adapters/torch/linear.py','--batch',$batch,'--weight',$weight,'--config',(Resolve-Path 'configs/platform-v1/region.ini').Path,
                        '--build',(Resolve-Path $local.build_root).Path,'--cupti',$cupti,'--environment',(Join-Path $torchRoot 'environment.json'),'--output',(Join-Path $caseDir 'torch'))
                    if($item.id -ceq 'PLAT-P4-TORCH-GUARD'){$argv+='--guard'}
                    $observed=Invoke-Recorded 'torch' $torchPython $argv -Json
                    Assert-That ($observed.status -ceq 'passed' -and $meta.raw_bytes -ceq '6291456' -and $meta.model_sha256 -ceq $catalog.models.M0.sha256) 'Torch F1 input or execution differs'
                    $current.result=@{weight=$meta;torch=$observed;environment_sha256=Hash (Join-Path $torchRoot 'environment.json')}
                }
                'PLAT-P4-M1-PTX-TARGET' { $current.result=Invoke-ModelTarget $item $false }
                {$_ -cin @('PLAT-P4-M1-PTX','PLAT-P3-PTX-RECORD')} {
                    $modelPath=$local[$item.model.ToLowerInvariant()]
                    $modelArgs=@('--model',$modelPath,'--prompt-file','examples/prompt.txt','--max-new-tokens','2','--media-config','configs/platform-v1/ptx.json')
                    $inv=Invoke-Entry 'inventory' @('inventory','--model',$modelPath,'--output',(Join-Path $caseDir 'inventory'))
                    $scope=$item.scope.ref;$previous=$null
                    foreach($leg in 'native','native-repeat') {
                        $path=Join-Path $caseDir $leg
                        $witness=Invoke-Entry $leg (@('native-audit','--catalog',$catalogPath,'--scope-id',$scope,'--output',$path)+$modelArgs)
                        $ids=@('logits-0.f32','logits-1.f32','kv.bin'|ForEach-Object {Hash (Join-Path $path $_)})
                        if($previous){Assert-That (($previous -join ',') -ceq ($ids -join ',')) 'Live native repeat differs'}
                        $previous=$ids
                    }
                    $plan=Invoke-Entry 'plan' @('plan','--inventory',(Join-Path $caseDir 'inventory/inventory.json'),'--catalog',$catalogPath,'--scope-id',$scope,'--native',(Join-Path $caseDir 'native'),'--output',(Join-Path $caseDir 'plan'))
                    $trace=Join-Path $caseDir 'trace'
                    $extra=if($item.id -ceq 'PLAT-P3-PTX-RECORD'){@('--mode','record','--trace-scope','media','--trace-dir',$trace)}else{@()}
                    $got=Invoke-Entry 'controlled' (@('run-plan','--plan',(Join-Path $caseDir 'plan/plan.json'),'--output',(Join-Path $caseDir 'controlled'))+$modelArgs+@($extra|Where-Object {$_}))
                    Assert-That ($got.drained -and $got.effective.model_sha256 -ceq $catalog.models[$item.model].sha256 -and $got.epochs.Count -eq 2 -and
                        -not $got.target_valid -and $got.scope_status -ceq 'COMPLETE_FOR_EXECUTED_SCOPE') 'Live witness or access evidence incomplete'
                    $current.result=@{inventory=$inv;plan=$plan.plan_sha256;witness=$previous;tokens=$got.tokens;
                        page_counts=@($got.epochs|ForEach-Object {$_.expected_and_served_pages});model_phase_wall_ns=@($got.epochs|ForEach-Object {$_.model_phase_wall_ns});
                        initialization_budget=Hash (Join-Path $caseDir 'controlled/initialization-budget.json')}
                    if($item.id -ceq 'PLAT-P3-PTX-RECORD'){
                        $replay=Invoke-Entry 'replay' @('replay','--trace',$trace)
                        Assert-That ($got.record.complete -and $replay.replay_complete -and $replay.drained -and $replay.epochs -eq 2 -and
                            $replay.requests -eq $got.record.requests -and $got.record.semantic.hashes.target_semantic_hash -ceq $replay.hashes.target_semantic_hash) 'Live media record failed independent replay'
                        $current.result.replay=$replay
                    }
                }
                'PLAT-P2-COLLECTOR' {
                    $cupti=Get-CuptiLibrary
                    $current.result=Invoke-Entry 'collector' @('contract-test','collector',$catalogPath,$cupti)
                    $collectorPath=Join-Path $local.build_root 'ptx-native/bin/libgpu-ra-activity.so'
                    Invoke-Recorded 'dependencies' 'ldd' @($collectorPath)
                    $libs=Get-Content -Raw -LiteralPath (Join-Path $caseDir 'dependencies.stdout')
                    Assert-That ($libs -notmatch 'lib(cudart|torch|llama)' -and $current.result.negative_cases.Count -eq 4) 'Collector dependencies or refusal coverage differ'
                    $calibrationArgs=@('--method','matrix','--model',$local.m0,'--prompt-file','examples/prompt.txt','--max-new-tokens','1','--media-config','configs/platform-v1/region.ini','--native-reference')
                    $auto=Invoke-Entry 'first-use' (@('run')+$calibrationArgs+@('--save-compute-table',(Join-Path $caseDir 'first-use.json')))
                    $named=Invoke-Entry 'explicit' (@('calibrate')+$calibrationArgs+@('--save-compute-table',(Join-Path $caseDir 'explicit.json')))
                    $left=$auto.calibration
                    $right=$named.calibration
                    Assert-That ($left.entry -ceq 'first_use' -and $right.entry -ceq 'explicit_calibrate' -and
                        $left.engine -ceq '082e41bfc3926e6d0085b4c37ed01ca15c4359a4' -and $left.engine -ceq $right.engine -and
                        $left.profile_identity -ceq $right.profile_identity -and $left.rows -gt 0 -and $left.rows -eq $right.rows -and
                        $left.samples -eq 3 -and $right.samples -eq 3 -and -not $left.warmup_collector_enabled -and -not $right.warmup_collector_enabled -and
                        ($left.reference|ConvertTo-Json -Depth 8 -Compress) -ceq ($right.reference|ConvertTo-Json -Depth 8 -Compress)) 'Matrix first-use and explicit calibration contracts diverged'
                    $current.result.calibration=@{first_use=$left;explicit=$right;first_use_table_sha256=Hash (Join-Path $caseDir 'first-use.json');explicit_table_sha256=Hash (Join-Path $caseDir 'explicit.json')}
                }
                'PLAT-P2-PTX-CLOCK' {
                    $current.result=Invoke-Entry 'ptx-clock' @('contract-test','ptx-parent',$catalogPath,'configs/platform-v1/ptx.json')
                    Assert-That ($current.result.PTC04.Count -eq $catalog.fixtures.PTC04.negative_variants.Count -and
                        $current.result.PTC02.semantic_sha256 -ceq $current.result.PTC03.semantic_sha256 -and
                        $current.result.PTC02.initialization_write_parents -ceq '16' -and $current.result.PTC01.target.target_gpu_media_time_ps -ceq '105000') 'PTX clock evidence differs from the frozen contract'
                }
                'PLAT-P2-PTX-PROFILE' {
                    $cupti=Get-CuptiLibrary
                    $probeArgs=@($catalogPath,'configs/platform-v1/ptx.json',$cupti)
                    $review=Join-Path $caseDir 'hook-review'
                    [void][IO.Directory]::CreateDirectory($review)
                    $productReview=Invoke-Recorded 'hook-review' $python @($p1Helper,'review','--manifest',$Manifest,'--output',$review) -Json
                    $need=Join-Path $caseDir 'plan-for-calibration';$native=Join-Path $caseDir 'native';$ready=Join-Path $caseDir 'ready'
                    $unfrozen=Invoke-Entry 'preplan' (@('contract-test','tile-plan')+$probeArgs+@($need))
                    Assert-That ($unfrozen.status -ceq 'NEEDS_CALIBRATION') 'Short fixture admitted without profile'
                    $profile=Invoke-Entry 'calibration' (@('contract-test','tile-calibrate')+$probeArgs+@($native,(Join-Path $need 'plan.json')))
                    $table=Join-Path $native 'compute-profile.json'
                    $approved=Invoke-Entry 'ready-plan' (@('contract-test','tile-plan')+$probeArgs+@($ready,$table))
                    $planFile=Join-Path $ready 'plan.json'
                    Assert-That ($approved.status -ceq 'READY' -and $profile.formal_windows -ceq '576' -and $profile.total_launches -ceq '768') 'Short native calibration incomplete'
                    $base=Invoke-Entry 'base' (@('contract-test','tile-run')+$probeArgs+@((Join-Path $caseDir 'base'),$planFile,$table,'0'))
                    $held=Invoke-Entry 'held' (@('contract-test','tile-run')+$probeArgs+@((Join-Path $caseDir 'held'),$planFile,$table,'20000000'))
                    Assert-That ($base.semantic_sha256 -ceq $held.semantic_sha256 -and $base.target.elapsed_ps -ceq $held.target.elapsed_ps -and
                        $base.witness_sha256 -ceq $held.witness_sha256 -and $held.event_not_ready -ge 1 -and $held.holds.Count -eq 2) 'Short dependency event or base/hold comparison failed'
                    $failures=@{}
                    foreach($id in 'changed_index_escapes_selected_range','missing_first_touch_request','unexpected_request','early_ready') {
                        $variant=@($catalog.fixtures.PTC04.negative_variants|Where-Object {$_.id -ceq $id})[0]
                        $dir=Join-Path $caseDir $id
                        Invoke-Recorded $id $pwsh (@('-NoProfile','-File',$Entry,'contract-test','tile-fault')+$probeArgs+@($dir,$planFile,$table,$id)) -ExpectedExit ([int]$variant.expected.exit_code)
                        $f=Get-Content -Raw -LiteralPath (Join-Path $dir 'fault.json')|ConvertFrom-Json -AsHashtable
                        Assert-That ($f.error_code -ceq $variant.expected.error_code) "Unmatched GPU fault $id"
                        if($id -ceq 'changed_index_escapes_selected_range'){Assert-That ($f.actual_loads -ceq '0' -and $f.device_fault -ceq '1') 'Out-of-range source load executed'}
                        $failures[$id]=$f
                    }
                    $current.result=@{profile=$profile;base=$base;hold=$held;plan=$approved;faults=$failures;review=$productReview}
                }
                default { $current.state='not_run';$current.reason='No implemented route for the requested case in this candidate' }
            }
            if ($current.Contains('result') -and $current.state -cne 'blocked') {
                if ($item.requires.acceptance_group) {
                    Save-Json $current (Join-Path $caseDir 'receipt.json')
                    $current.acceptance_evidence=Invoke-Recorded 'acceptance-evidence' $python @($policy,'case','--folder',$caseDir) -Json
                }
                if ($current.acceptance_evidence.status -ceq 'inconclusive') {
                    $current.state='blocked';$current.reason=$current.acceptance_evidence.reason
                } elseif ($current.acceptance_evidence.status -ceq 'failed') {
                    $current.state='failed';$current.verdict='failed';$current.reason=$current.acceptance_evidence.reason
                } else {
                    $current.state='executed';$current.verdict='passed';$passed[$item.id]=$fingerprint
                }
            }
        }
    } catch {
        $current.state='failed';$current.verdict='failed';$current.reason=$_.Exception.Message
        if ($item.id -ceq 'PLAT-P0-IDENTITY') { $current.state='blocked' }
    }
    if ($current.state -cin @('blocked','not_run')) { $current.verdict='inconclusive' }
    if ($item.id -ceq 'PLAT-P0-IDENTITY' -and $current.verdict -ceq 'inconclusive') {
        $current.result=@{verdict='inconclusive';comparison='INCONCLUSIVE';full_witness_equality=$null;run_id=$record.run_id;reason=$current.reason}
    }
    Save-Json $current (Join-Path $caseDir 'receipt.json')
    $receipt.cases+=@($current)
    Save-Json $receipt (Join-Path $out 'stage-receipt.json')
    Write-Output "$($item.id) $($current.state) $($current.verdict) $($current.reason)"
}
if (@($receipt.cases | Where-Object { $_.verdict -cne 'passed' }).Count) {exit 1}
exit 0
