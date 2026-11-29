param([Parameter(Mandatory)][string]$RunDir,[Parameter(Mandatory)][string]$ResourceRoot,
 [Parameter(Mandatory)][string]$Config,[Parameter(Mandatory)][string]$Manifest,
 [Parameter(Mandatory)][string]$Model,[Parameter(Mandatory)][string]$PromptFile,[switch]$FreshOnly)
$ErrorActionPreference='Stop'
function Assert([bool]$ok,[string]$why){if(!$ok){throw $why}}
$root=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cfg=Get-Content -Raw -Encoding utf8 -LiteralPath $Config | ConvertFrom-Json -AsHashtable
$method=$cfg.parameters.method
$media=Join-Path $root $cfg.parameters.media
$entry=Join-Path $root 'platform/gpu-ra.ps1'
Assert ((Resolve-Path -LiteralPath $ResourceRoot).Path -eq (Resolve-Path -LiteralPath $env:GPU_RA_RESOURCE_ROOT).Path) 'Full resource root mismatch'
Assert ((Get-FileHash -LiteralPath $Model).Hash -eq $cfg.parameters.model_sha256) 'Model input mismatch'
Assert ((Get-FileHash -LiteralPath $PromptFile).Hash -eq $cfg.parameters.prompt_sha256) 'Prompt input mismatch'
Assert (!(Test-Path -LiteralPath $RunDir)) 'Run output already exists'
[void][IO.Directory]::CreateDirectory($RunDir)
$env:GPU_RA_ADAPTERS=(Resolve-Path -LiteralPath $Manifest).Path
$manifestHash=(Get-FileHash -LiteralPath $Manifest).Hash
$budget=$cfg.parameters.timeout_seconds
$pwsh=(Get-Process -Id $PID).Path
$prefix=(Resolve-Path -LiteralPath $ResourceRoot).Path.TrimEnd('\')+'\'
$registry=Get-Content -Raw -Encoding utf8 -LiteralPath $Manifest | ConvertFrom-Json -AsHashtable
$expectedBinary=(Resolve-Path -LiteralPath $registry.adapters[$method].binary).Path
function Probe([int]$AdapterPid=0){
 $processes=@(Get-CimInstance Win32_Process)
 Assert (@($processes | Where-Object {$_.ProcessId -eq 4 -and $_.Name -eq 'System'}).Count -eq 1) 'Host process visibility missing'
 $parent=($processes | Where-Object ProcessId -eq $PID).ParentProcessId
 $skip=@($PID,$parent,$AdapterPid)
 if($AdapterPid){
    $owned=@($processes | Where-Object {$_.ParentProcessId -eq $AdapterPid -and $_.ExecutablePath -eq $expectedBinary})
    Assert ($owned.Count -le 1) 'Multiple native adapter children'
    $skip+=@($owned | ForEach-Object ProcessId)
 }
 $names=@('nvcc.exe','cl.exe','ninja.exe','ptxas.exe','cmake.exe','realgpu_llama.exe','gpu_ffn.exe','f_candidate.exe','f_clock.exe')
 $conflict=@($processes | Where-Object {$skip -notcontains $_.ProcessId -and ($_.Name -in $names -or ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase) -and $_.Name.EndsWith('.exe',[StringComparison]::OrdinalIgnoreCase)))})
 Assert ($conflict.Count -eq 0) ("Concurrent scientific/build process: "+(($conflict | ForEach-Object {"$($_.Name)#$($_.ProcessId)"}) -join ','))
}
function Call-Adapter([string]$Label,[string[]]$Values,[bool]$ExpectPass=$true){
 Probe
 $info=[Diagnostics.ProcessStartInfo]::new($pwsh);$info.UseShellExecute=$false;$info.CreateNoWindow=$true
 $info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
 foreach($word in @('-NoProfile','-File',$entry)+$Values){[void]$info.ArgumentList.Add($word)}
 $p=[Diagnostics.Process]::Start($info);$watch=[Diagnostics.Stopwatch]::StartNew()
 $out=$p.StandardOutput.ReadToEndAsync();$err=$p.StandardError.ReadToEndAsync();[long]$peak=0
 try{
    while(!$p.WaitForExit(1000)){
        Assert ($watch.Elapsed.TotalSeconds -lt $budget) "Timeout in $Label"
        if([int]$watch.Elapsed.TotalSeconds%5 -eq 0){Probe $p.Id}
        foreach($child in @(Get-Process -Name "gpu-ra-$method" -ErrorAction SilentlyContinue)){
            $peak=[Math]::Max($peak,[long]$child.PeakWorkingSet64)
        }
    }
 }finally{if(!$p.HasExited){$p.Kill($true);$p.WaitForExit()}}
 $stdout=$out.GetAwaiter().GetResult();$stderr=$err.GetAwaiter().GetResult();$watch.Stop()
 [IO.File]::WriteAllText((Join-Path $RunDir "$Label.log"),$stderr)
 [IO.File]::WriteAllText((Join-Path $RunDir "$Label.stdout"),$stdout)
 $cost=[ordered]@{argv=$Values;exit_code=$p.ExitCode;process_wall_seconds=$watch.Elapsed.TotalSeconds;peak_working_set_bytes=$peak}
 $cost | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8NoBOM -LiteralPath (Join-Path $RunDir "$Label.process.json")
 Assert (($p.ExitCode -eq 0) -eq $ExpectPass) "$Label unexpected exit $($p.ExitCode): $stderr"
 if($ExpectPass){return ($stdout | ConvertFrom-Json -AsHashtable)}
 return $stderr
}
if($FreshOnly){
 $installed=Join-Path (Split-Path -Parent $Manifest) 'gpu-ra.ps1'
 Assert ((Get-FileHash -LiteralPath $installed).Hash -eq (Get-FileHash -LiteralPath $entry).Hash) 'Installed dispatcher differs'
 $entry=$installed
}
$cap=Call-Adapter 'capabilities' @('capabilities')
Assert (@($cap.adapters | Where-Object method -eq $method).Count -gt 0) 'Installed adapter not visible'
$common=@('run','--method',$method,'--model',$Model,'--prompt-file',$PromptFile,'--max-new-tokens','1','--media-config',$media)
if($FreshOnly){
 $modelResult=Call-Adapter 'fresh' $common
 Assert ($modelResult.status -eq 'passed' -and $modelResult.drained -and
         !$modelResult.effective.native_reference -and !$modelResult.record.enabled) 'Fresh matrix route'
 Assert ($modelResult.prompt_tokens.Count -eq 44 -and $modelResult.tokens.Count -eq 1 -and
         $modelResult.tokens[0] -eq 32 -and $modelResult.stop -eq 'max_new_tokens') 'Fresh matrix output'
 Assert ($modelResult.compute_table_ms -gt 0 -and $modelResult.compute_table_sha256 -match '^[0-9a-f]{64}$' -and
         $modelResult.compute_segments -gt 0 -and $modelResult.matrix_releases -eq 3 -and
         $modelResult.media.requests -eq 4608 -and $modelResult.media.drained) 'Fresh table or matrix dependencies'
 Assert ($modelResult.effective.adapter_sha256 -eq $registry.adapters.matrix.capabilities.adapter_sha256 -and
         (Get-FileHash -LiteralPath $Manifest).Hash -eq $manifestHash) 'Installed identity changed'
 Assert (@(Get-ChildItem -Directory -LiteralPath $RunDir).Count -eq 0) 'Unexpected output directories'
 [ordered]@{status='passed';method='matrix';case='fresh native table';result=$modelResult;manifest_sha256=$manifestHash} |
     ConvertTo-Json -Depth 18 | Set-Content -Encoding utf8NoBOM -LiteralPath (Join-Path $RunDir 'acceptance.json')
 return
}
$evidence=@{}
$table=Join-Path $RunDir 'compute-table.json'
foreach($arm in 'native','result','record'){
 $options=@($common)+@('--output',(Join-Path $RunDir $arm),'--verify-dir',(Join-Path $RunDir "$arm-witness"))
 if($arm -eq 'native'){$options+='--native-reference'}
 if($method -eq 'matrix'){
    if($arm -eq 'native'){$options+=@('--save-compute-table',$table)}else{$options+=@('--compute-table',$table)}
 }
 if($arm -eq 'record'){$options+=@('--mode','record','--trace-scope','media','--trace-dir',(Join-Path $RunDir 'trace'))}
 $res=Call-Adapter $arm $options
 Assert ($res.status -eq 'passed' -and $res.drained -and $res.tokens.Count -eq 1 -and $res.tokens[0] -eq 32 -and $res.prompt_tokens.Count -eq 44) "$arm numerical/terminal state"
 $file=Join-Path $RunDir "$arm-witness/logits-0.f32"
 $evidence[$arm]=@{digest=(Get-FileHash -LiteralPath $file).Hash.ToLowerInvariant();words=(Get-Item -LiteralPath $file).Length/4;result=$res}
 Assert ($evidence[$arm].words -eq $res.vocab_size -and $res.vocab_size -eq 151936) 'Incomplete vocabulary witness'
 if($arm -ne 'native'){
    Assert ($evidence[$arm].digest -eq $evidence['native'].digest -and $res.media.drained) "$arm complete logits or terminal"
    if($method -eq 'matrix'){
        Assert ($res.matrix_releases -eq 3 -and $res.media.requests -eq 4608 -and $res.media.compute_ps -gt 0 -and $res.media.wait_ps -gt 0) 'Matrix dependencies'
        Assert ($res.compute_table_sha256 -eq $evidence['native'].result.compute_table_sha256) 'Compute table changed'
    }else{
        Assert ($res.media.requests -eq 36864 -and $res.media.batches -eq 4608 -and $res.media.publications -eq 3 -and $res.verified_published_bytes -eq 18874368) 'Publish coverage/visibility'
    }
 }
 Assert ($res.record.enabled -eq ($arm -eq 'record')) "$arm trace selection"
}
$cleanArgs=@($common)
if($method -eq 'matrix'){$cleanArgs+=@('--compute-table',$table)}
$clean=Call-Adapter 'clean' $cleanArgs
Assert ($clean.drained -and $clean.tokens[0] -eq $evidence.native.result.tokens[0] -and !$clean.record.enabled) 'Default result path'
if($method -eq 'publish'){Assert ($clean.verified_published_bytes -eq 0 -and $clean.media.publications -eq 3) 'Clean run still performed optional readback or missed publication'}
$evidence['clean']=@{result=$clean}
Assert ($evidence.record.result.record.complete -and $evidence.record.result.record.exact_replay) 'Incomplete live trace'
$replay=Call-Adapter 'replay' @('replay','--trace',(Join-Path $RunDir 'trace'))
Assert ($replay.drained -and $replay.media.model_end_ps -eq $evidence.record.result.media.model_end_ps -and $replay.media.requests -eq $evidence.record.result.media.requests) 'Recomputed media terminal'
$bad=Call-Adapter 'unsupported' (@($common)+@('--mode','record','--trace-scope','access','--trace-dir',(Join-Path $RunDir 'unsupported'))) $false
Assert ($bad -match 'trace-scope media' -and !(Test-Path -LiteralPath (Join-Path $RunDir 'unsupported'))) 'Unsupported combination lacks specific diagnostic'
Assert ((Get-FileHash -LiteralPath $Manifest).Hash -eq $manifestHash) 'Adapter installation changed'
[ordered]@{status='passed';method=$method;manifest_sha256=$manifestHash;logits_sha256=$evidence.native.digest;arms=$evidence;replay=$replay;
 unsupported_error=$bad} | ConvertTo-Json -Depth 16 | Set-Content -Encoding utf8NoBOM -LiteralPath (Join-Path $RunDir 'acceptance.json')
