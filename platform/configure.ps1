param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$CudaRoot,
      [string]$Ptx,[string]$PtxDetail,[string]$Matrix,[string]$Publish)
$ErrorActionPreference='Stop'
$cuda=(Resolve-Path -LiteralPath $CudaRoot).Path
$runtime=@('bin','bin/x64','lib','lib/x64','extras/CUPTI/lib64','extras/CUPTI/lib/x64' | ForEach-Object { Join-Path $cuda $_ } | Where-Object {Test-Path -LiteralPath $_})
$env:PATH=($runtime -join ';')+';'+$env:PATH
$entries=[ordered]@{}
foreach($pair in @(@('ptx',$Ptx),@('ptx-access',$PtxDetail),@('matrix',$Matrix),@('publish',$Publish))){
 $slot,$file=$pair
 if(!$file){continue}
 $binary=(Resolve-Path -LiteralPath $file).Path
 $bin=Split-Path $binary
 $env:GGML_BACKEND_PATH=$bin
 $raw=& $binary capabilities
 if($LASTEXITCODE){throw "Cannot query $binary"}
 $cap=($raw -join [Environment]::NewLine) | ConvertFrom-Json -AsHashtable
 $expected=if($slot -eq 'ptx-access'){'ptx'}else{$slot}
 if($cap.method -ne $expected){throw "Wrong adapter for $slot"}
 if($slot -eq 'ptx' -and $cap.variant -ne 'result'){throw 'PTX default requires the result device variant'}
 if($slot -eq 'ptx-access' -and $cap.variant -ne 'detail'){throw 'PTX access requires a detailed device variant'}
 $products=foreach($product in @((Get-Item -LiteralPath $binary)) + @(Get-ChildItem -File -LiteralPath $bin -Filter '*.dll')){
    [ordered]@{path=$product.FullName;sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $product.FullName).Hash.ToLowerInvariant()}
 }
 $cap['adapter_sha256']=$products[0].sha256
 if($expected -eq 'ptx' -and !$cap.ContainsKey('modes')){
    if($slot -eq 'ptx-access'){$cap['modes']=@('record');$cap['trace_scopes']=@('access')}
    else{$cap['modes']=@('result');$cap['trace_scopes']=@()}
    $cap['replay']=@()
 }
 $entries[$slot]=[ordered]@{binary=$binary;capabilities=$cap;products=@($products)}
}
if($entries.Count -eq 0){throw 'Supply at least one built adapter'}
$target=[IO.Path]::GetFullPath($Destination)
[void][IO.Directory]::CreateDirectory($target)
$path=Join-Path $target 'adapters.local.json'
$manifest=[ordered]@{schema=1;runtime_path=$runtime;adapters=$entries}
$temp=Join-Path $target ("adapters."+[guid]::NewGuid().ToString('N')+'.tmp')
$manifest | ConvertTo-Json -Depth 12 | Set-Content -Encoding utf8NoBOM -LiteralPath $temp
[IO.File]::Move($temp,$path,$true)
if([IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'gpu-ra.ps1')) -ne (Join-Path $target 'gpu-ra.ps1')){
 Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'gpu-ra.ps1') -Destination (Join-Path $target 'gpu-ra.ps1')
}
Write-Output (Join-Path $target 'gpu-ra.ps1')
