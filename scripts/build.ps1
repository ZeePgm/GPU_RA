#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$BuildRoot = (Join-Path $PSScriptRoot '../build'),
    [string]$Python = 'python',
    [string]$LlamaRepository,
    [switch]$WithAccessTrace,
    [ValidateRange(1, 128)][int]$Jobs = 6
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildRoot)
if (-not $CudaRoot) { throw 'Set CUDA_PATH or pass -CudaRoot.' }
$cuda = (Resolve-Path -LiteralPath $CudaRoot).Path
$pythonExe = (Get-Command $Python -CommandType Application).Source | Select-Object -First 1
$llama = Join-Path $build 'dependencies/llama.cpp'
$prepare = @((Join-Path $PSScriptRoot 'prepare.py'), $llama)
if ($LlamaRepository) {
    if (Test-Path -LiteralPath $LlamaRepository) { $LlamaRepository = (Resolve-Path -LiteralPath $LlamaRepository).Path }
    $prepare += @('--repository', $LlamaRepository)
}
& $pythonExe @prepare
if ($LASTEXITCODE) { throw 'Could not prepare the pinned llama.cpp dependency.' }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Install Visual Studio 2022 with the x64 C++ and CMake tools.' }
$env:VSLANG = '1033'
& (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$cmake = Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja = Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
$env:CUDA_PATH = $cuda
$env:PATH = (Join-Path $cuda 'bin') + ';' + (Join-Path $cuda 'bin/x64') + ';' + $env:PATH

$variants = @('result', 'native')
if ($WithAccessTrace) { $variants += 'detail' }
foreach ($variant in $variants) {
    $dir = Join-Path $build $variant
    & $cmake -S $root -B $dir -G Ninja '-DCMAKE_BUILD_TYPE=Release' "-DCMAKE_MAKE_PROGRAM=$ninja" `
        "-DLLAMA_SOURCE=$llama" "-DPython3_EXECUTABLE=$pythonExe" "-DCUDAToolkit_ROOT=$cuda" `
        "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc.exe" '-DCMAKE_CUDA_ARCHITECTURES=120a-real' "-DGPU_RA_VARIANT=$variant"
    if ($LASTEXITCODE) { throw "CMake configuration failed for $variant." }
    & $cmake --build $dir --target adapters --parallel $Jobs
    if ($LASTEXITCODE) { throw "Build failed for $variant." }
}
$registry = @{
    Destination = (Join-Path $build 'install')
    CudaRoot = $cuda
    Ptx = (Join-Path $build 'result/bin/gpu-ra-ptx.exe')
    Matrix = (Join-Path $build 'native/bin/gpu-ra-matrix.exe')
    Publish = (Join-Path $build 'native/bin/gpu-ra-publish.exe')
}
if ($WithAccessTrace) { $registry.PtxDetail = Join-Path $build 'detail/bin/gpu-ra-ptx.exe' }
& (Join-Path $PSScriptRoot 'configure.ps1') @registry
