param(
 [Parameter(Mandatory)][string]$CudaRoot,
 [Parameter(Mandatory)][string]$BaseBuild,
 [Parameter(Mandatory)][string]$BuildRoot,
 [int]$Jobs=4
)
$ErrorActionPreference='Stop'
if($Jobs -lt 1){throw 'Jobs must be positive'}
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=& $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if(!$vs){throw 'Visual Studio 2022 C++ build tools are required'}
$env:VSLANG='1033'
& (Join-Path $vs 'Common7/Tools/Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$cuda=(Resolve-Path -LiteralPath $CudaRoot).Path
$base=(Resolve-Path -LiteralPath $BaseBuild).Path
$env:CUDA_PATH=$cuda
$env:CUDACXX=Join-Path $cuda 'bin/nvcc.exe'
$env:PATH=(Join-Path $cuda 'bin')+';'+(Join-Path $cuda 'bin/x64')+';'+$env:PATH
$cmake=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
& $cmake -S $PSScriptRoot -B $BuildRoot -G Ninja '-DCMAKE_BUILD_TYPE=Release' "-DBASE_BUILD=$base" "-DCUDAToolkit_ROOT=$cuda" "-DCMAKE_MAKE_PROGRAM=$ninja"
if($LASTEXITCODE){throw 'Configure failed'}
& $cmake --build $BuildRoot --target gpu-ra-matrix --parallel $Jobs
if($LASTEXITCODE){throw 'Build failed'}
$bin=Join-Path $base 'bin'
if(!(Test-Path -LiteralPath (Join-Path $bin 'llama.dll'))){$bin=Join-Path (Split-Path $base) 'bin'}
$dest=Join-Path $BuildRoot 'bin'
foreach($name in 'llama.dll','ggml.dll','ggml-base.dll','ggml-cpu.dll','ggml-cuda.dll'){
 Copy-Item -LiteralPath (Join-Path $bin $name) -Destination (Join-Path $dest $name)
}
