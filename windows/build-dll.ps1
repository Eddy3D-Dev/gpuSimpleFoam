# The CUDA half of the Windows build: gpuSimple.dll and its import library, built from this checkout by
# FoamWin's own scripts/build-gpusimple.ps1 (nvcc + MSVC), so the flags are the ones FoamWin is built with.
# The OpenFOAM half is build-exe.sh. Pins: windows/pins.
#
#   windows\build-dll.ps1 -Work <new folder> -Out <new folder>
#
# Needs Visual Studio 2022's C++ tools and git. The CUDA 12 compiler is fetched from NVIDIA, no install.
param(
    [Parameter(Mandatory = $true)][string]$Work,
    [Parameter(Mandatory = $true)][string]$Out
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$pins = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $PSScriptRoot 'pins')) {
    if ($line -match '^([A-Z0-9_]+)=(.*)$') { $pins[$Matches[1]] = $Matches[2].Trim() }
}
foreach ($dir in $Work, $Out) {
    if (Test-Path -LiteralPath $dir) { throw "Folder already exists: $dir" }
    New-Item -ItemType Directory -Path $dir | Out-Null
}
$Work = (Resolve-Path -LiteralPath $Work).Path
$Out = (Resolve-Path -LiteralPath $Out).Path

function Get-Pinned([string]$Url, [string]$Sha256, [string]$File) {
    Invoke-WebRequest $Url -OutFile $File -UseBasicParsing
    $actual = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $Sha256) { throw "SHA-256 of $Url is $actual, expected $Sha256" }
}
function Invoke-Git { & git @args; if ($LASTEXITCODE -ne 0) { throw "git $args failed" } }

# 1. The CUDA 12 compiler: NVIDIA's redistributable packages, merged into one toolkit folder.
$cuda = Join-Path $Work 'cuda'
New-Item -ItemType Directory -Path $cuda | Out-Null
foreach ($name in 'CUDA_NVCC', 'CUDA_CUDART', 'CUDA_CCCL') {
    $zip = Join-Path $Work "$name.zip"
    Get-Pinned "https://developer.download.nvidia.com/compute/cuda/redist/$($pins["${name}_ZIP"])" $pins["${name}_SHA256"] $zip
    $unpacked = Join-Path $Work $name
    Expand-Archive -LiteralPath $zip -DestinationPath $unpacked
    Copy-Item -Path (Join-Path $unpacked '*\*') -Destination $cuda -Recurse -Force
}

# 2. FoamWin's own AmgX library, and an import library made from what it exports.
$foamWinZip = Join-Path $Work 'OF14-win.zip'
Get-Pinned "https://github.com/dhanninacs/foamWin/releases/download/$($pins['FOAMWIN_TAG'])/OF14-win.zip" $pins['FOAMWIN_ZIP_SHA256'] $foamWinZip
$amgx = Join-Path $Work 'amgx'
New-Item -ItemType Directory -Path $amgx | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($foamWinZip)
try {
    $entry = $archive.Entries | Where-Object { $_.FullName -like '*/bin/amgx/amgxsh.dll' } | Select-Object -First 1
    if (-not $entry) { throw 'OF14-win.zip holds no bin/amgx/amgxsh.dll' }
    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $amgx 'amgxsh.dll'))
}
finally { $archive.Dispose() }
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio C++ build tools not found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
cmd /c "`"$vcvars`" >nul 2>&1 && cd /d `"$amgx`" && dumpbin /nologo /exports amgxsh.dll > exports.txt"
if ($LASTEXITCODE -ne 0) { throw 'dumpbin failed on amgxsh.dll' }
$names = Get-Content (Join-Path $amgx 'exports.txt') | ForEach-Object { if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(AMGX_\w+)') { $Matches[1] } }
if ($names.Count -lt 50) { throw "only $($names.Count) AMGX_ exports found in amgxsh.dll" }
"LIBRARY amgxsh.dll`r`nEXPORTS`r`n" + ($names -join "`r`n") | Out-File (Join-Path $amgx 'amgxsh.def') -Encoding ascii
cmd /c "`"$vcvars`" >nul 2>&1 && cd /d `"$amgx`" && lib /nologo /def:amgxsh.def /machine:x64 /out:amgxsh.lib"
if ($LASTEXITCODE -ne 0) { throw 'lib failed for amgxsh.lib' }

# 3. FoamWin's build script and AmgX's headers, each at its pinned commit.
Invoke-Git clone -q --depth 1 --filter=blob:none --sparse --branch $pins['FOAMWIN_TAG'] https://github.com/dhanninacs/foamWin.git (Join-Path $Work 'foamwin')
Invoke-Git -C (Join-Path $Work 'foamwin') sparse-checkout set scripts
$dir = Join-Path $Work 'amgx-src'
Invoke-Git init -q $dir
Invoke-Git -C $dir fetch -q --depth 1 https://github.com/NVIDIA/AMGX.git $pins['AMGX_COMMIT']
Invoke-Git -C $dir checkout -q FETCH_HEAD

# 4. gpuSimple.dll
$build = Join-Path $Work 'dll'
& (Join-Path $Work 'foamwin\scripts\build-gpusimple.ps1') -Source (Split-Path $PSScriptRoot) -AmgX $amgx `
    -AmgXInclude (Join-Path $Work 'amgx-src\include') -Build $build -Cuda $cuda -Architectures $pins['CUDA_ARCHS']
foreach ($f in 'gpuSimple.dll', 'gpuSimple.lib', 'gpuSimple.h', 'gpuSimple.cu', 'build.log') { Copy-Item -LiteralPath (Join-Path $build $f) -Destination $Out }
Copy-Item -LiteralPath (Join-Path $amgx 'amgxsh.lib') -Destination $Out
Copy-Item -LiteralPath (Join-Path $Work 'amgx-src\include') -Destination (Join-Path $Out 'amgx-include') -Recurse
Get-ChildItem -LiteralPath $Out | ForEach-Object { '{0,12} {1}' -f $_.Length, $_.Name }
