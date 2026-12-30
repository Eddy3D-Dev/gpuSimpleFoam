# load.ps1 -Overlay <zip of build-exe.sh> -Work <new folder>: without an NVIDIA card, the solvers must
# load, read the ventilated room and stop where the card is missing, not before.
param([Parameter(Mandatory = $true)][string]$Overlay, [Parameter(Mandatory = $true)][string]$Work)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$pins = @{}
foreach ($line in Get-Content (Join-Path $PSScriptRoot 'pins')) { if ($line -match '^([A-Z0-9_]+)=(.*)$') { $pins[$Matches[1]] = $Matches[2].Trim() } }
New-Item -ItemType Directory $Work | Out-Null
function Get-Pinned([string]$Url, [string]$Sha256, [string]$File) {
    Invoke-WebRequest $Url -OutFile $File -UseBasicParsing
    if ((Get-FileHash $File).Hash -ne $Sha256) { throw "SHA-256 of $Url differs" }
}
$zip = Join-Path $Work 'of.zip'
Get-Pinned "https://github.com/dhanninacs/foamWin/releases/download/$($pins['FOAMWIN_TAG'])/OF14-win.zip" $pins['FOAMWIN_ZIP_SHA256'] $zip
Expand-Archive $zip (Join-Path $Work 'of')
Expand-Archive $Overlay (Join-Path $Work 'overlay')
# What AmgX loads from the CUDA runtime
$cuda = Join-Path $Work 'cuda'
New-Item -ItemType Directory $cuda | Out-Null
foreach ($p in ($pins['CUDA_RUNTIME'] -split '\s+')) {
    $path, $sha = $p -split '=', 2
    $f = Join-Path $Work 'rt.zip'
    Get-Pinned "https://developer.download.nvidia.com/compute/cuda/redist/$path" $sha $f
    Expand-Archive $f (Join-Path $Work 'rt') -Force
}
Get-ChildItem (Join-Path $Work 'rt') -Recurse -Filter *.dll | Copy-Item -Destination $cuda -Force
. (Get-ChildItem (Join-Path $Work 'of') -Recurse -Filter of14-shell.ps1 | Select-Object -First 1).FullName -Quiet
$bin = Join-Path $Work 'overlay\bin\amgx'
$env:PATH = "$bin;$env:FOAM_APPBIN\amgx;$cuda;$env:PATH"
$ErrorActionPreference = 'Continue'
$case = Join-Path $Work 'room'
Copy-Item -Recurse (Join-Path (Split-Path $PSScriptRoot) 'tests\ventilatedRoom\case') $case
Set-Location $case
foreach ($c in 'blockMesh', 'createZones') { & $c > "log.$c" 2>&1; if ($LASTEXITCODE -ne 0) { Get-Content "log.$c" -Tail 40; throw "$c failed" } }
foreach ($s in 'gpuSimpleFoam', 'gpuPimpleFoam', 'gpuFluidFoam') {
    & "$bin\$s.exe" -help > "log.$s" 2>&1
    if ($LASTEXITCODE -ne 0) { Get-Content "log.$s"; throw "$s -help ended with $LASTEXITCODE" }
    "$s loads"
}
# foamRun itself does not find a wall's heat load in this FoamWin; a case has to name the library.
$plain = & foamRun 2>&1 | Out-String
"foamRun as written: exit $LASTEXITCODE, unknown type: $($plain -match 'Unknown patchField type externalTemperature')"
$named = & foamRun -libs '("libcoupledThermophysicalTransportModels.so")' 2>&1 | Out-String
"foamRun with the library named: exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { $named }
Get-ChildItem -Directory | Where-Object Name -match '^[1-9]' | Remove-Item -Recurse
$log = & "$bin\gpuFluidFoam.exe" 2>&1 | Out-String
$log
if ($log -notmatch 'GPU set-up failed') { throw 'gpuFluidFoam did not get as far as the card' }
exit 0
