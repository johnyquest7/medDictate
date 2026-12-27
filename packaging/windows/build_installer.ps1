# Build MedDictate-Setup-Windows.exe (Inno Setup 6) and MedDictate-Windows-Portable.zip.
# Usage (from repo root or packaging\windows):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 [-Version 1.1.0]
param([string]$Version = "1.1.0")

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Dist = Join-Path $Repo "dist"
New-Item -ItemType Directory -Force -Path $Dist | Out-Null

# 1. Build Portable ZIP (for users who prefer extract + double-click install.bat)
$Stage = Join-Path $Dist "MedDictate-Windows-Portable"
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $Stage, "$Stage\tools", "$Stage\windows\wheels" | Out-Null

$RootFiles = @(
    "meddictate.py", "meddictate_win.py", "medasr_mlx.py",
    "requirements-windows.txt", "install.ps1", "install.bat",
    "icon.ico", "icon.png", "README.md"
)
foreach ($f in $RootFiles) { Copy-Item (Join-Path $Repo $f) $Stage -Force }
Copy-Item (Join-Path $Repo "packaging\legal\HAI_DEF_NOTICE.txt") (Join-Path $Stage "Notice") -Force
Copy-Item (Join-Path $Repo "packaging\legal\INSTALLER_LICENSE.txt") (Join-Path $Stage "LICENSE_HAI_DEF.txt") -Force
Copy-Item (Join-Path $Repo "tools\*") "$Stage\tools" -Force
Copy-Item (Join-Path $Repo "windows\wheels\*") "$Stage\windows\wheels" -Force

$ZipPath = Join-Path $Dist "MedDictate-Windows-Portable.zip"
Remove-Item -Force $ZipPath -ErrorAction SilentlyContinue
Compress-Archive -Path $Stage -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item -Recurse -Force $Stage
Write-Host "Built portable archive: $ZipPath" -ForegroundColor Green

# 2. Build MedDictate-Setup-Windows.exe using Inno Setup 6
$iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
if (-not $iscc) {
    $candidates = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $iscc = $c; break }
    }
}
if (-not $iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install via: winget install JRSoftware.InnoSetup"
}

$IssFile = Join-Path $PSScriptRoot "MedDictate.iss"
& $iscc "/DAppVersion=$Version" $IssFile
if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE" }

Write-Host "Built Windows installer: $(Join-Path $Dist 'MedDictate-Setup-Windows.exe')" -ForegroundColor Green
