# Rebuilds the kenlm wheel for Windows (only needed for a Python other than 3.12, or a new kenlm).
# Needs: Visual Studio 2022 (or Build Tools) with "Desktop development with C++", and a Windows SDK:
#   winget install Microsoft.WindowsSDK.10.0.26100
# Usage (from the repo folder):  powershell -ExecutionPolicy Bypass -File tools\build_kenlm_windows.ps1
# The upstream setup.py drives MSBuild, which fails on many machines; this uses a patched
# setup.py (tools\kenlm_setup_patched.py) that builds with Ninja instead.
$ErrorActionPreference = "Stop"
$Repo = Split-Path $PSScriptRoot -Parent
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * `
      -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ build tools not found" }
$work = Join-Path $env:TEMP "kenlm-build"
Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
New-Item -ItemType Directory $work | Out-Null
Invoke-WebRequest https://files.pythonhosted.org/packages/source/k/kenlm/kenlm-0.3.0.tar.gz -OutFile "$work\kenlm.tar.gz"
tar -xzf "$work\kenlm.tar.gz" -C $work
Copy-Item "$PSScriptRoot\kenlm_setup_patched.py" "$work\kenlm-0.3.0\setup.py" -Force
$cmake = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$bat = @"
@call "$vs\VC\Auxiliary\Build\vcvars64.bat" >nul
@set "PATH=$cmake\CMake\bin;$cmake\Ninja;%PATH%"
"$env:USERPROFILE\.local\bin\uv.exe" build --wheel --python "$Repo\.venv\Scripts\python.exe" --out-dir "$Repo\windows\wheels" "$work\kenlm-0.3.0"
"@
Set-Content "$work\build.bat" $bat -Encoding ascii
cmd /c "$work\build.bat"
Get-ChildItem "$Repo\windows\wheels"
