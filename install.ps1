# MedDictate installer for Windows 10/11 (NVIDIA GPU CUDA BF16/FP32 or lossless ONNX FP32 CPU).
# Run from the repository folder:  double-click install.bat  (or: powershell -ExecutionPolicy Bypass -File install.ps1)
# Options:
#   -Cpu          force CPU + lossless ONNX Runtime FP32 (ignore NVIDIA GPU)
#   -Reconfigure  refresh hardware settings in existing config.json
#   -NoShortcuts  skip Desktop/Start menu shortcuts (used by MedDictate-Setup-Windows.exe)
#   -PauseOnExit  keep window open at the end so the user can review the summary (used by Setup .exe)
#   -AcceptTerms  mark Google HAI-DEF terms as already accepted in the Setup wizard
param([switch]$Cpu, [switch]$Reconfigure, [switch]$NoShortcuts, [switch]$PauseOnExit, [switch]$AcceptTerms)

# Use Continue so native stderr output (uv progress, notices) never triggers false
# NativeCommandError crashes in Windows PowerShell 5.1; critical steps check $LASTEXITCODE.
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$App = $PSScriptRoot
Set-Location $App
$LogFile = Join-Path $App "install.log"
$TranscriptActive = $false

function Start-InstallLog([switch]$Append) {
    try {
        if ($Append) {
            Start-Transcript -Path $LogFile -Append | Out-Null
        } else {
            Start-Transcript -Path $LogFile -Force | Out-Null
        }
        $script:TranscriptActive = $true
    } catch {
        $script:TranscriptActive = $false
    }
}

function Stop-InstallLog {
    if ($script:TranscriptActive) {
        try { Stop-Transcript | Out-Null } catch {}
        $script:TranscriptActive = $false
    }
}

function Say($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }

function Pause-Console([string]$Prompt = "Press Enter to close") {
    if (-not $env:CI) {
        Write-Host ""
        try { Read-Host $Prompt | Out-Null } catch {}
    }
}

Start-InstallLog
$ExitCode = 0

try {
    # ---------------------------------------------------------------- License acceptance (HAI-DEF)
    $termsStamp = Join-Path $App "models\medasr\.terms_accepted"
    if (-not $AcceptTerms -and -not (Test-Path $termsStamp) -and -not $env:CI) {
        Write-Host @"

MedDictate & Google MedASR Disclaimer / License Notice:
  - MedDictate is an independent personal project (not an official Google product).
  - NOT HIPAA-compliant, NOT FDA-cleared, provided "AS IS" with no guarantees for any use.
  - You are solely responsible for complying with local laws/guidelines and verifying all transcripts.
  - Model weights/ONNX derivative are subject to Google HAI-DEF Terms of Use (Section 3.2):
      https://developers.google.com/health-ai-developer-foundations/terms
"@ -ForegroundColor Yellow
        $ans = Read-Host "Do you accept the Google HAI-DEF Terms of Use? [Y/n]"
        if ($ans -and $ans.Trim().ToLower() -notin @("y", "yes")) {
            throw "Installation cancelled (license terms not accepted)."
        }
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $App "models\medasr") | Out-Null
    Set-Content -Path $termsStamp -Value "Accepted $(Get-Date -Format o)" -Encoding UTF8

    # ---------------------------------------------------------------- uv + Python 3.12
    $uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
    if (-not $uv) { $uv = "$env:USERPROFILE\.local\bin\uv.exe" }
    if (-not (Test-Path $uv)) {
        Say "Installing uv (Python package manager from astral.sh)"
        powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
        if ($LASTEXITCODE -ne 0) { throw "uv install failed (exit code $LASTEXITCODE)" }
    }
    if (-not (Test-Path $uv)) { throw "uv was not found after install. Open a new terminal and run install.bat again." }

    Say "Creating Python 3.12 environment (.venv)"
    if (-not (Test-Path "$App\.venv\Scripts\python.exe")) {
        & $uv venv --python 3.12 "$App\.venv"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.12 virtual environment" }
    }
    $env:VIRTUAL_ENV = "$App\.venv"
    $py = "$App\.venv\Scripts\python.exe"

    # ---------------------------------------------------------------- Hardware detection & profile
    Say "Detecting system hardware and optimal acceleration"
    $detectArgs = @("$App\tools\detect_hardware.py")
    if ($Cpu) { $detectArgs += "--force-cpu" }
    $profileJson = & $py @detectArgs
    if ($LASTEXITCODE -ne 0) { throw "Hardware detection failed" }
    $profile = ($profileJson -join "`n") | ConvertFrom-Json
    $rec = $profile.recommended

    Write-Host "    $($rec.reason)" -ForegroundColor Green

    # ---------------------------------------------------------------- PyTorch (CUDA cu128/cu124 or CPU)
    $torchIdx = $rec.torch_index
    if ($rec.backend -eq "cuda") {
        Say "Installing PyTorch with CUDA ($torchIdx) for $($profile.gpu.name)"
        & $uv pip install --reinstall-package torch --reinstall-package torchaudio torch torchaudio --index-url "https://download.pytorch.org/whl/$torchIdx"
    } else {
        Say "Installing CPU PyTorch + ONNX Runtime (lossless FP32 CPU acceleration)"
        & $uv pip install --reinstall-package torch --reinstall-package torchaudio torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    }
    if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed (exit code $LASTEXITCODE)" }

    # ---------------------------------------------------------------- app packages
    Say "Installing MedDictate packages (Transformers 5.x + audio/tray stack)"
    & $uv pip install -r "$App\requirements-windows.txt"
    if ($LASTEXITCODE -ne 0) { throw "Package install failed (exit code $LASTEXITCODE)" }

    if ($rec.install_onnx) {
        Say "Installing ONNX Runtime (lossless FP32 CPU acceleration)"
        & $uv pip install onnxruntime
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ONNX Runtime install skipped; MedDictate will use PyTorch CPU." -ForegroundColor Yellow
        }
    }

    # ---------------------------------------------------------------- kenlm (medical language model)
    Say "Installing kenlm (for Google's 6-gram medical language model)"
    $wheel = Get-ChildItem "$App\windows\wheels\kenlm-*-cp312-*win_amd64.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($wheel) { & $uv pip install $wheel.FullName } else { & $uv pip install kenlm==0.3.0 }
    & $py -c "import kenlm" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "kenlm could not load. Installing the Microsoft Visual C++ runtime and retrying..." -ForegroundColor Yellow
        winget install --id Microsoft.VCRedist.2015+.x64 --silent --accept-package-agreements --accept-source-agreements
        & $py -c "import kenlm" 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "kenlm is unavailable: MedDictate will still work, without the language model. See README (Building kenlm)." -ForegroundColor Yellow
        }
    }

    # ---------------------------------------------------------------- Write hardware-tuned config.json
    Say "Applying hardware-tuned settings to config.json"
    $cfgArgs = @("$App\tools\detect_hardware.py", "--write-config")
    if ($Cpu) { $cfgArgs += "--force-cpu" }
    if ($Reconfigure) { $cfgArgs += "--reconfigure" }
    & $py @cfgArgs | Out-Null

    # ---------------------------------------------------------------- Download verified model assets (no HF login)
    $modelProfile = $rec.backend
    if ($modelProfile -eq "onnx-cpu") {
        & $py -c "import onnxruntime" 2>$null
        if ($LASTEXITCODE -ne 0) { $modelProfile = "cpu" }
    }
    Say "Downloading verified MedASR model assets ($modelProfile - no Hugging Face login required)"
    & $py "$App\tools\download_models.py" --profile $modelProfile
    if ($LASTEXITCODE -ne 0) { throw "Model download failed. Check your internet connection and re-run setup." }

    # ---------------------------------------------------------------- Offline self-test
    Say "Self-test: verifying 100% offline transcription on Google's medical sample"
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    & $py "$App\meddictate.py" --selftest
    if ($LASTEXITCODE -ne 0) { throw "Self-test failed. See $App\meddictate.log and $LogFile" }

    # ---------------------------------------------------------------- shortcuts
    if (-not $NoShortcuts) {
        Say "Creating MedDictate shortcuts (Desktop and Start menu)"
        $ws = New-Object -ComObject WScript.Shell
        $targets = ([Environment]::GetFolderPath("Desktop") + "\MedDictate.lnk"), ([Environment]::GetFolderPath("Programs") + "\MedDictate.lnk")
        foreach ($p in $targets) {
            $s = $ws.CreateShortcut($p)
            $s.TargetPath = "$App\.venv\Scripts\pythonw.exe"
            $s.Arguments = "`"$App\meddictate_win.py`""
            $s.WorkingDirectory = $App
            $s.IconLocation = "$App\icon.ico"
            $s.Description = "MedDictate - local medical dictation"
            $s.Save()
        }
    }

    Say "Done! Configured profile: $($rec.backend.ToUpper())"
    Write-Host "Start MedDictate from the Desktop or Start Menu shortcut, then tap Right Ctrl to dictate." -ForegroundColor Green
    if ($PauseOnExit) {
        Pause-Console "Setup succeeded! Press Enter to finish"
    }
} catch {
    $ExitCode = 1
    Write-Host "`nERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Install log : $LogFile" -ForegroundColor Yellow
    Write-Host "App log     : $(Join-Path $App 'meddictate.log')" -ForegroundColor Yellow
    Write-Host "You can re-run setup anytime via Start Menu -> MedDictate -> Re-run Hardware Setup." -ForegroundColor Yellow
    Pause-Console "Setup encountered an error. Press Enter to close"
} finally {
    Stop-InstallLog
}

exit $ExitCode
