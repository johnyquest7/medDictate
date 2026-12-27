# MedDictate installer for Windows 10/11 (NVIDIA GPU CUDA BF16/FP32 or lossless ONNX FP32 CPU).
# Run from the repository folder:  double-click install.bat  (or: powershell -ExecutionPolicy Bypass -File install.ps1)
# Options:
#   -Cpu          force CPU + lossless ONNX Runtime FP32 (ignore NVIDIA GPU)
#   -Reconfigure  refresh hardware settings in existing config.json
#   -NoShortcuts  skip Desktop/Start menu shortcuts (used by MedDictate-Setup-Windows.exe)
#   -PauseOnExit  keep window open at the end so the user can review the summary (used by Setup .exe)
param([switch]$Cpu, [switch]$Reconfigure, [switch]$NoShortcuts, [switch]$PauseOnExit)

# Use Continue so native stderr output (uv progress, HF notices) never triggers false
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
        & $uv pip install onnxruntime onnx onnxscript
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

    # ---------------------------------------------------------------- Hugging Face access (MedASR is gated)
    Say "Checking Hugging Face access to google/medasr"
    $hfReady = $false
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        $hfStatus = (& $py "$App\tools\check_hf_access.py" 2>&1) -join "`n"
        $hfCode = $LASTEXITCODE
        if ($hfCode -eq 0) {
            Write-Host "    Hugging Face access verified ($hfStatus)." -ForegroundColor Green
            $hfReady = $true
            break
        } elseif ($hfCode -eq 10) {
            Write-Host @"

MedASR is a gated Google model on Hugging Face. Before continuing:
  1. Sign in at https://huggingface.co and click "Agree and access repository" at:
       https://huggingface.co/google/medasr
  2. Log in below (either via browser OAuth, or paste a READ token from
       https://huggingface.co/settings/tokens )
"@ -ForegroundColor Yellow
            # Pause transcript while logging in so tokens are never written to install.log
            Stop-InstallLog
            & "$App\.venv\Scripts\hf.exe" auth login
            Start-InstallLog -Append
        } elseif ($hfCode -eq 11) {
            Write-Host @"

You are logged in to Hugging Face ($hfStatus), but you have not yet accepted
Google's terms for MedASR.
  1. Open:  https://huggingface.co/google/medasr
  2. Click "Agree and access repository" (instant approval).
"@ -ForegroundColor Yellow
            $ans = Read-Host "Press Enter after accepting the terms (or type 'login' to switch accounts, 'q' to cancel)"
            if ($ans -eq "q") { throw "Cancelled before accepting google/medasr terms." }
            if ($ans -eq "login") {
                Stop-InstallLog
                & "$App\.venv\Scripts\hf.exe" auth login
                Start-InstallLog -Append
            }
        } else {
            throw "Could not check Hugging Face access: $hfStatus"
        }
    }
    if (-not $hfReady) {
        throw "Still no access to google/medasr. Accept the terms at https://huggingface.co/google/medasr and run 'Re-run Hardware Setup' from the Start Menu."
    }

    # ---------------------------------------------------------------- CPU ONNX export (lossless FP32)
    if ($rec.export_onnx) {
        Say "Exporting lossless FP32 ONNX model for faster CPU inference (one-time)"
        & $py "$App\meddictate.py" --export-onnx
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ONNX export skipped; MedDictate will use PyTorch CPU. (Details in meddictate.log)" -ForegroundColor Yellow
        }
    }

    # ---------------------------------------------------------------- self-test (downloads the model once)
    Say "Self-test: downloading MedASR (~420 MB, first time only) and transcribing Google's sample"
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
