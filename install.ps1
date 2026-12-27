# MedDictate installer for Windows 10/11 (NVIDIA GPU CUDA BF16/FP32 or lossless ONNX FP32 CPU).
# Run from the repository folder:  double-click install.bat  (or: powershell -ExecutionPolicy Bypass -File install.ps1)
# Options:
#   -Cpu          force CPU + lossless ONNX Runtime FP32 (ignore NVIDIA GPU)
#   -Reconfigure  refresh hardware settings in existing config.json
#   -NoShortcuts  skip Desktop/Start menu shortcuts (used by MedDictate-Setup-Windows.exe)
param([switch]$Cpu, [switch]$Reconfigure, [switch]$NoShortcuts)

$ErrorActionPreference = "Stop"
$App = $PSScriptRoot
Set-Location $App
function Say($m) { Write-Host "`n==> $m" -ForegroundColor Cyan }

# ---------------------------------------------------------------- uv + Python 3.12
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = "$env:USERPROFILE\.local\bin\uv.exe" }
if (-not (Test-Path $uv)) {
    Say "Installing uv (Python package manager from astral.sh)"
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
}
if (-not (Test-Path $uv)) { throw "uv was not found after install. Open a new terminal and run install.bat again." }

Say "Creating Python 3.12 environment (.venv)"
if (-not (Test-Path "$App\.venv\Scripts\python.exe")) { & $uv venv --python 3.12 "$App\.venv" }
$env:VIRTUAL_ENV = "$App\.venv"
$py = "$App\.venv\Scripts\python.exe"

# ---------------------------------------------------------------- Hardware detection & profile
Say "Detecting system hardware and optimal acceleration"
$detectArgs = @("$App\tools\detect_hardware.py")
if ($Cpu) { $detectArgs += "--force-cpu" }
$profileJson = & $py @detectArgs
if ($LASTEXITCODE -ne 0) { throw "Hardware detection failed" }
$profile = $profileJson | ConvertFrom-Json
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
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }

# ---------------------------------------------------------------- app packages
Say "Installing MedDictate packages (Transformers 5.x + audio/tray stack)"
& $uv pip install -r "$App\requirements-windows.txt"
if ($LASTEXITCODE -ne 0) { throw "Package install failed" }

if ($rec.install_onnx) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $uv pip install onnxruntime onnx onnxscript
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ONNX Runtime install skipped; MedDictate will use PyTorch CPU." -ForegroundColor Yellow
    }
    $ErrorActionPreference = $prevEap
}

# ---------------------------------------------------------------- kenlm (medical language model)
Say "Installing kenlm (for Google's 6-gram medical language model)"
$wheel = Get-ChildItem "$App\windows\wheels\kenlm-*-cp312-*win_amd64.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($wheel) { & $uv pip install $wheel.FullName } else { & $uv pip install kenlm==0.3.0 }
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $py -c "import kenlm" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "kenlm could not load. Installing the Microsoft Visual C++ runtime and retrying..." -ForegroundColor Yellow
    winget install --id Microsoft.VCRedist.2015+.x64 --silent --accept-package-agreements --accept-source-agreements
    & $py -c "import kenlm" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "kenlm is unavailable: MedDictate will still work, without the language model. See README (Building kenlm)." -ForegroundColor Yellow
    }
}
$ErrorActionPreference = $prevEap

# ---------------------------------------------------------------- Write hardware-tuned config.json
Say "Applying hardware-tuned settings to config.json"
$cfgArgs = @("$App\tools\detect_hardware.py", "--write-config")
if ($Cpu) { $cfgArgs += "--force-cpu" }
if ($Reconfigure) { $cfgArgs += "--reconfigure" }
& $py @cfgArgs | Out-Null

# ---------------------------------------------------------------- Hugging Face access (MedASR is gated)
Say "Checking Hugging Face access to google/medasr"
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $py -c "from huggingface_hub import model_info; model_info('google/medasr')" 2>$null
$hfOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevEap
if (-not $hfOk) {
    Write-Host @"

MedASR is a gated model. Before continuing:
  1. Sign in at https://huggingface.co and accept the terms at https://huggingface.co/google/medasr
  2. Create a READ token at https://huggingface.co/settings/tokens
  3. Paste it below (you type it yourself; it is stored only in your user profile)
"@ -ForegroundColor Yellow
    & "$App\.venv\Scripts\hf.exe" auth login
    & $py -c "from huggingface_hub import model_info; model_info('google/medasr')"
    if ($LASTEXITCODE -ne 0) { throw "Still no access to google/medasr. Accept the terms on its page and run install.bat again." }
}

# ---------------------------------------------------------------- CPU ONNX export (lossless FP32)
if ($rec.export_onnx) {
    Say "Exporting lossless FP32 ONNX model for faster CPU inference (one-time)"
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $py "$App\meddictate.py" --export-onnx
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ONNX export skipped; MedDictate will use PyTorch CPU." -ForegroundColor Yellow
    }
    $ErrorActionPreference = $prevEap
}

# ---------------------------------------------------------------- self-test (downloads the model once)
Say "Self-test: downloading MedASR (~420 MB, first time only) and transcribing Google's sample"
& $py "$App\meddictate.py" --selftest
if ($LASTEXITCODE -ne 0) { throw "Self-test failed. See meddictate.log" }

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
Write-Host "Start MedDictate from the Desktop or Start Menu shortcut, then tap Right Ctrl to dictate."
