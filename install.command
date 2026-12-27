#!/bin/bash
# MedDictate installer for macOS (Apple Silicon MLX BF16, MPS, or Intel Mac ONNX FP32).
# Double-click in Finder, or run:  ./install.command [--cpu] [--reconfigure]
set -e

# If launched under Rosetta 2 on an Apple Silicon Mac, re-exec natively in arm64
# so Python, MLX, and KenLM run at full Apple Silicon speed instead of x86 emulation.
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
  exec arch -arm64 "$0" "$@"
fi

APP="$(cd "$(dirname "$0")" && pwd)"
cd "$APP"
say() { printf "\n\033[36m==> %s\033[0m\n" "$1"; }

FORCE_CPU=0
RECONFIGURE=0
for arg in "$@"; do
  case "$arg" in
    --cpu) FORCE_CPU=1 ;;
    --reconfigure) RECONFIGURE=1 ;;
  esac
done

if ! xcode-select -p >/dev/null 2>&1; then
  say "Installing Xcode command-line tools (needed to build kenlm). Click Install in the dialog, then run this again."
  xcode-select --install || true
  exit 1
fi

UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
if [ ! -x "$UV" ]; then
  say "Installing uv (Python package manager from astral.sh)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi

say "Creating Python 3.12 environment (.venv)"
[ -x "$APP/.venv/bin/python" ] || "$UV" venv --python 3.12 "$APP/.venv"
export VIRTUAL_ENV="$APP/.venv"
PY="$APP/.venv/bin/python"

# ---------------------------------------------------------------- Hardware detection & profile
say "Detecting Mac hardware and optimal acceleration"
DETECT_FLAGS=""
[ "$FORCE_CPU" = "1" ] && DETECT_FLAGS="--force-cpu"
PROFILE_JSON="$("$PY" "$APP/tools/detect_hardware.py" $DETECT_FLAGS)"
BACKEND="$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["recommended"]["backend"])' "$PROFILE_JSON")"
INSTALL_MLX="$("$PY" -c 'import json,sys; print("1" if json.loads(sys.argv[1])["recommended"]["install_mlx"] else "0")' "$PROFILE_JSON")"
INSTALL_ONNX="$("$PY" -c 'import json,sys; print("1" if json.loads(sys.argv[1])["recommended"]["install_onnx"] else "0")' "$PROFILE_JSON")"
REASON="$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["recommended"]["reason"])' "$PROFILE_JSON")"
printf "    \033[32m%s\033[0m\n" "$REASON"

# ---------------------------------------------------------------- Install tailored packages
say "Installing MedDictate packages for $BACKEND (kenlm compiles, ~1 min)"
grep -Ev '^(kenlm|mlx)' "$APP/requirements-mac.txt" > /tmp/meddictate-base-req.txt
"$UV" pip install -r /tmp/meddictate-base-req.txt
rm -f /tmp/meddictate-base-req.txt

if [ "$INSTALL_MLX" = "1" ]; then
  say "Installing Apple Silicon MLX (native Metal BF16 acceleration)"
  "$UV" pip install mlx || echo "Warning: MLX install skipped; falling back to PyTorch MPS."
fi

if [ "$INSTALL_ONNX" = "1" ]; then
  say "Installing ONNX Runtime (lossless FP32 acceleration for Intel/CPU Mac)"
  "$UV" pip install onnxruntime onnx onnxscript || echo "Warning: ONNX Runtime skipped; falling back to PyTorch CPU."
fi

say "Installing kenlm (6-gram medical language model)"
"$UV" pip install kenlm==0.3.0 || echo "Warning: kenlm build skipped; MedDictate will run in greedy mode."

# ---------------------------------------------------------------- Apply tuned config.json
say "Applying hardware-tuned settings to config.json"
CFG_FLAGS="--write-config"
[ "$FORCE_CPU" = "1" ] && CFG_FLAGS="$CFG_FLAGS --force-cpu"
[ "$RECONFIGURE" = "1" ] && CFG_FLAGS="$CFG_FLAGS --reconfigure"
"$PY" "$APP/tools/detect_hardware.py" $CFG_FLAGS >/dev/null

# ---------------------------------------------------------------- Hugging Face access (MedASR is gated)
say "Checking Hugging Face access to google/medasr"
HF_READY=0
for _attempt in 1 2 3 4 5; do
  set +e
  HF_STATUS="$("$PY" "$APP/tools/check_hf_access.py" 2>&1)"
  HF_CODE=$?
  set -e
  if [ "$HF_CODE" = "0" ]; then
    printf "    \033[32mHugging Face access verified (%s).\033[0m\n" "$HF_STATUS"
    HF_READY=1
    break
  elif [ "$HF_CODE" = "10" ]; then
    cat <<'MSG'

MedASR is a gated Google model on Hugging Face. Before continuing:
  1. Sign in at https://huggingface.co and click "Agree and access repository" at:
       https://huggingface.co/google/medasr
  2. Log in below (either via browser OAuth, or paste a READ token from
       https://huggingface.co/settings/tokens )
MSG
    "$APP/.venv/bin/hf" auth login || true
  elif [ "$HF_CODE" = "11" ]; then
    cat <<MSG

You are logged in to Hugging Face ($HF_STATUS), but you have not yet accepted
Google's terms for MedASR.
  1. Open:  https://huggingface.co/google/medasr
  2. Click "Agree and access repository" (instant approval).
MSG
    printf "Press Enter after accepting the terms (or type 'login' to switch accounts, 'q' to cancel): "
    read -r ANS || true
    [ "$ANS" = "q" ] && exit 1
    [ "$ANS" = "login" ] && ("$APP/.venv/bin/hf" auth login || true)
  else
    echo "Could not check Hugging Face access: $HF_STATUS" >&2
    exit 1
  fi
done
if [ "$HF_READY" != "1" ]; then
  echo "Still no access to google/medasr. Accept the terms at https://huggingface.co/google/medasr and run install.command again." >&2
  exit 1
fi

# ---------------------------------------------------------------- Intel/CPU ONNX export (lossless FP32)
if [ "$INSTALL_ONNX" = "1" ]; then
  say "Exporting lossless FP32 ONNX model for faster CPU inference (one-time)"
  "$PY" "$APP/meddictate.py" --export-onnx || echo "Warning: ONNX export skipped; using PyTorch CPU."
fi

# ---------------------------------------------------------------- Self-test
say "Self-test: downloading MedASR (~420 MB, first time only) and transcribing Google's sample"
"$PY" "$APP/meddictate.py" --selftest

# Copy launcher to Desktop only when installed as a standalone folder (not inside .app bundle)
case "$APP" in
  *.app/Contents/Resources*)
    say "Done! Open MedDictate from /Applications (or Spotlight), then tap Right Option to dictate."
    ;;
  *)
    chmod +x "$APP/MedDictate.command"
    cp -f "$APP/MedDictate.command" "$HOME/Desktop/MedDictate.command" 2>/dev/null && \
      sed -i '' "s|^APP=.*|APP=\"$APP\"|" "$HOME/Desktop/MedDictate.command" || true
    say "Done! Double-click MedDictate.command (also on your Desktop), then tap Right Option to dictate."
    ;;
esac

echo "First run: allow Microphone, and turn on MedDictate (or Terminal) under System Settings >"
echo "Privacy & Security > Accessibility (newer macOS: 'Device Control and Data Access'), then restart."
