#!/bin/bash
# MedDictate installer for macOS (Apple Silicon MLX BF16, MPS, or Intel Mac ONNX FP32).
# Double-click in Finder, or run:  ./install.command [--cpu] [--reconfigure] [--accept-terms]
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
ACCEPT_TERMS=0
for arg in "$@"; do
  case "$arg" in
    --cpu) FORCE_CPU=1 ;;
    --reconfigure) RECONFIGURE=1 ;;
    --accept-terms) ACCEPT_TERMS=1 ;;
  esac
done

# ---------------------------------------------------------------- License acceptance (HAI-DEF)
TERMS_STAMP="$APP/models/medasr/.terms_accepted"
if [ "$ACCEPT_TERMS" != "1" ] && [ ! -f "$TERMS_STAMP" ] && [ -z "${CI:-}" ]; then
  cat <<'MSG'

MedDictate & Google MedASR Disclaimer / License Notice:
  - MedDictate is an independent personal project (not an official Google product).
  - NOT HIPAA-compliant, NOT FDA-cleared, provided "AS IS" with no guarantees for any use.
  - You are solely responsible for complying with local laws/guidelines and verifying all transcripts.
  - Model weights/ONNX derivative are subject to Google HAI-DEF Terms of Use (Section 3.2):
      https://developers.google.com/health-ai-developer-foundations/terms
MSG
  printf "Do you accept the Google HAI-DEF Terms of Use? [Y/n]: "
  read -r ANS || true
  case "$(printf '%s' "$ANS" | tr '[:upper:]' '[:lower:]')" in
    ""|y|yes) ;;
    *) echo "Installation cancelled (license terms not accepted)."; exit 1 ;;
  esac
fi
mkdir -p "$APP/models/medasr"
date -u +"Accepted %Y-%m-%dT%H:%M:%SZ" > "$TERMS_STAMP"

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
  "$UV" pip install onnxruntime || echo "Warning: ONNX Runtime skipped; falling back to PyTorch CPU."
fi

say "Installing kenlm (6-gram medical language model)"
"$UV" pip install kenlm==0.3.0 || echo "Warning: kenlm build skipped; MedDictate will run in greedy mode."

# ---------------------------------------------------------------- Apply tuned config.json
say "Applying hardware-tuned settings to config.json"
CFG_FLAGS="--write-config"
[ "$FORCE_CPU" = "1" ] && CFG_FLAGS="$CFG_FLAGS --force-cpu"
[ "$RECONFIGURE" = "1" ] && CFG_FLAGS="$CFG_FLAGS --reconfigure"
"$PY" "$APP/tools/detect_hardware.py" $CFG_FLAGS >/dev/null

# ---------------------------------------------------------------- Download verified model assets (no HF login)
MODEL_PROFILE="$BACKEND"
if [ "$MODEL_PROFILE" = "onnx-cpu" ] && ! "$PY" -c "import onnxruntime" 2>/dev/null; then
  MODEL_PROFILE="cpu"
fi
say "Downloading verified MedASR model assets ($MODEL_PROFILE - no Hugging Face login required)"
"$PY" "$APP/tools/download_models.py" --profile "$MODEL_PROFILE"

# ---------------------------------------------------------------- Offline self-test
say "Self-test: verifying 100% offline transcription on Google's medical sample"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$APP/meddictate.py" --selftest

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
