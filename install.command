#!/bin/bash
# MedDictate installer for macOS (Apple Silicon or Intel). Double-click in Finder, or run: ./install.command
set -e
APP="$(cd "$(dirname "$0")" && pwd)"
cd "$APP"
say() { printf "\n\033[36m==> %s\033[0m\n" "$1"; }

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

say "Installing packages (MLX on Apple Silicon + Transformers 5.x; kenlm compiles, ~1 min)"
"$UV" pip install -r "$APP/requirements-mac.txt" || {
  echo "Full install failed; retrying without optional mlx/kenlm (MedDictate falls back to PyTorch MPS/CPU)"
  grep -Ev '^(kenlm|mlx)' "$APP/requirements-mac.txt" > /tmp/meddictate-req.txt
  "$UV" pip install -r /tmp/meddictate-req.txt
  "$UV" pip install kenlm==0.3.0 || true
  [ "$(uname -m)" = "arm64" ] && "$UV" pip install mlx || true
}

say "Checking Hugging Face access to google/medasr"
if ! "$PY" -c "from huggingface_hub import model_info; model_info('google/medasr')" 2>/dev/null; then
  cat <<'MSG'

MedASR is a gated model. Before continuing:
  1. Sign in at https://huggingface.co and accept the terms at https://huggingface.co/google/medasr
  2. Create a READ token at https://huggingface.co/settings/tokens
  3. Paste it below (you type it yourself; it is stored only in your user profile)
MSG
  "$APP/.venv/bin/hf" auth login
  "$PY" -c "from huggingface_hub import model_info; model_info('google/medasr')"
fi

say "Self-test: downloading MedASR (~420 MB, first time only) and transcribing Google's sample"
"$PY" "$APP/meddictate.py" --selftest

chmod +x "$APP/MedDictate.command"
cp -f "$APP/MedDictate.command" "$HOME/Desktop/MedDictate.command" 2>/dev/null && \
  sed -i '' "s|^APP=.*|APP=\"$APP\"|" "$HOME/Desktop/MedDictate.command" || true

say "Done. Double-click MedDictate.command (also on your Desktop), then tap Right Option to dictate."
echo "First run: allow Microphone, and turn on Terminal under System Settings > Privacy & Security >"
echo "Accessibility (newer macOS: 'Device Control and Data Access'), then start MedDictate again."
