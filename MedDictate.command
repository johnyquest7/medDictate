#!/bin/bash
# Starts the MedDictate menu-bar app (macOS).
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
  exec arch -arm64 "$0" "$@"
fi
APP="$(cd "$(dirname "$0")" && pwd)"
cd "$APP"
pkill -f "meddictate.py" 2>/dev/null || true
nohup "$APP/.venv/bin/python" "$APP/meddictate.py" >/dev/null 2>&1 &
echo "MedDictate started (menu bar). You can close this window."
