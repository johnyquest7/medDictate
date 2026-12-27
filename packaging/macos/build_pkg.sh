#!/bin/bash
# Build macOS distribution packages for MedDictate:
#   - dist/MedDictate.app                  (native macOS menu-bar app bundle)
#   - dist/MedDictate-Installer-macOS.pkg  (guided macOS installer package)
#   - dist/MedDictate-macOS.dmg            (drag-and-drop disk image)
#
# Run on macOS (Apple Silicon or Intel, or GitHub Actions macos-latest):
#   bash packaging/macos/build_pkg.sh [1.1.0]
set -euo pipefail

VERSION="${1:-1.1.0}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST="$REPO/dist"
WORK="$DIST/_macos_build"

rm -rf "$WORK" "$DIST/MedDictate.app" "$DIST/MedDictate-Installer-macOS.pkg" "$DIST/MedDictate-macOS.dmg"
mkdir -p "$DIST" "$WORK/root/Applications" "$WORK/scripts" "$WORK/resources"

APP_BUNDLE="$WORK/root/Applications/MedDictate.app"
RES="$APP_BUNDLE/Contents/Resources"
MACOS_BIN="$APP_BUNDLE/Contents/MacOS"
mkdir -p "$RES/tools" "$MACOS_BIN"

echo "==> Assembling MedDictate.app (v$VERSION)"

# Copy application source into Contents/Resources
for f in meddictate.py medasr_mlx.py requirements-mac.txt install.command MedDictate.command icon.png README.md; do
  cp "$REPO/$f" "$RES/$f"
done
cp "$REPO/tools/detect_hardware.py" "$RES/tools/detect_hardware.py"
cp "$REPO/tools/download_models.py" "$RES/tools/download_models.py"
cp "$REPO/tools/export_onnx.py" "$RES/tools/export_onnx.py"
cp "$REPO/tools/check_hf_access.py" "$RES/tools/check_hf_access.py"
cp "$REPO/packaging/legal/HAI_DEF_NOTICE.txt" "$RES/Notice"
cp "$REPO/packaging/legal/INSTALLER_LICENSE.txt" "$RES/LICENSE_HAI_DEF.txt"
chmod +x "$RES/install.command" "$RES/MedDictate.command"

# Build AppIcon.icns from icon.png using macOS sips + iconutil
ICONSET="$WORK/AppIcon.iconset"
mkdir -p "$ICONSET"
for sz in 16 32 128 256 512; do
  sips -z "$sz" "$sz" "$REPO/icon.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
  sz2=$((sz * 2))
  sips -z "$sz2" "$sz2" "$REPO/icon.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$RES/AppIcon.icns"

# Info.plist (LSUIElement=true -> menu-bar app, no Dock icon; microphone permission prompt)
cat > "$APP_BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>MedDictate</string>
  <key>CFBundleExecutable</key>
  <string>MedDictate</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>com.meddictate.app</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>MedDictate</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>MedDictate uses your microphone for local offline medical dictation. Audio never leaves your Mac.</string>
</dict>
</plist>
PLIST

# Native launcher inside MedDictate.app/Contents/MacOS/MedDictate:
#   - On first launch (no .venv yet), opens Terminal to run install.command (hardware auto-detection + HF auth)
#   - On subsequent launches, starts meddictate.py natively (escaping Rosetta on Apple Silicon)
cat > "$MACOS_BIN/MedDictate" <<'LAUNCHER'
#!/bin/bash
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
  exec arch -arm64 "$0" "$@"
fi
RES="$(cd "$(dirname "$0")/../Resources" && pwd)"
cd "$RES"

if [ ! -x "$RES/.venv/bin/python" ]; then
  osascript -e "tell application \"Terminal\"
    activate
    do script \"cd '$RES' && ./install.command\"
  end tell"
  exit 0
fi

pkill -f "$RES/meddictate.py" 2>/dev/null || true
exec "$RES/.venv/bin/python" "$RES/meddictate.py"
LAUNCHER
chmod +x "$MACOS_BIN/MedDictate"

# Ad-hoc sign the app bundle so Apple Silicon macOS launches it cleanly
codesign --force --deep --sign - "$APP_BUNDLE"

# Keep an exported copy of MedDictate.app in dist/
cp -R "$APP_BUNDLE" "$DIST/MedDictate.app"

# ---------------------------------------------------------------- Build .pkg installer
echo "==> Building MedDictate-Installer-macOS.pkg"

cat > "$WORK/scripts/postinstall" <<'POSTINSTALL'
#!/bin/bash
# Make /Applications/MedDictate.app owned by the active console user so first-run
# .venv, config.json, word_fixes.json, and optional ONNX cache can be created cleanly.
CONSOLE_USER="$(stat -f%Su /dev/console 2>/dev/null || true)"
TARGET="/Applications/MedDictate.app"

if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ] && [ -d "$TARGET" ]; then
  chown -R "$CONSOLE_USER":staff "$TARGET" || true
  # Open Terminal as the user to run interactive hardware detection + setup
  su - "$CONSOLE_USER" -c "osascript -e 'tell application \"Terminal\"
    activate
    do script \"cd \\\"$TARGET/Contents/Resources\\\" && ./install.command --accept-terms\"
  end tell'" >/dev/null 2>&1 || true
fi
exit 0
POSTINSTALL
chmod +x "$WORK/scripts/postinstall"

cp "$REPO/packaging/legal/INSTALLER_LICENSE.txt" "$WORK/resources/license.txt"

cat > "$WORK/resources/welcome.html" <<'HTML'
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>
body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 13px; line-height: 1.5; color: #222; }
h2 { margin-top: 0; }
ul { padding-left: 18px; }
</style></head>
<body>
<h2>Welcome to MedDictate</h2>
<p>Local, private medical dictation powered by Google MedASR and its 6-gram medical language model. Audio never leaves your Mac, and <strong>no Hugging Face account is required</strong>.</p>
<p><strong>Automatic hardware optimization:</strong></p>
<ul>
  <li><strong>Apple Silicon (M1–M5, macOS 13.5+):</strong> Native MLX BF16 Metal acceleration + 6-gram LM (beam 32) + live chunk streaming</li>
  <li><strong>Apple Silicon (macOS &lt; 13.5):</strong> Apple GPU (MPS) + live chunk streaming</li>
  <li><strong>Intel Mac:</strong> Pre-exported lossless ONNX Runtime FP32 CPU acceleration + live chunk streaming</li>
</ul>
<p>After you accept the Google HAI-DEF license terms and installation copies <code>MedDictate.app</code> to Applications, a Terminal window will download the SHA-256 verified models for your Mac and run an offline self-test.</p>
</body>
</html>
HTML

COMPONENT_PKG="$WORK/MedDictate-component.pkg"
pkgbuild \
  --root "$WORK/root" \
  --scripts "$WORK/scripts" \
  --identifier "com.meddictate.app" \
  --version "$VERSION" \
  --install-location "/" \
  "$COMPONENT_PKG"

cat > "$WORK/distribution.xml" <<DISTXML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>MedDictate ${VERSION}</title>
  <welcome file="welcome.html"/>
  <license file="license.txt"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64,x86_64"/>
  <domains enable_localSystem="true" enable_currentUserHome="false"/>
  <choices-outline>
    <line choice="default">
      <line choice="com.meddictate.app"/>
    </line>
  </choices-outline>
  <choice id="default"/>
  <choice id="com.meddictate.app" visible="false">
    <pkg-ref id="com.meddictate.app"/>
  </choice>
  <pkg-ref id="com.meddictate.app" version="${VERSION}" onConclusion="none">MedDictate-component.pkg</pkg-ref>
</installer-gui-script>
DISTXML

productbuild \
  --distribution "$WORK/distribution.xml" \
  --resources "$WORK/resources" \
  --package-path "$WORK" \
  "$DIST/MedDictate-Installer-macOS.pkg"

# ---------------------------------------------------------------- Build .dmg drag-and-drop image
echo "==> Building MedDictate-macOS.dmg"
DMG_SRC="$WORK/dmg_src"
mkdir -p "$DMG_SRC"
cp -R "$APP_BUNDLE" "$DMG_SRC/MedDictate.app"
ln -s /Applications "$DMG_SRC/Applications"

hdiutil create \
  -volname "MedDictate" \
  -srcfolder "$DMG_SRC" \
  -ov -format UDZO \
  "$DIST/MedDictate-macOS.dmg"

rm -rf "$WORK"
echo "==> Built macOS packages:"
ls -lh "$DIST/MedDictate-Installer-macOS.pkg" "$DIST/MedDictate-macOS.dmg"
