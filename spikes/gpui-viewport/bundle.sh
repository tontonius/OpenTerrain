#!/bin/sh
# Build the spike and wrap it in a minimal .app so macOS treats it as an app.
set -e
cd "$(dirname "$0")"
cargo build --release
APP=target/OpenTerrainM0.app
mkdir -p "$APP/Contents/MacOS"
# Copy to a new file rather than over the old one: macOS caches a binary's
# code signature per file, so overwriting it in place gets the new build
# killed at launch with "Code Signature Invalid".
rm -f "$APP/Contents/MacOS/gpui-viewport-spike"
cp target/release/gpui-viewport-spike "$APP/Contents/MacOS/"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>dev.openterrain.m0spike</string>
  <key>CFBundleName</key><string>OpenTerrain M0</string>
  <key>CFBundleExecutable</key><string>gpui-viewport-spike</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
# Sign the bundle ad hoc so the signature covers Info.plist too.
codesign --force --sign - "$APP"
echo "$APP"
