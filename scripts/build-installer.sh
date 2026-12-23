#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cargo_toml="$workspace/Cargo.toml"
web_dir="$workspace/web"
out_dir="$workspace/dist"

APP_NAME="Local AI"
BUNDLE_ID="dev.localai.mac"
VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$cargo_toml" | head -n 1)"
SIGN_IDENTITY="${MACOS_SIGN_IDENTITY:--}"
PKG_SIGN_IDENTITY="${MACOS_PKG_SIGN_IDENTITY:-}"
BUILD_APP=true
BUILD_DMG=true
BUILD_PKG=true
SKIP_BUILD=false

usage() {
  cat <<EOF
Usage: ./scripts/build-installer.sh [options]

Builds a self-contained macOS .app bundle, .dmg disk image, .pkg installer,
and SHA256SUMS.txt into ./dist/.

Options:
  --name <name>           App bundle display name (default: "$APP_NAME")
  --bundle-id <id>        macOS bundle identifier (default: "$BUNDLE_ID")
  --version <ver>         Override version string (default: "$VERSION")
  --sign <identity>       codesign identity for .app (default: ad-hoc "-")
  --pkg-sign <identity>   Developer ID Installer identity for .pkg
  --app-only              Build only the .app bundle
  --dmg-only              Build .app and .dmg only
  --pkg-only              Build .app and .pkg only
  --skip-build            Reuse existing target/release binary and web/dist
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)
      APP_NAME="$2"; shift 2 ;;
    --bundle-id)
      BUNDLE_ID="$2"; shift 2 ;;
    --version)
      VERSION="$2"; shift 2 ;;
    --sign)
      SIGN_IDENTITY="$2"; shift 2 ;;
    --pkg-sign)
      PKG_SIGN_IDENTITY="$2"; shift 2 ;;
    --app-only)
      BUILD_DMG=false; BUILD_PKG=false; shift ;;
    --dmg-only)
      BUILD_DMG=true; BUILD_PKG=false; shift ;;
    --pkg-only)
      BUILD_DMG=false; BUILD_PKG=true; shift ;;
    --skip-build)
      SKIP_BUILD=true; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  printf 'This installer script must be run on macOS.\n' >&2
  exit 1
fi

ARCH="$(uname -m)"
SAFE_NAME="$(printf '%s' "$APP_NAME" | tr ' ' '-')"
APP_BUNDLE="$out_dir/$APP_NAME.app"
DMG_PATH="$out_dir/${SAFE_NAME}-${VERSION}-${ARCH}.dmg"
PKG_PATH="$out_dir/${SAFE_NAME}-${VERSION}-${ARCH}.pkg"
CHECKSUMS_PATH="$out_dir/SHA256SUMS.txt"

if ! command -v cargo >/dev/null 2>&1 && [[ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ]]; then
  export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi

if ! "$SKIP_BUILD"; then
  printf '==> Building web frontend (Vite)\n'
  if [[ ! -x "$web_dir/node_modules/.bin/vite" ]]; then
    if [[ -f "$web_dir/package-lock.json" ]]; then
      npm --prefix "$web_dir" ci
    else
      npm --prefix "$web_dir" install
    fi
  fi
  npm --prefix "$web_dir" run build

  printf '==> Building Rust release binary\n'
  cargo build --release --manifest-path "$cargo_toml"
fi

RELEASE_BIN="$workspace/target/release/local-mlx-a2ui"
if [[ ! -x "$RELEASE_BIN" ]]; then
  printf 'Missing release binary: %s\n' "$RELEASE_BIN" >&2
  exit 1
fi
if [[ ! -f "$web_dir/dist/index.html" ]]; then
  printf 'Missing built frontend: %s/dist/index.html\n' "$web_dir" >&2
  exit 1
fi

tmp_dir="$(mktemp -d)"
cleanup() {
  rm -rf "$tmp_dir"
}
trap cleanup EXIT

printf '==> Generating AppIcon.icns\n'
icon_png="$tmp_dir/icon-1024.png"
iconset_dir="$tmp_dir/AppIcon.iconset"
mkdir -p "$iconset_dir"

python3 - "$icon_png" <<'PY'
import math, struct, sys, zlib

out_path = sys.argv[1]
size = 1024

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

# Draw a crisp macOS dark squircle icon with an Apple Silicon chip emblem
pad = 92
radius = 196
cx, cy = size // 2, size // 2

def in_rounded_rect(x, y, x0, y0, x1, y1, r):
    if x < x0 or x > x1 or y < y0 or y > y1:
        return False
    if x < x0 + r and y < y0 + r:
        return (x - (x0 + r)) ** 2 + (y - (y0 + r)) ** 2 <= r * r
    if x > x1 - r and y < y0 + r:
        return (x - (x1 - r)) ** 2 + (y - (y0 + r)) ** 2 <= r * r
    if x < x0 + r and y > y1 - r:
        return (x - (x0 + r)) ** 2 + (y - (y1 - r)) ** 2 <= r * r
    if x > x1 - r and y > y1 - r:
        return (x - (x1 - r)) ** 2 + (y - (y1 - r)) ** 2 <= r * r
    return True

def chip_alpha(x, y):
    # Outer chip frame
    if in_rounded_rect(x, y, 360, 360, 664, 664, 52) and not in_rounded_rect(x, y, 396, 396, 628, 628, 28):
        return 1.0
    # Inner core square
    if in_rounded_rect(x, y, 452, 452, 572, 572, 22):
        return 0.96
    # Pins (3 on each side)
    pins = (430, 512, 594)
    half_w = 16
    for p in pins:
        # top & bottom pins
        if p - half_w <= x <= p + half_w and (268 <= y <= 352 or 672 <= y <= 756):
            return 0.92
        # left & right pins
        if p - half_w <= y <= p + half_w and (268 <= x <= 352 or 672 <= x <= 756):
            return 0.92
    return 0.0

rows = bytearray()
x0, y0, x1, y1 = pad, pad, size - pad, size - pad
for y in range(size):
    rows.append(0)  # PNG filter type 0
    ty = y / (size - 1)
    bg_r = int(26 - 10 * ty)
    bg_g = int(28 - 11 * ty)
    bg_b = int(34 - 13 * ty)
    for x in range(size):
        if not in_rounded_rect(x, y, x0, y0, x1, y1, radius):
            rows.extend((0, 0, 0, 0))
            continue
        r, g, b = bg_r, bg_g, bg_b
        # Subtle inner rim highlight
        if not in_rounded_rect(x, y, x0 + 6, y0 + 6, x1 - 6, y1 - 6, radius - 5):
            r = min(255, r + 38)
            g = min(255, g + 38)
            b = min(255, b + 44)
        # Gentle top glow
        dist = math.hypot((x - cx) / 420.0, (y - 310) / 360.0)
        if dist < 1.0:
            glow = int((1.0 - dist) ** 2 * 28)
            r = min(255, r + glow)
            g = min(255, g + glow)
            b = min(255, b + glow + 8)
        ca = chip_alpha(x, y)
        if ca > 0:
            r = int(r * (1.0 - ca) + 245 * ca)
            g = int(g * (1.0 - ca) + 245 * ca)
            b = int(b * (1.0 - ca) + 248 * ca)
        rows.extend((r, g, b, 255))

ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
idat = zlib.compress(bytes(rows), level=6)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
with open(out_path, "wb") as f:
    f.write(png)
PY

for px in 16 32 128 256 512; do
  sips -z "$px" "$px" -s format png "$icon_png" --out "$iconset_dir/icon_${px}x${px}.png" >/dev/null
  px2=$((px * 2))
  sips -z "$px2" "$px2" -s format png "$icon_png" --out "$iconset_dir/icon_${px}x${px}@2x.png" >/dev/null
done

mkdir -p "$out_dir"
rm -rf "$APP_BUNDLE"

printf '==> Assembling %s\n' "$APP_BUNDLE"
mkdir -p \
  "$APP_BUNDLE/Contents/MacOS" \
  "$APP_BUNDLE/Contents/Resources/bin" \
  "$APP_BUNDLE/Contents/Resources/web" \
  "$APP_BUNDLE/Contents/Resources/scripts"

iconutil -c icns "$iconset_dir" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns"
cp "$RELEASE_BIN" "$APP_BUNDLE/Contents/Resources/bin/local-mlx-a2ui"
chmod 755 "$APP_BUNDLE/Contents/Resources/bin/local-mlx-a2ui"
cp -R "$web_dir/dist" "$APP_BUNDLE/Contents/Resources/web/dist"
if [[ -d "$workspace/landing" ]]; then
  cp -R "$workspace/landing" "$APP_BUNDLE/Contents/Resources/landing"
fi
cp "$workspace/scripts/hf_vlm_server.py" "$APP_BUNDLE/Contents/Resources/scripts/hf_vlm_server.py"

cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>launch</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>LSArchitecturePriority</key>
  <array>
    <string>arm64</string>
  </array>
</dict>
</plist>
EOF

cat > "$APP_BUNDLE/Contents/Resources/bin/local-ai-cli" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
resources_dir="$(cd -- "$script_dir/.." && pwd)"
bin="$script_dir/local-mlx-a2ui"

export MLX_HF_SERVER_SCRIPT="$resources_dir/scripts/hf_vlm_server.py"

if [[ -z "${MLX_PYTHON:-}" || -z "${MLX_HF:-}" ]]; then
  for env_dir in "$HOME/AI/MLX/.venv312" "$HOME/AI/MLX/.venv"; do
    if [[ -z "${MLX_PYTHON:-}" && -x "$env_dir/bin/python" ]] && "$env_dir/bin/python" -c "import mlx_lm" >/dev/null 2>&1; then
      export MLX_PYTHON="$env_dir/bin/python"
    fi
    if [[ -z "${MLX_HF:-}" && -x "$env_dir/bin/hf" ]]; then
      export MLX_HF="$env_dir/bin/hf"
    fi
  done
fi

case "${1:-}" in
  serve|list|openai|help|-h|--help)
    subcmd="$1"; shift ;;
  *)
    subcmd="serve" ;;
esac

if [[ "$subcmd" == "serve" ]]; then
  exec "$bin" serve --web "$resources_dir/web/dist" "$@"
else
  exec "$bin" "$subcmd" "$@"
fi
EOF
chmod 755 "$APP_BUNDLE/Contents/Resources/bin/local-ai-cli"

cat > "$APP_BUNDLE/Contents/MacOS/launch" <<EOF
#!/usr/bin/env bash
set -euo pipefail

app_macos="\$(cd -- "\$(dirname -- "\${BASH_SOURCE[0]}")" && pwd)"
resources_dir="\$(cd -- "\$app_macos/../Resources" && pwd)"
cli="\$resources_dir/bin/local-ai-cli"
url="http://127.0.0.1:8765"
log_dir="\$HOME/Library/Logs/${APP_NAME}"
log_file="\$log_dir/server.log"

if /usr/bin/curl -sf --max-time 1 "\$url/api/status" >/dev/null 2>&1; then
  /usr/bin/open "\$url"
  exit 0
fi

mkdir -p "\$log_dir"
nohup "\$cli" serve >>"\$log_file" 2>&1 &

for _ in \$(seq 1 40); do
  if /usr/bin/curl -sf --max-time 1 "\$url/api/status" >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

/usr/bin/open "\$url"
EOF
chmod 755 "$APP_BUNDLE/Contents/MacOS/launch"

printf '==> Signing app bundle (%s)\n' "$SIGN_IDENTITY"
codesign --force --deep --sign "$SIGN_IDENTITY" "$APP_BUNDLE"

artifacts=()
if "$BUILD_APP"; then
  artifacts+=("$APP_BUNDLE")
fi

if "$BUILD_DMG"; then
  printf '==> Creating DMG installer: %s\n' "$DMG_PATH"
  dmg_stage="$tmp_dir/dmg-stage"
  mkdir -p "$dmg_stage"
  cp -R "$APP_BUNDLE" "$dmg_stage/"
  ln -s /Applications "$dmg_stage/Applications"
  cat > "$dmg_stage/Quick Start.txt" <<EOF
${APP_NAME} ${VERSION} (${ARCH})

1. Drag "${APP_NAME}.app" into the Applications folder.
2. Open "${APP_NAME}" from Applications (or run:
   "/Applications/${APP_NAME}.app/Contents/Resources/bin/local-ai-cli").
3. Your browser opens http://127.0.0.1:8765 automatically.
4. Open Settings -> Local & API (Cmd+,) to configure your model folder,
   Python MLX/HF environments, Ollama URL, and OpenAI /v1 API.

Nothing leaves your Mac.
EOF
  rm -f "$DMG_PATH"
  hdiutil create \
    -volname "$APP_NAME $VERSION" \
    -srcfolder "$dmg_stage" \
    -ov \
    -format UDZO \
    "$DMG_PATH" >/dev/null
  artifacts+=("$DMG_PATH")
fi

if "$BUILD_PKG"; then
  printf '==> Creating PKG installer: %s\n' "$PKG_PATH"
  pkg_root="$tmp_dir/pkg-root"
  pkg_scripts="$tmp_dir/pkg-scripts"
  component_pkg="$tmp_dir/component.pkg"
  dist_xml="$tmp_dir/distribution.xml"
  mkdir -p "$pkg_root" "$pkg_scripts"
  cp -R "$APP_BUNDLE" "$pkg_root/"

  cat > "$pkg_scripts/postinstall" <<EOF
#!/usr/bin/env bash
set -euo pipefail
target="/Applications/${APP_NAME}.app/Contents/Resources/bin/local-ai-cli"
if [[ -d /usr/local/bin || ! -e /usr/local/bin ]]; then
  mkdir -p /usr/local/bin 2>/dev/null || true
fi
if [[ -w /usr/local/bin && -x "\$target" ]]; then
  ln -sf "\$target" /usr/local/bin/local-ai
fi
exit 0
EOF
  chmod 755 "$pkg_scripts/postinstall"

  pkgbuild \
    --root "$pkg_root" \
    --install-location "/Applications" \
    --identifier "$BUNDLE_ID" \
    --version "$VERSION" \
    --scripts "$pkg_scripts" \
    "$component_pkg" >/dev/null

  host_arch_attr=""
  if [[ "$ARCH" == "arm64" ]]; then
    host_arch_attr='hostArchitectures="arm64"'
  fi
  cat > "$dist_xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>${APP_NAME} ${VERSION}</title>
  <options customize="never" require-scripts="false" ${host_arch_attr}/>
  <choices-outline>
    <line choice="default">
      <line choice="${BUNDLE_ID}"/>
    </line>
  </choices-outline>
  <choice id="default"/>
  <choice id="${BUNDLE_ID}" visible="false">
    <pkg-ref id="${BUNDLE_ID}"/>
  </choice>
  <pkg-ref id="${BUNDLE_ID}" version="${VERSION}" onConclusion="none">component.pkg</pkg-ref>
</installer-gui-script>
EOF

  rm -f "$PKG_PATH"
  if [[ -n "$PKG_SIGN_IDENTITY" ]]; then
    productbuild \
      --distribution "$dist_xml" \
      --package-path "$tmp_dir" \
      --sign "$PKG_SIGN_IDENTITY" \
      "$PKG_PATH" >/dev/null
  else
    productbuild \
      --distribution "$dist_xml" \
      --package-path "$tmp_dir" \
      "$PKG_PATH" >/dev/null
  fi
  artifacts+=("$PKG_PATH")
fi

# Generate SHA256SUMS.txt for distributable files
checksum_targets=()
[[ -f "$DMG_PATH" ]] && checksum_targets+=("$DMG_PATH")
[[ -f "$PKG_PATH" ]] && checksum_targets+=("$PKG_PATH")
if [[ ${#checksum_targets[@]} -gt 0 ]]; then
  (cd "$out_dir" && for f in "${checksum_targets[@]}"; do shasum -a 256 "$(basename "$f")"; done) > "$CHECKSUMS_PATH"
fi

printf '\nBuild complete:\n'
for item in "${artifacts[@]}"; do
  size="$(du -sh "$item" | awk '{print $1}')"
  printf '  - %s (%s)\n' "$item" "$size"
done
if [[ -f "$CHECKSUMS_PATH" ]]; then
  printf '  - %s\n' "$CHECKSUMS_PATH"
fi
