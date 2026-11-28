#!/usr/bin/env bash
# Vendor the browser-side Three.js and MuJoCo WASM packages.
# The MuJoCo WASM minor version must match the Python wheel in the project env.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${MUJOCO_WASM_VERSION:-3.17.0}"
THREE_VERSION="${THREE_VERSION:-0.187.0}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$TMP"
npm init -y >/dev/null 2>&1
npm install --no-audit --no-fund "@mujoco/mujoco@${VERSION}" "three@${THREE_VERSION}" >/dev/null

mkdir -p "$ROOT/sim/web/vendor/three" "$ROOT/sim/web/vendor/mujoco"
cp node_modules/three/build/three.module.js node_modules/three/build/three.core.js \
   "$ROOT/sim/web/vendor/three/"
cp node_modules/three/LICENSE "$ROOT/sim/web/vendor/three/LICENSE"
cp node_modules/@mujoco/mujoco/mujoco.js node_modules/@mujoco/mujoco/mujoco.wasm \
   "$ROOT/sim/web/vendor/mujoco/"
cat > "$ROOT/sim/web/vendor/mujoco/ATTRIBUTION.txt" <<'EOF'
MuJoCo WASM bindings, Apache-2.0, Copyright Google DeepMind.
https://github.com/google-deepmind/mujoco/tree/main/wasm
EOF
printf 'vendored three %s and @mujoco/mujoco %s\n' "$THREE_VERSION" "$VERSION"
