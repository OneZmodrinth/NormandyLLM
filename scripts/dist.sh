#!/usr/bin/env bash
# Builds Normandy and collects everything needed to run it into dist/ (binary + NVRTC runtime compiler).
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release
mkdir -p dist
cp target/release/normandy dist/normandy.new && mv dist/normandy.new dist/normandy
cp -n runtime/cuda/libnvrtc.so.12 runtime/cuda/libnvrtc-builtins.so.12.8 dist/ 2>/dev/null || true
echo "dist/: $(ls dist | tr '\n' ' ')"
