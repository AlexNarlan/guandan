#!/usr/bin/env bash
# 构建 DanZero WASM SIMD 内核：kernel.rs → danzero_kernel.wasm（手写线性内存 ABI，无 wasm-bindgen）
#
# 前置：rustup（brew install rustup；PATH 需包含 /opt/homebrew/opt/rustup/bin）
#       + `rustup default stable` + `rustup target add wasm32-unknown-unknown`
# 用法：bash src/core/ai_danzero/wasm/build.sh（或 npm run build:wasm）
# 说明：产物 danzero_kernel.wasm 会随仓库提交；只有改 kernel.rs 或编译选项时才需要重跑。
set -euo pipefail
cd "$(dirname "$0")"

RUSTFLAGS_SIMD="-C target-feature=+simd128"
rustc \
  --target wasm32-unknown-unknown \
  --crate-type=cdylib \
  -C opt-level=3 \
  -C lto=fat \
  -C panic=abort \
  -C strip=symbols \
  ${RUSTFLAGS_SIMD} \
  -o danzero_kernel.wasm \
  kernel.rs

echo "built $(pwd)/danzero_kernel.wasm ($(wc -c < danzero_kernel.wasm) bytes)"
