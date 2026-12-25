#!/usr/bin/env bash
# 构建 PPO 残差策略头 WASM SIMD 内核：head_kernel.rs → head_kernel.wasm
# （手写线性内存 ABI，无 wasm-bindgen；与 src/core/ai_danzero/wasm/build.sh 同一套工具链）
#
# 前置：rustup（brew install rustup；rustc 需在 PATH 中，脚本会自动把 /opt/homebrew/opt/rustup/bin 加入 PATH）
#       + `rustup default stable` + `rustup target add wasm32-unknown-unknown`
# 用法：bash scripts/ai_danzero/ppo/wasm/build.sh
# 说明：产物 head_kernel.wasm 会随仓库提交；只有改 head_kernel.rs 或编译选项时才需要重跑。
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

rustc \
  --target wasm32-unknown-unknown \
  --crate-type=cdylib \
  -C opt-level=3 \
  -C lto=fat \
  -C panic=abort \
  -C strip=symbols \
  -C target-feature=+simd128 \
  -o head_kernel.wasm \
  head_kernel.rs

echo "built $(pwd)/head_kernel.wasm ($(wc -c < head_kernel.wasm) bytes)"
