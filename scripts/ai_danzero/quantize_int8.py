#!/usr/bin/env python3
"""Phase 8 — 模型侧 int8 量化（不重训）：对称量化后**反量化回 dense f32** 输出（用于保真度评估）。

- per-channel：每层按「输出行」对称量化（scale_row = max|w_row| / 127），bias 保持 f32；
- per-tensor：每层按整矩阵对称量化（scale = max|w| / 127）；
- 输出与源权重同布局同字节数（f32 反量化重建）→ 直接可被 DanZeroModel 加载，用于 argmax 一致率 / 对局评估。
  （真实 int8 加速需要 int8 内核，见基线 §18 备注。）
"""
import argparse
import os
import sys

import numpy as np

LAYER_SPECS = [
    (0, 290_304, 567, 512),
    (290_816, 552_960, 512, 512),
    (553_472, 815_616, 512, 512),
    (816_128, 1_078_272, 512, 512),
    (1_078_784, 1_340_928, 512, 512),
    (1_341_440, 1_341_952, 512, 1),
]
TOTAL_FLOATS = 1_341_953


def quant_dequant(w: np.ndarray, per_channel: bool) -> np.ndarray:
    maxabs = np.max(np.abs(w), axis=1, keepdims=True) if per_channel else np.max(np.abs(w))
    maxabs = np.where(maxabs == 0, 1.0, maxabs)
    scale = maxabs / 127.0
    q = np.clip(np.round(w / scale), -127, 127)
    return (q * scale).astype(np.float32)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='src', default=os.path.join(repo, 'public/models/danzero_weights.bin'))
    parser.add_argument('--out-dir', default=os.path.join(here, 'out'))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    raw = np.fromfile(args.src, dtype='<f4')
    if raw.size != TOTAL_FLOATS:
        print(f'权重 float32 数不符：{raw.size} != {TOTAL_FLOATS}', file=sys.stderr)
        return 1

    for per_channel, tag in [(True, 'pc'), (False, 'pt')]:
        out = raw.copy()
        worst = 0.0
        for layer, (w_off, _b_off, in_dim, out_dim) in enumerate(LAYER_SPECS):
            w = raw[w_off : w_off + out_dim * in_dim].reshape(out_dim, in_dim).astype(np.float64)
            wq = quant_dequant(w, per_channel)
            rel = float(np.linalg.norm(wq - w) / np.linalg.norm(w))
            worst = max(worst, rel)
            out[w_off : w_off + out_dim * in_dim] = wq.astype('<f4').ravel()
            print(f'[{tag}] layer{layer} ({out_dim}x{in_dim})：相对误差={rel:.5f}')
        dst = os.path.join(args.out_dir, f'danzero_weights_int8{tag}.bin')
        out.astype('<f4').tofile(dst)
        print(f'[{tag}] 最差层相对误差={worst:.5f} → wrote {dst}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
