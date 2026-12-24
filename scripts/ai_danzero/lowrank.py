#!/usr/bin/env python3
"""Phase 8 — 模型侧低秩近似（不重训）：对 layer1..layer4 的 512×512 权重做 SVD 截断重建。

布局（与 src/core/ai_danzero/DanZeroModel.ts 的 DANZERO_LAYER_SPECS / danzero_weights_meta.json 一致）：
  float32 小端、无文件头、按 W0,b0,W1,b1,...,W5,b5 交错；每层 W 形状 (out_features, in_features) 行主序。
压缩范围：layer1..layer4（4 层 512×512）；W0(512×567)、W5(1×512) 与全部偏置保持原值。
输出：与源文件同字节数的 dense 权重（W ≈ U_r S_r V_r^T）→ 可直接被 DanZeroModel / wasm 内核加载
  （默认 scripts/ai_danzero/out/danzero_weights_lowrank{r}.bin；out 目录不进 git）

用法：
  ~/.venvs/gdv3-ml/bin/python scripts/ai_danzero/lowrank.py            # 默认 rank=128
  ~/.venvs/gdv3-ml/bin/python scripts/ai_danzero/lowrank.py --rank 64 --out /tmp/w.bin
"""
import argparse
import os
import sys

import numpy as np

# (weight_offset_floats, bias_offset_floats, input_dim, output_dim)
LAYER_SPECS = [
    (0, 290_304, 567, 512),
    (290_816, 552_960, 512, 512),
    (553_472, 815_616, 512, 512),
    (816_128, 1_078_272, 512, 512),
    (1_078_784, 1_340_928, 512, 512),
    (1_341_440, 1_341_952, 512, 1),
]
TOTAL_FLOATS = 1_341_953
COMPRESS_LAYERS = [1, 2, 3, 4]


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, default=128)
    parser.add_argument('--in', dest='src', default=os.path.join(repo, 'public/models/danzero_weights.bin'))
    parser.add_argument(
        '--out',
        dest='dst',
        default=None,
        help='输出路径（缺省 scripts/ai_danzero/out/danzero_weights_lowrank{rank}.bin）',
    )
    args = parser.parse_args()
    dst = args.dst or os.path.join(here, 'out', f'danzero_weights_lowrank{args.rank}.bin')
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    raw = np.fromfile(args.src, dtype='<f4')
    if raw.size != TOTAL_FLOATS:
        print(f'权重 float32 数不符：{raw.size} != {TOTAL_FLOATS}', file=sys.stderr)
        return 1
    out = raw.copy()

    for layer in COMPRESS_LAYERS:
        w_off, _b_off, in_dim, out_dim = LAYER_SPECS[layer]
        w = raw[w_off : w_off + out_dim * in_dim].reshape(out_dim, in_dim).astype(np.float64)
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        r = min(args.rank, s.size)
        u_r, s_r, vt_r = u[:, :r], s[:r], vt[:r, :]
        w_low = (u_r * s_r) @ vt_r
        rel_err = float(np.linalg.norm(w_low - w) / np.linalg.norm(w))
        energy = float((s_r**2).sum() / (s**2).sum())
        out[w_off : w_off + out_dim * in_dim] = w_low.astype('<f4').ravel()
        print(
            f'layer{layer} ({out_dim}x{in_dim}, r={r}): 相对重建误差={rel_err:.5f} 能量保留={energy * 100:.2f}%'
        )

    out.astype('<f4').tofile(dst)
    print(f'wrote {dst} ({os.path.getsize(dst)} bytes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
