"""残差策略头的二进制导出/导入（供 TS/WASM actor 加载；跨语言格式 PPOH）。

格式（little-endian）：
  magic: 4 bytes 'PPOH'
  uint32 json_len
  json (utf-8)：{config:{state_dim,action_dim,hidden,out_hidden,tau,k}, layer_shapes:[...]}
  float32 平面权重：按模块顺序逐层 [W(out,in), b(out)]：
      trunk: Linear(in,512), Linear(512,512), ..., Linear(512,out_hidden)
      logit_head: Linear(out_hidden,2)
"""
from __future__ import annotations

import json
import struct
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from residual_head import ResidualHeadConfig, ResidualTop2Head


def export_head_binary(head: ResidualTop2Head, path: str | Path) -> dict:
    """把手写头导出成 PPOH 二进制；返回 meta（含 sha256 等）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    linears = [m for m in head.trunk if isinstance(m, torch.nn.Linear)] + [head.logit_head]
    shapes = [[list(l.weight.shape), list(l.bias.shape)] for l in linears]
    meta = {
        "config": {
            **asdict(head.config),
            "hidden": list(head.config.hidden),
        },
        "layer_shapes": shapes,
        "input_dim": head.config.input_dim(),
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    chunks: list[bytes] = [b"PPOH", struct.pack("<I", len(meta_bytes)), meta_bytes]
    total_floats = 0
    for linear in linears:
        for t in (linear.weight.detach().cpu().numpy().astype("<f4").ravel(),
                  linear.bias.detach().cpu().numpy().astype("<f4").ravel()):
            chunks.append(t.tobytes())
            total_floats += int(t.size)
    path.write_bytes(b"".join(chunks))
    return {"path": str(path), "bytes": path.stat().st_size, "total_floats": total_floats, **meta}


def export_zero_head(path: str | Path, tau: float = 0.1, seed: int = 777) -> dict:
    """导出一份合法初始头（主干随机、logit_head 零初始化 → 残差严格为 0）。"""
    torch.manual_seed(seed)
    head = ResidualTop2Head(ResidualHeadConfig(tau=tau))
    return export_head_binary(head, path)
