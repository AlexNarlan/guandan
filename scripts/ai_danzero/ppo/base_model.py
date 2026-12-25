"""DanZero base 模型（567→512×5 tanh→1）的 PyTorch 侧加载与对齐工具。

权重来源：`public/models/danzero_weights.bin`（与论文 DanZero+ 官方仓库
`actor_torch/q_network.ckpt` / rlcard-guandan `danzero/q_network.ckpt` 逐张量一致）。
二进制布局（见 scripts/export_danzero_bin.py）：
  Layer 0: W (512, 567) b (512,)  tanh
  Layer 1: W (512, 512) b (512,)  tanh
  Layer 2: W (512, 512) b (512,)  tanh
  Layer 3: W (512, 512) b (512,)  tanh
  Layer 4: W (512, 512) b (512,)  tanh
  Layer 5: W (1,   512) b (1,)    linear（Q 值，float32）
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn

INPUT_DIM = 567
STATE_DIM = 513
ACTION_DIM = 54
TOTAL_FLOATS = 1_341_953
LAYER_SHAPES = [
    ((512, 567), (512,)),
    ((512, 512), (512,)),
    ((512, 512), (512,)),
    ((512, 512), (512,)),
    ((512, 512), (512,)),
    ((1, 512), (1,)),
]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS_BIN = REPO_ROOT / "public" / "models" / "danzero_weights.bin"
DEFAULT_GOLDEN_JSON = (
    REPO_ROOT / "src" / "core" / "ai_danzero" / "danzero_golden_samples.json"
)


class DanZeroBaseNet(nn.Module):
    """与 DanZeroModel 完全同构的 6 层 MLP（输入 567 = state513 + action54）。"""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(567, 512) for _ in range(1)])
        self.hidden = nn.ModuleList([nn.Linear(512, 512) for _ in range(4)])
        self.out = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.layers[0](x))
        for layer in self.hidden:
            h = torch.tanh(layer(h))
        return self.out(h).squeeze(-1)

    def q_batch(
        self,
        state513: torch.Tensor,
        actions54: torch.Tensor,
    ) -> torch.Tensor:
        """state513: (513,) 或 (B,513)；actions54: (K,54) 或 (B,K,54) → Q 值。

        支持共享 state、多候选动作的批量前向（与 TS/WASM predictBatchWithSharedState 对齐）。
        """
        if state513.dim() == 1:
            state513 = state513.unsqueeze(0)
        if actions54.dim() == 2:
            actions54 = actions54.unsqueeze(0)
        b, k, _ = actions54.shape
        state_rep = state513.unsqueeze(1).expand(b, k, STATE_DIM)
        x = torch.cat([state_rep, actions54], dim=-1).reshape(b * k, INPUT_DIM)
        return self.forward(x).reshape(b, k)


def load_base_weights(
    weights_bin: str | Path = DEFAULT_WEIGHTS_BIN,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """按二进制布局切出 [(W(out,in), b(out)), ...]（全 float32）。"""
    raw = np.fromfile(str(weights_bin), dtype="<f4")
    if raw.size != TOTAL_FLOATS:
        raise ValueError(f"权重 float 数不符：{raw.size} != {TOTAL_FLOATS}")
    params: list[tuple[np.ndarray, np.ndarray]] = []
    offset = 0
    for w_shape, b_shape in LAYER_SHAPES:
        w_n = int(np.prod(w_shape))
        b_n = int(np.prod(b_shape))
        w = raw[offset : offset + w_n].reshape(w_shape).copy()
        offset += w_n
        b = raw[offset : offset + b_n].reshape(b_shape).copy()
        offset += b_n
        params.append((w, b))
    if offset != raw.size:
        raise ValueError("权重未完全消费")
    return params


def build_base_model(
    weights_bin: str | Path = DEFAULT_WEIGHTS_BIN,
    dtype: torch.dtype = torch.float32,
) -> DanZeroBaseNet:
    """把 danzero_weights.bin 导入 PyTorch DanZeroBaseNet（eval 模式）。"""
    model = DanZeroBaseNet()
    params = load_base_weights(weights_bin)
    linears: list[nn.Linear] = [model.layers[0], *model.hidden, model.out]
    with torch.no_grad():
        for linear, (w, b) in zip(linears, params):
            linear.weight.copy_(torch.from_numpy(w).to(dtype))
            linear.bias.copy_(torch.from_numpy(b).to(dtype))
    model.to(dtype)
    model.eval()
    return model


def load_golden_samples(
    golden_json: str | Path = DEFAULT_GOLDEN_JSON,
) -> list[tuple[np.ndarray, float]]:
    data = json.loads(Path(golden_json).read_text(encoding="utf-8"))
    out: list[tuple[np.ndarray, float]] = []
    for sample in data["samples"]:
        out.append((np.asarray(sample["input"], dtype=np.float32), float(sample["q"])))
    return out


def check_against_golden(
    model: DanZeroBaseNet,
    golden_json: str | Path = DEFAULT_GOLDEN_JSON,
) -> dict:
    """用 golden 样本检查 torch 前向与参考 Q 的一致性。"""
    samples = load_golden_samples(golden_json)
    x = torch.from_numpy(np.stack([s[0] for s in samples]))
    expected = np.asarray([s[1] for s in samples], dtype=np.float32)
    with torch.no_grad():
        got = model(x).cpu().numpy()
    diff = np.abs(got - expected)
    return {
        "count": len(samples),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "expected": expected.tolist(),
        "got": got.tolist(),
    }


def batch_q_numpy(
    model: DanZeroBaseNet,
    state: np.ndarray,
    actions: Sequence[np.ndarray] | Iterable[np.ndarray],
) -> np.ndarray:
    """便捷：numpy state(513) + actions 列表(每个 54) → Q 值 numpy。"""
    a = np.stack(list(actions)).astype(np.float32)
    s = torch.from_numpy(np.asarray(state, dtype=np.float32))
    qt = torch.from_numpy(a)
    with torch.no_grad():
        return model.q_batch(s, qt).cpu().numpy().reshape(-1)
