"""PPO 候选重排头（残差结构）与独立价值网络。

设计（相对论文 DanZero+ 的三处改进，见基线 §27.2）：
  1) 策略 logits 做成残差：`logit(a_i) = Q(s,a_i)/τ + f(s, a1, a2, Q)`，
     `f` 输出层零初始化 → 初始模型严格等于基座 Q 的 argmax（零残差自检），
     省去从随机头把基座能力学回来的样本开销；τ 用基座自对弈的 top1−top2 Q 差分布标定。
  2) 策略网络只看公开信息（state513 + 两个候选动作特征54 + 两个 Q 值），**不看暗牌**；
  3) 价值网络独立（不共享主干），训练时可额外输入四家手牌等完美信息（PerfectDou 式），
     部署/推理只导出策略头（+ 基座）。

注意：策略头参数（默认 hidden 512,512,512,256）≈ 98 万参数 ≈ 3.9MB，不是"几 KB"。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn

STATE_DIM = 513
ACTION_DIM = 54
PERFECT_INFO_DIM = 3 * 54  # 其余三家手牌 one-hot/计数（价值网络训练专用）


@dataclass
class ResidualHeadConfig:
    state_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    hidden: tuple[int, ...] = (512, 512, 512)
    out_hidden: int = 256
    # τ 标定（qGapStats：top1−top2 Q 差 p25/p50/p75/p90 = 0.045/0.149/0.350/0.634）：
    # τ=0.1 时 softmax(Q/τ) 采到第二候选的平均概率 ≈21%（τ=0.05→15%，τ=0.2→29%）
    tau: float = 0.1
    k: int = 2

    def input_dim(self) -> int:
        return self.state_dim + self.k * self.action_dim + self.k


class ResidualTop2Head(nn.Module):
    """残差 top-k 策略头：logits = Q/τ + f(s, a_1..a_k, Q_1..Q_k)（输出层零初始化）。"""

    def __init__(self, config: ResidualHeadConfig | None = None) -> None:
        super().__init__()
        self.config = config or ResidualHeadConfig()
        if self.config.k != 2:
            raise ValueError("ResidualTop2Head 目前只支持 k=2（论文 3/5 候选沿用 2 候选超参会更差）")
        dims = [self.config.input_dim(), *self.config.hidden, self.config.out_hidden]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.Tanh())
        self.trunk = nn.Sequential(*layers)
        self.logit_head = nn.Linear(dims[-1], self.config.k)
        # 零初始化：初始残差 f ≡ 0 → 初始策略严格等于基座 Q/τ 的 argmax
        with torch.no_grad():
            self.logit_head.weight.zero_()
            self.logit_head.bias.zero_()

    def forward(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        q_values: torch.Tensor,
    ) -> torch.Tensor:
        """state:(B,513) actions:(B,2,54) q_values:(B,2) → logits:(B,2)。"""
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if actions.dim() == 2:
            actions = actions.unsqueeze(0)
        if q_values.dim() == 1:
            q_values = q_values.unsqueeze(0)
        b = state.shape[0]
        flat_actions = actions.reshape(b, self.config.k * self.config.action_dim)
        x = torch.cat([state, flat_actions, q_values], dim=-1)
        residual = self.logit_head(self.trunk(x))
        return q_values / self.config.tau + residual

    def policy(self, state: torch.Tensor, actions: torch.Tensor, q_values: torch.Tensor) -> torch.Tensor:
        """返回候选动作上的 softmax 概率（推理 / 采样）。"""
        return torch.softmax(self.forward(state, actions, q_values), dim=-1)

    def zero_residual_check(self) -> bool:
        """检查输出头是否仍为零（初始自检）。"""
        return bool(
            torch.count_nonzero(self.logit_head.weight).item() == 0
            and torch.count_nonzero(self.logit_head.bias).item() == 0
        )


class PerfectInfoValueNet(nn.Module):
    """独立价值网络（训练时可用四家明牌；部署不导出）。"""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        perfect_dim: int = PERFECT_INFO_DIM,
        hidden: Sequence[int] = (512, 512),
    ) -> None:
        super().__init__()
        dims = [state_dim + perfect_dim, *hidden]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.Tanh())
        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Linear(dims[-1], 1)

    def forward(self, state: torch.Tensor, perfect_info: torch.Tensor | None = None) -> torch.Tensor:
        if perfect_info is None:
            perfect_info = torch.zeros(
                state.shape[0] if state.dim() > 1 else 1, PERFECT_INFO_DIM, dtype=state.dtype
            )
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if perfect_info.dim() == 1:
            perfect_info = perfect_info.unsqueeze(0)
        return self.value_head(self.trunk(torch.cat([state, perfect_info], dim=-1))).squeeze(-1)


def parameter_stats(module: nn.Module) -> dict:
    n = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {
        "params": n,
        "trainable_params": trainable,
        "bytes_fp32": n * 4,
        "mb_fp32": round(n * 4 / 1e6, 3),
    }


def checkpoint_dict(head: ResidualTop2Head) -> dict:
    return {
        "config": asdict(head.config),
        "state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
    }
