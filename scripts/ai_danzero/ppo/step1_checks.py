"""步骤 1 自检（Python 侧）：

1. 权重导入对齐：danzero_weights.bin → PyTorch 6 层 MLP，逐 golden 样本比对参考 Q；
2. 与 TS/WASM 特征管线对齐：用 qGapStats.json 里的真实决策 fixture（state513 + actions54）
   比对 torch 批量前向 Q 与 TS/WASM 的 Q（max|Δ| 应 < 1e-4，float32 误差量级）；
3. 零残差自检：ResidualTop2Head（输出层零初始化）→ logits 严格等于 Q/τ，argmax 与基座一致；
   一次梯度更新后残差可非零；保存/加载 roundtrip 一致；
4. 参数规模/字节数（策略头 ≈ 97.5 万参数 ≈ 3.9MB），价值网络独立（无共享参数）。

用法：
  ~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/step1_checks.py
退出码 0 表示全部通过。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PPO_DIR))

from base_model import (  # noqa: E402
    build_base_model,
    check_against_golden,
    DEFAULT_WEIGHTS_BIN,
)
from residual_head import (  # noqa: E402
    PerfectInfoValueNet,
    ResidualHeadConfig,
    ResidualTop2Head,
    checkpoint_dict,
    parameter_stats,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
QGAP_PATH = REPO_ROOT / "scripts" / "ai_danzero" / "out" / "qGapStats.json"


def main() -> int:
    report: dict = {}

    # ---- 1. 基座权重导入对齐（golden）----
    model = build_base_model(DEFAULT_WEIGHTS_BIN)
    golden = check_against_golden(model)
    report["golden"] = {
        "count": golden["count"],
        "max_abs_diff": golden["max_abs_diff"],
        "mean_abs_diff": golden["mean_abs_diff"],
    }
    assert golden["max_abs_diff"] < 1e-4, f"golden Q 不一致: {golden['max_abs_diff']}"

    # ---- 2. 与 TS/WASM 真实决策 fixture 对齐 ----
    fixture_report = {"available": False}
    if QGAP_PATH.exists():
        data = json.loads(QGAP_PATH.read_text())
        fixtures = data.get("fixtures", [])
        max_diff = 0.0
        checked = 0
        with torch.no_grad():
            for fx in fixtures:
                state = torch.tensor(fx["state"], dtype=torch.float32)
                actions = torch.tensor(fx["actions"], dtype=torch.float32)
                qs_ts = np.asarray(fx["qs"], dtype=np.float32)
                qs_torch = model.q_batch(state, actions).cpu().numpy().reshape(-1)
                max_diff = max(max_diff, float(np.max(np.abs(qs_torch - qs_ts))))
                checked += 1
        fixture_report = {
            "available": True,
            "fixtures": checked,
            "max_abs_diff": max_diff,
        }
        assert max_diff < 1e-4, f"torch vs TS/WASM Q 不一致: {max_diff}"
    report["ts_wasm_fixtures"] = fixture_report

    # ---- 3. 零残差自检 ----
    torch.manual_seed(0)
    tau = 0.2
    head = ResidualTop2Head(ResidualHeadConfig(tau=tau))
    assert head.zero_residual_check(), "输出层未零初始化"
    b = 128
    state = torch.randn(b, 513)
    actions = torch.randn(b, 2, 54)
    q = torch.randn(b, 2) * 2.0
    # 确保两个候选 Q 不同（避免并列）
    q[:, 1] = q[:, 0] + torch.where(q[:, 1] == q[:, 0], torch.ones_like(q[:, 1]), q[:, 1] - q[:, 0])
    with torch.no_grad():
        logits = head(state, actions, q)
        base_argmax = q.argmax(dim=-1)
        head_argmax = logits.argmax(dim=-1)
        zero_check_max_diff = float(torch.max(torch.abs(logits - q / tau)).item())
    assert zero_check_max_diff == 0.0, f"零残差 logits 与 Q/τ 不一致: {zero_check_max_diff}"
    assert torch.equal(base_argmax, head_argmax), "零残差 argmax 与基座不一致"

    # 一次 SGD 更新 → 残差可学习（非零）
    opt = torch.optim.SGD(head.parameters(), lr=1e-2)
    target = torch.zeros(b, dtype=torch.long)
    for _ in range(3):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(state, actions, q), target)
        loss.backward()
        opt.step()
    assert not head.zero_residual_check(), "梯度更新后残差仍为 0"

    # checkpoint roundtrip
    ckpt = checkpoint_dict(head)
    tmp_path = Path("/tmp/ppo_head_roundtrip.pt")
    torch.save(ckpt, tmp_path)
    loaded = ResidualTop2Head(ResidualHeadConfig(**ckpt["config"]))
    loaded.load_state_dict(torch.load(tmp_path, weights_only=False)["state_dict"])
    with torch.no_grad():
        diff = (loaded(state, actions, q) - head(state, actions, q)).abs().max().item()
    assert diff == 0.0, f"checkpoint roundtrip 不一致: {diff}"

    report["zero_residual"] = {
        "tau": tau,
        "logits_vs_q_over_tau_max_diff": zero_check_max_diff,
        "argmax_equal": True,
        "after_update_residual_nonzero": True,
        "checkpoint_roundtrip_max_diff": float(diff),
    }

    # ---- 4. 参数规模 & 策略/价值分离 ----
    head_stats = parameter_stats(head)
    value_net = PerfectInfoValueNet()
    value_stats = parameter_stats(value_net)
    head_param_ids = {id(p) for p in head.parameters()}
    value_param_ids = {id(p) for p in value_net.parameters()}
    shared = head_param_ids & value_param_ids
    assert not shared, "策略头与价值网络共享了参数"
    report["params"] = {"policy_head": head_stats, "value_net": value_stats, "shared": len(shared)}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nSTEP1_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
