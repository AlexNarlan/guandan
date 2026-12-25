"""PPO learner（单局 episode、γ=1、权益增量奖励；残差 top-2 策略头 + 独立完美信息价值网）。

流程（每个 iteration 由外部协调器喂入 actor 样本文件）：
  1. 读 PPOD 样本 → 旧价值 V_old(s, perfect)（无梯度）、advantage = return − V_old（γ=1）；
  2. 自检：用当前策略头重算 old logprob，与 actor 记录的 logprob_old 比对（确保 actor/learner 头同步）；
  3. PPO 多 epoch / minibatch 更新（clip 0.2、loss 权重 1 / 0.5 / 0.05，Adam lr=1e-4）；
  4. 保存原子 checkpoint（head + value + 两个优化器 + meta）并导出 PPOH 头文件供 actor 下一轮使用。

用法：
  ~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/train_ppo.py \
     --sample-files out/samples.bin --run-dir /tmp/ppo_run --export-head out/head_v1.bin \
     [--epochs 2 --batch-size 2048 --lr 1e-4 --resume]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from checkpoint import (  # noqa: E402
    CHECKPOINT_DIR,
    atomic_torch_save,
    atomic_write_json,
    latest_checkpoint,
    load_checkpoint,
    write_progress,
)
from data_io import SampleBatch, merge_batches, parse_sample_file, summarize_batch  # noqa: E402
from head_io import export_head_binary  # noqa: E402
from residual_head import PerfectInfoValueNet, ResidualHeadConfig, ResidualTop2Head  # noqa: E402


def make_models(config: ResidualHeadConfig) -> tuple[ResidualTop2Head, PerfectInfoValueNet]:
    return ResidualTop2Head(config), PerfectInfoValueNet()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-files", required=True, help="逗号分隔的 PPOD 样本文件列表")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--export-head", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="向基座 softmax(Q/τ) 的 KL 正则系数 β（0=关闭；建议 0.01/0.1/1 扫描）",
    )
    parser.add_argument("--adv-norm", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", default="ppo")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_dir = Path(args.run_dir)
    (run_dir / CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    config = ResidualHeadConfig()
    head, value_net = make_models(config)
    policy_opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=args.lr)
    update_step = 0
    if args.resume:
        ckpt_path = latest_checkpoint(run_dir)
        if ckpt_path is not None:
            ckpt = load_checkpoint(ckpt_path)
            config = ResidualHeadConfig(**ckpt["meta"]["config"])
            head, value_net = make_models(config)
            head.load_state_dict(ckpt["state_dicts"]["head"])
            value_net.load_state_dict(ckpt["state_dicts"]["value"])
            policy_opt = torch.optim.Adam(head.parameters(), lr=args.lr)
            value_opt = torch.optim.Adam(value_net.parameters(), lr=args.lr)
            policy_opt.load_state_dict(ckpt["state_dicts"]["policy_opt"])
            value_opt.load_state_dict(ckpt["state_dicts"]["value_opt"])
            update_step = int(ckpt["meta"]["update_step"])
            print(f"[{args.tag}] resumed @ update_step={update_step} from {ckpt_path.name}")

    sample_paths = [p.strip() for p in args.sample_files.split(",") if p.strip()]
    batches = [parse_sample_file(p) for p in sample_paths]
    batch = merge_batches(batches)
    summary = summarize_batch(batch)
    print(f"[{args.tag}] samples: {summary}")

    state_t = torch.from_numpy(batch.state)
    a1_t = torch.from_numpy(batch.a1)
    a2_t = torch.from_numpy(batch.a2)
    actions_t = torch.stack([a1_t, a2_t], dim=1)
    q_t = torch.from_numpy(batch.q)
    chosen_t = torch.from_numpy(batch.chosen)
    old_logprob_t = torch.from_numpy(batch.logprob_old)
    perfect_t = torch.from_numpy(batch.perfect)
    returns_t = torch.from_numpy(batch.return_)

    with torch.no_grad():
        old_values = value_net(state_t, perfect_t)
        old_logits = head(state_t, actions_t, q_t)
        old_log_probs = F.log_softmax(old_logits, dim=-1)
        recomputed = old_log_probs.gather(1, chosen_t.unsqueeze(1)).squeeze(1)
        logprob_sync_diff = float((recomputed - old_logprob_t).abs().max())
        # 基座先验 softmax(Q/τ)（不随 head 更新；KL 正则以它为锚点，初始 KL=0）
        base_log_probs = F.log_softmax(q_t / config.tau, dim=-1)
        kl_base_before = float(
            (old_log_probs.exp() * (old_log_probs - base_log_probs)).sum(dim=-1).mean().item()
        )
    old_logprob = old_logprob_t
    advantages = returns_t - old_values
    if args.adv_norm:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    advantages = advantages.detach()
    print(
        f"[{args.tag}] self-check: max|logprob(head)-logprob(actor)|={logprob_sync_diff:.2e}; "
        f"mean_reward={summary['mean_reward_ns']:.4f}; mean_V={float(old_values.mean()):.4f}"
    )

    n = batch.n_decisions
    started = time.monotonic()
    stat = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "kl": 0.0,
        "kl_base": 0.0,
        "clip_frac": 0.0,
        "steps": 0,
    }
    for _epoch in range(args.epochs):
        perm = torch.randperm(n)
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            b_logits = head(state_t[idx], actions_t[idx], q_t[idx])
            log_probs = F.log_softmax(b_logits, dim=-1)
            new_logprob = log_probs.gather(1, chosen_t[idx].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(new_logprob - old_logprob[idx])
            adv = advantages[idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            kl_base = (probs * (log_probs - base_log_probs[idx])).sum(dim=-1).mean()
            values = value_net(state_t[idx], perfect_t[idx])
            value_loss = F.mse_loss(values, returns_t[idx])
            loss = (
                policy_loss
                + args.value_coef * value_loss
                - args.entropy_coef * entropy
                + args.kl_coef * kl_base
            )
            policy_opt.zero_grad()
            value_opt.zero_grad()
            loss.backward()
            policy_opt.step()
            value_opt.step()
            update_step += 1
            stat["policy_loss"] += float(policy_loss.item())
            stat["value_loss"] += float(value_loss.item())
            stat["entropy"] += float(entropy.item())
            stat["kl"] += float((old_logprob[idx] - new_logprob).mean().item())
            stat["kl_base"] += float(kl_base.item())
            stat["clip_frac"] += float(((ratio - 1.0).abs() > args.clip).float().mean().item())
            stat["steps"] += 1

    with torch.no_grad():
        new_values = value_net(state_t, perfect_t)
        var_ret = float(returns_t.var(unbiased=False))
        explained_var = 1.0 - float((returns_t - new_values).var(unbiased=False)) / max(var_ret, 1e-12)
        new_log_probs = F.log_softmax(head(state_t, actions_t, q_t), dim=-1)
        new_lp = new_log_probs.gather(1, chosen_t.unsqueeze(1)).squeeze(1)
        total_kl = float((old_logprob - new_lp).mean().item())
        kl_base_after = float(
            (new_log_probs.exp() * (new_log_probs - base_log_probs)).sum(dim=-1).mean().item()
        )
    steps = max(1, stat["steps"])
    metrics = {
        "update_step": update_step,
        "samples": summary,
        "logprob_sync_max_diff": logprob_sync_diff,
        "kl_coef": args.kl_coef,
        "kl_to_base_before": kl_base_before,
        "kl_to_base_after": kl_base_after,
        "kl_to_base_loss": stat["kl_base"] / steps,
        "policy_loss": stat["policy_loss"] / steps,
        "value_loss": stat["value_loss"] / steps,
        "entropy": stat["entropy"] / steps,
        "clip_frac": stat["clip_frac"] / steps,
        "approx_kl_batch": stat["kl"] / steps,
        "approx_kl_after": total_kl,
        "explained_variance": explained_var,
        "elapsed_s": round(time.monotonic() - started, 2),
    }

    ckpt_payload = {
        "meta": {
            "update_step": update_step,
            "config": {**asdict(config), "hidden": list(config.hidden)},
            "metrics": metrics,
        },
        "state_dicts": {
            "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            "value": {k: v.detach().cpu().clone() for k, v in value_net.state_dict().items()},
            "policy_opt": policy_opt.state_dict(),
            "value_opt": value_opt.state_dict(),
        },
    }
    atomic_torch_save(ckpt_payload, run_dir / CHECKPOINT_DIR / f"ckpt_{update_step:08d}.pt")
    atomic_write_json(run_dir / "latest_metrics.json", metrics)
    write_progress(run_dir, update_step, "trained")
    head_meta = export_head_binary(head, args.export_head)
    print(
        json.dumps(
            {
                "metrics": metrics,
                "head_export": {k: head_meta[k] for k in ("path", "bytes", "total_floats")},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
