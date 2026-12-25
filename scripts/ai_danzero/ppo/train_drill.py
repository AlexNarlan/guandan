"""可恢复/可暂停/可定时——确定性微型训练演练（用真实 ResidualTop2Head，但数据与任务为合成）。

用途：在正式 PPO 训练前验证 checkpoint / 信号 / 暂停 / 崩溃恢复 / 有界运行 / 止损 的正确性：
- 每个 episode 用全局 torch RNG 生成合成 batch（因此必须正确保存/恢复 RNG 状态，结果才能与连续训练逐位一致）；
- 每个 episode 做一次 Adam 更新（真实头 + 真实优化器状态）；
- checkpoint 保存 head/optimizer/RNG/meta；支持 SIGINT/SIGTERM、control/PAUSE、control/STOP、
  --max-minutes（定时/有界）、--stop-loss-episode（止损流）。

运行示例（由 resilience_drill.py 编排，也可手动）：
  ~/.venvs/gdv3-rl/bin/python train_drill.py --run-dir /tmp/drillA --episodes 120 --checkpoint-every 10
  ~/.venvs/gdv3-rl/bin/python train_drill.py --run-dir /tmp/drillA --episodes 120 --checkpoint-every 10 --resume
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from checkpoint import (  # noqa: E402
    CHECKPOINT_DIR,
    PROGRESS_FILE,
    STOP_LOSS_FLAG,
    STOP_LOSS_REPORT,
    atomic_torch_save,
    atomic_write_json,
    control_flag,
    latest_checkpoint,
    load_checkpoint,
    read_json,
    write_progress,
)
from residual_head import ResidualHeadConfig, ResidualTop2Head  # noqa: E402

_STOP_SIGNAL = False


def _handle_signal(signum, _frame):
    global _STOP_SIGNAL
    _STOP_SIGNAL = True


def make_head(args: argparse.Namespace) -> ResidualTop2Head:
    # 小 hidden 以加快演练；结构/输入维度/零初始化与真实训练一致
    config = ResidualHeadConfig(hidden=(args.hidden,), out_hidden=args.out_hidden, tau=args.tau)
    return ResidualTop2Head(config)


def _episode_of_last(run_dir: Path) -> int:
    progress = read_json(run_dir / PROGRESS_FILE)
    return int(progress["episode"]) if progress else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--episode-sleep-ms", type=float, default=0.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--out-hidden", type=int, default=32)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--stop-loss-episode", type=int, default=-1)
    parser.add_argument("--tag", default="drill")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    run_dir = Path(args.run_dir)
    (run_dir / CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    stop_loss_flag = run_dir / STOP_LOSS_FLAG
    if stop_loss_flag.exists() and not args.force:
        print(f"[{args.tag}] stop_loss.flag 存在，拒绝继续（需 --force）：{stop_loss_flag}")
        write_progress(run_dir, _episode_of_last(run_dir), "stop_loss_refused")
        return 0

    head = make_head(args)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    episode = 0
    if args.resume:
        ckpt_path = latest_checkpoint(run_dir)
        if ckpt_path is not None:
            ckpt = load_checkpoint(ckpt_path)
            episode = int(ckpt["meta"]["episode"])
            head.load_state_dict(ckpt["state_dicts"]["head"])
            optimizer.load_state_dict(ckpt["state_dicts"]["optimizer"])
            torch.set_rng_state(ckpt["state_dicts"]["torch_rng_state"])
            print(f"[{args.tag}] resumed from {ckpt_path.name} @ episode={episode}")
        else:
            print(f"[{args.tag}] 无 checkpoint，从头开始")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    started = time.monotonic()
    reason = "completed"
    last_saved = -1

    def save_ckpt(reason_tag: str) -> None:
        nonlocal last_saved
        payload = {
            "meta": {
                "episode": episode,
                "config": {
                    "hidden": args.hidden,
                    "out_hidden": args.out_hidden,
                    "tau": args.tau,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "seed": args.seed,
                },
                "reason": reason_tag,
            },
            "state_dicts": {
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state().clone(),
            },
        }
        atomic_torch_save(payload, run_dir / CHECKPOINT_DIR / f"ckpt_{episode:08d}.pt")
        last_saved = episode

    write_progress(run_dir, episode, "running")

    while episode < args.episodes:
        if _STOP_SIGNAL:
            reason = "signal"
            break
        if control_flag(run_dir, "STOP"):
            reason = "stop_file"
            break
        while control_flag(run_dir, "PAUSE"):
            if _STOP_SIGNAL or control_flag(run_dir, "STOP"):
                reason = "signal" if _STOP_SIGNAL else "stop_file"
                break
            time.sleep(0.05)
            write_progress(run_dir, episode, "paused")
        if reason != "completed":
            break
        if args.max_minutes > 0 and time.monotonic() - started >= args.max_minutes * 60:
            reason = "time_budget"
            break
        if args.stop_loss_episode >= 0 and episode >= args.stop_loss_episode and not args.force:
            save_ckpt("stop_loss")
            report = {
                "episode": episode,
                "trigger": "stop_loss_episode",
                "metric": -0.012,
                "ci_low": -0.031,
                "ci_high": 0.007,
            }
            atomic_write_json(run_dir / STOP_LOSS_REPORT, report)
            stop_loss_flag.write_text(json.dumps(report), encoding="utf-8")
            write_progress(run_dir, episode, "stop_loss")
            print(f"[{args.tag}] stop-loss triggered @ episode={episode}")
            return 0

        # ---- 训练一步（数据来自全局 torch RNG，必须被 checkpoint 正确恢复）----
        b = args.batch_size
        state = torch.randn(b, 513)
        actions = torch.randn(b, 2, 54)
        q_values = torch.randn(b, 2) * 2.0
        logits = head(state, actions, q_values)
        target = ((q_values[:, 1] - q_values[:, 0]) + 0.5 * state[:, 0] > 0).long()
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        episode += 1

        if args.checkpoint_every > 0 and episode % args.checkpoint_every == 0:
            save_ckpt("interval")
            write_progress(run_dir, episode, "running")
        elif episode == args.episodes:
            save_ckpt("final")
        if args.episode_sleep_ms > 0:
            time.sleep(args.episode_sleep_ms / 1000.0)

    if reason != "completed" or last_saved != episode:
        save_ckpt(reason)
    write_progress(run_dir, episode, reason)
    print(f"[{args.tag}] exit reason={reason} episode={episode}/{args.episodes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
