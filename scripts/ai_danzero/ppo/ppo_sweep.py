"""无人值守 PPO β 扫描编排器（按 audit4 修订试跑计划）。

功能：
- 顺序训练 β ∈ {0.01, 0.1, 1} 三组（默认每组 200k 局、每轮 2000 局、batch 16k、adv_norm=1、entropy=0）；
- 每组每 50k 局自动跑一次 4000 对并行评估 + 改判裁判（eval.mjs --workers 8 --judge）；
- 满足“整局 meanΔ 与改判 meanFlipΔ 的 95% CI 下界均 > 0”则标记晋升（可选 --auto-promote 继续跑 300 万局）；
- 累计 500k 局仍无任何正信号（meanΔ>0 且 meanFlipΔ>0）则写 stop_no_signal.flag 并停止；
- 断点续跑：sweep_state.json 原子写；重跑同一命令自动跳过已完成的里程碑/组；训练失败自动重试。

用法示例（无人值守，macOS 防休眠）：
  nohup caffeinate -dimsu ~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/ppo_sweep.py \
      --root ~/Downloads/gdv3-rl-sweep > ~/Downloads/gdv3-rl-sweep.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PPO_LOOP = HERE / "ppo_loop.py"
DEFAULT_EVAL = REPO / "scripts" / "ai_danzero" / "out" / "eval.mjs"
DEFAULT_DESC = REPO / "scripts" / "ai_danzero" / "out" / "episodeDescriptors.json"

_STOP = False


def _on_stop(signum, _frame):
    global _STOP
    _STOP = True
    print(f"[sweep] received signal {signum}，当前子进程收尾后停止", flush=True)


def read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def run_child(cmd: list[str], log_path: Path, stop_flag: bool = True) -> int:
    """运行子进程并写入日志；收到停止信号时向子进程发 SIGINT 以让其原子收尾。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if stop_flag and _STOP:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            time.sleep(0.5)
    return proc.returncode


def summarize_train(arm_dir: Path) -> dict:
    log = arm_dir / "loop_log.jsonl"
    if not log.exists():
        return {}
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return {}
    last = rows[-1]
    m = last.get("metrics", {})
    return {
        "iteration": last.get("iteration"),
        "episodes_done": last.get("episodes_done"),
        "actor": last.get("actor", {}),
        "iterator_seconds": last.get("iterator_seconds"),
        "metrics": {
            k: m.get(k)
            for k in (
                "entropy",
                "value_loss",
                "explained_variance",
                "kl_coef",
                "kl_to_base_after",
                "kl_to_base_before",
                "approx_kl_after",
                "clip_frac",
                "logprob_sync_max_diff",
            )
        },
    }


def is_positive_signal(ev: dict) -> bool:
    judge = ev.get("judge") or {}
    return float(ev.get("meanEquityDelta", 0.0)) > 0.0 and float(judge.get("meanFlipDelta", 0.0)) > 0.0


def is_promoted(ev: dict, min_flips: int) -> bool:
    judge = ev.get("judge") or {}
    return (
        float(ev.get("ciLow", -1.0)) > 0.0
        and float(judge.get("ciLow", -1.0)) > 0.0
        and int(judge.get("flips", 0)) >= min_flips
    )


def format_eval(ev: dict) -> str:
    judge = ev.get("judge") or {}
    return (
        f"pairs={ev.get('pairs')} meanΔ={ev.get('meanEquityDelta', 0):+.5f} "
        f"CI[{ev.get('ciLow', 0):+.5f},{ev.get('ciHigh', 0):+.5f}] "
        f"div={100 * ev.get('headDivergenceRate', 0):.2f}% "
        f"judgeFlips={judge.get('flips', 0)} meanFlipΔ={judge.get('meanFlipDelta', 0):+.5f} "
        f"CI[{judge.get('ciLow', 0):+.5f},{judge.get('ciHigh', 0):+.5f}]"
    )


def train_to_target(
    arm_dir: Path, beta: float, target: int, args: argparse.Namespace, root: Path
) -> bool:
    """把 ppo_loop 推进到 episodes_done >= target；失败自动重试；返回是否成功。"""
    state_path = arm_dir / "loop_state.json"
    for attempt in range(args.train_retries + 1):
        if _STOP:
            return False
        state = read_json(state_path)
        done = int(state.get("episodes_done", 0)) if state else 0
        if done >= target:
            return True
        cmd = [
            sys.executable,
            str(PPO_LOOP),
            "--run-dir", str(arm_dir),
            "--episodes-per-iteration", str(args.episodes_per_iteration),
            "--actor-workers", str(args.actor_workers),
            "--total-episodes", str(target),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--entropy-coef", str(args.entropy_coef),
            "--kl-coef", str(beta),
            "--adv-norm", str(args.adv_norm),
            "--value-coef", str(args.value_coef),
            "--clip", str(args.clip),
            "--seed", str(args.seed),
            "--tag", f"beta{beta:g}",
        ]
        if state is None:
            cmd.append("--fresh")
        print(
            f"[sweep] train beta={beta:g} target={target} (done={done}, attempt={attempt + 1})",
            flush=True,
        )
        rc = run_child(cmd, root / "logs" / f"train_beta{beta:g}.log")
        if _STOP:
            return False
        state_after = read_json(state_path)
        done_after = int(state_after.get("episodes_done", 0)) if state_after else 0
        if rc == 0 and done_after >= target:
            return True
        print(
            f"[sweep] train beta={beta:g} target={target} failed rc={rc} done={done_after}",
            flush=True,
        )
        time.sleep(2)
    return False


def evaluate_milestone(
    arm_dir: Path, beta: float, target: int, args: argparse.Namespace, root: Path
) -> dict | None:
    state = read_json(arm_dir / "loop_state.json") or {}
    head_path = state.get("head_path")
    if not head_path or not Path(head_path).exists():
        print(f"[sweep] eval beta={beta:g} target={target}: 缺少 head_path", flush=True)
        return None
    out_path = root / "results" / f"beta{beta:g}_ep{target:06d}_eval.json"
    cmd = [
        args.node_bin,
        str(args.eval_script),
        "--head", str(head_path),
        "--descriptors", str(args.descriptors),
        "--pairs", str(args.pairs),
        "--seed", str(args.eval_seed),
        "--workers", str(args.eval_workers),
        "--judge",
        "--out", str(out_path),
    ]
    print(
        f"[sweep] eval beta={beta:g} target={target} pairs={args.pairs} workers={args.eval_workers}",
        flush=True,
    )
    t0 = time.monotonic()
    rc = run_child(cmd, root / "logs" / f"eval_beta{beta:g}_ep{target:06d}.log")
    elapsed = time.monotonic() - t0
    summary = read_json(out_path)
    if rc != 0 or summary is None:
        print(f"[sweep] eval 失败 rc={rc} out={out_path} ({elapsed:.1f}s)", flush=True)
        return None
    summary["eval_wall_s"] = round(elapsed, 1)
    print(
        f"[sweep] beta={beta:g} ep={target} eval {format_eval(summary)} wall={elapsed:.1f}s",
        flush=True,
    )
    return summary


def write_report(root: Path, state: dict) -> None:
    lines = ["# PPO β 扫描自动报告", "", f"更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines.append("| β | eps | 整局 meanΔ [95%CI] | 改判 flips / meanFlipΔ [95%CI] | 熵 | EV | 信号 |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in state.get("arms", []):
        for ms in arm.get("milestones", []):
            ev = ms.get("eval") or {}
            judge = ev.get("judge") or {}
            tr = ms.get("train") or {}
            m = tr.get("metrics") or {}
            flag = "✅晋升" if ms.get("promoted") else ("正" if ms.get("positive_signal") else "")
            ent = m.get("entropy")
            evv = m.get("explained_variance")
            ent_s = f"{ent:.3f}" if isinstance(ent, (int, float)) else "n/a"
            ev_s = f"{evv:.3f}" if isinstance(evv, (int, float)) else "n/a"
            lines.append(
                f"| {arm['beta']:g} | {ms['target']} | "
                f"{ev.get('meanEquityDelta', 0):+.5f} [{ev.get('ciLow', 0):+.5f},{ev.get('ciHigh', 0):+.5f}] | "
                f"{judge.get('flips', 0)} / {judge.get('meanFlipDelta', 0):+.5f} "
                f"[{judge.get('ciLow', 0):+.5f},{judge.get('ciHigh', 0):+.5f}] | "
                f"{ent_s} | {ev_s} | {flag} |"
            )
    lines.append("")
    lines.append(f"状态：{state.get('status')}；累计局数：{state.get('episodes_total', 0)}；晋升组：{state.get('promoted_arm')}")
    lines.append("")
    lines.append("判据：晋升 = 整局 meanΔ 与改判 meanFlipΔ 的 95% CI 下界均 > 0（且改判样本数≥min_flips）；")
    lines.append("停止 = 累计 500k 局仍无任何正信号（meanΔ>0 且 meanFlipΔ>0）。")
    report_path = root / "sweep_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO β 扫描无人值守编排器")
    parser.add_argument("--root", default=str(Path.home() / "Downloads" / "gdv3-rl-sweep"))
    parser.add_argument("--betas", default="0.01,0.1,1")
    parser.add_argument("--episodes-per-arm", type=int, default=200000)
    parser.add_argument("--eval-every", type=int, default=50000)
    parser.add_argument("--episodes-per-iteration", type=int, default=2000)
    parser.add_argument("--actor-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--adv-norm", type=int, default=1)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--eval-seed", type=int, default=777)
    parser.add_argument("--pairs", type=int, default=4000)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--no-signal-escape", type=int, default=500000)
    parser.add_argument("--min-flips-promote", type=int, default=10)
    parser.add_argument("--train-retries", type=int, default=2)
    parser.add_argument("--auto-promote", action="store_true", help="晋升后自动继续跑 --promote-total")
    parser.add_argument("--promote-total", type=int, default=3000000)
    parser.add_argument("--eval-script", default=str(DEFAULT_EVAL))
    parser.add_argument("--descriptors", default=str(DEFAULT_DESC))
    parser.add_argument("--node-bin", default="node")
    args = parser.parse_args()
    args.root = str(Path(args.root).expanduser().resolve())
    args.eval_script = str(Path(args.eval_script).expanduser().resolve())
    args.descriptors = str(Path(args.descriptors).expanduser().resolve())
    return args


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)
    betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]
    if not betas:
        raise SystemExit("sweep: --betas 为空")
    milestones = list(range(args.eval_every, args.episodes_per_arm + 1, args.eval_every))
    if not milestones:
        milestones = [args.episodes_per_arm]
    elif milestones[-1] < args.episodes_per_arm:
        milestones.append(args.episodes_per_arm)

    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGTERM, _on_stop)

    state_path = root / "sweep_state.json"
    state = read_json(state_path) or {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "config": vars(args),
        "arms": [],
        "promoted_arm": None,
        "episodes_total": 0,
    }
    state["status"] = "running"
    state["config"] = vars(args)
    for beta in betas:
        if not any(abs(float(a["beta"]) - beta) < 1e-12 for a in state["arms"]):
            state["arms"].append(
                {"beta": beta, "dir": str(root / f"beta{beta:g}"), "status": "pending", "milestones": []}
            )
    write_json_atomic(state_path, state)

    print(
        f"[sweep] root={root} betas={betas} milestones={milestones} "
        f"eval_pairs={args.pairs} eval_workers={args.eval_workers} auto_promote={args.auto_promote}",
        flush=True,
    )

    for beta in betas:
        if _STOP:
            break
        if state.get("promoted_arm") is not None:
            break
        arm = next(a for a in state["arms"] if abs(float(a["beta"]) - beta) < 1e-12)
        arm_dir = Path(arm["dir"])
        arm["status"] = "training"
        for target in milestones:
            if _STOP or state.get("promoted_arm") is not None:
                break
            existing = next(
                (m for m in arm.get("milestones", []) if m.get("target") == target and m.get("eval")),
                None,
            )
            if existing is not None:
                print(f"[sweep] skip beta={beta:g} target={target} (already done)", flush=True)
                continue
            ok = train_to_target(arm_dir, beta, target, args, root)
            if not ok:
                if _STOP:
                    state["status"] = "interrupted"
                    write_json_atomic(state_path, state)
                    write_report(root, state)
                    return 130
                arm["status"] = "failed"
                state["status"] = "failed"
                write_json_atomic(state_path, state)
                write_report(root, state)
                return 1
            ev = evaluate_milestone(arm_dir, beta, target, args, root)
            if ev is None:
                if _STOP:
                    state["status"] = "interrupted"
                    write_json_atomic(state_path, state)
                    write_report(root, state)
                    return 130
                arm["status"] = "eval_failed"
                state["status"] = "eval_failed"
                write_json_atomic(state_path, state)
                write_report(root, state)
                return 1
            train_summary = summarize_train(arm_dir)
            ev_slim = {k: v for k, v in ev.items() if k not in ("pairValues", "judgeDeltas")}
            record = {
                "target": target,
                "train": train_summary,
                "eval": ev_slim,
                "eval_file": str(root / "results" / f"beta{beta:g}_ep{target:06d}_eval.json"),
                "positive_signal": is_positive_signal(ev),
                "promoted": is_promoted(ev, args.min_flips_promote),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            arm.setdefault("milestones", []).append(record)
            if record["promoted"]:
                state["promoted_arm"] = beta
                arm["status"] = "promoted"
            state["episodes_total"] = sum(
                max((m["target"] for m in a.get("milestones", [])), default=0)
                for a in state["arms"]
            )
            write_json_atomic(state_path, state)
            write_report(root, state)
            print(
                f"[sweep] beta={beta:g} ep={target} done: eval_meanΔ={ev_slim.get('meanEquityDelta', 0):+.5f} "
                f"judge_flips={(ev_slim.get('judge') or {}).get('flips', 0)} "
                f"promoted={record['promoted']} positive={record['positive_signal']}",
                flush=True,
            )
            if record["promoted"]:
                break
            if args.no_signal_escape > 0 and state["episodes_total"] >= args.no_signal_escape:
                any_pos = any(
                    m.get("positive_signal")
                    for a in state["arms"]
                    for m in a.get("milestones", [])
                )
                if not any_pos:
                    (root / "stop_no_signal.flag").write_text(
                        json.dumps(
                            {
                                "episodes_total": state["episodes_total"],
                                "reason": "no_positive_signal",
                                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            },
                            ensure_ascii=False,
                            indent=1,
                        ),
                        encoding="utf-8",
                    )
                    state["status"] = "stopped_no_signal"
                    write_json_atomic(state_path, state)
                    write_report(root, state)
                    print(
                        f"[sweep] 累计 {state['episodes_total']} 局无任何正信号 → stop_no_signal.flag",
                        flush=True,
                    )
                    return 0
        if _STOP or state.get("promoted_arm") is not None:
            break
        if arm.get("status") != "promoted":
            arm["status"] = "completed"
        write_json_atomic(state_path, state)

    if _STOP:
        state["status"] = "interrupted"
        write_json_atomic(state_path, state)
        write_report(root, state)
        print("[sweep] interrupted（已保存状态，重跑同一命令可续跑）", flush=True)
        return 130

    promoted_beta = state.get("promoted_arm")
    if promoted_beta is None:
        state["status"] = "done_no_promotion"
        write_json_atomic(state_path, state)
        write_report(root, state)
        print("[sweep] 三组均已完成，无组满足晋升条件", flush=True)
        return 0

    arm = next(a for a in state["arms"] if abs(float(a["beta"]) - promoted_beta) < 1e-12)
    arm_dir = Path(arm["dir"])
    if not args.auto_promote:
        state["status"] = "promoted_pending_3m"
        write_json_atomic(state_path, state)
        write_report(root, state)
        print(
            f"[sweep] 组 β={promoted_beta:g} 满足晋升条件；未开启 --auto-promote，"
            "请人工确认后用 ppo_loop 续训到 300 万局",
            flush=True,
        )
        return 0

    print(
        f"[sweep] 自动晋升：β={promoted_beta:g} 继续训练到 {args.promote_total} 局", flush=True
    )
    state["status"] = "promoting"
    write_json_atomic(state_path, state)
    ok = train_to_target(arm_dir, promoted_beta, args.promote_total, args, root)
    if not ok:
        state["status"] = "promote_train_failed"
        write_json_atomic(state_path, state)
        write_report(root, state)
        return 1
    if _STOP:
        state["status"] = "interrupted"
        write_json_atomic(state_path, state)
        write_report(root, state)
        return 130
    ev = evaluate_milestone(arm_dir, promoted_beta, args.promote_total, args, root)
    if ev is not None:
        arm.setdefault("milestones", []).append(
            {
                "target": args.promote_total,
                "train": summarize_train(arm_dir),
                "eval": {k: v for k, v in ev.items() if k not in ("pairValues", "judgeDeltas")},
                "eval_file": str(
                    root / "results" / f"beta{promoted_beta:g}_ep{args.promote_total:06d}_eval.json"
                ),
                "positive_signal": is_positive_signal(ev),
                "promoted": True,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    state["status"] = "promote_completed"
    state["episodes_total"] = max(state.get("episodes_total", 0), args.promote_total)
    write_json_atomic(state_path, state)
    write_report(root, state)
    print(f"[sweep] 3M 训练完成，最终评估已写入报告；dir={arm_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
