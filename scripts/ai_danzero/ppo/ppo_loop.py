"""PPO actor↔learner 迭代协调器（本地、Cline 外部运行；可定时/暂停/中断/断点续训）。

每个 iteration：
  1. spawn `node actor.mjs --episodes N --episode-offset <已训局数> --head <当前头>` → PPOD 样本；
  2. spawn `train_ppo.py --sample-files ... --resume --export-head <新头>` → 更新头 + learner ckpt；
  3. 提交 iteration（原子写 loop_state.json；默认删除样本省磁盘）；
  4. 检查 control/PAUSE、control/STOP、SIGINT/SIGTERM、--max-minutes、stop_loss.flag、总局数。
中断语义：迭代内中断不提交状态 → 恢复时重跑该 iteration（actor 同 seed/offset/head → 样本逐位一致；
learner 从上一 checkpoint 恢复 + 同 iteration seed → 可复现）；已提交 iteration 永不重跑。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
STATE_FILE = "loop_state.json"
PROGRESS_FILE = "loop_progress.json"
LOG_FILE = "loop_log.jsonl"
CONTROL_DIR = "control"
STOP_LOSS_FLAG = "stop_loss.flag"

_STOP_SIGNAL = False


def _on_signal(signum, _frame):
    global _STOP_SIGNAL
    _STOP_SIGNAL = True


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_cmd(cmd: list[str], cwd: Path, log_path: Path | None = None) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    interrupted = False
    while True:
        try:
            out, _ = proc.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if _STOP_SIGNAL:
                interrupted = True
                proc.terminate()
                try:
                    out, _ = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    out, _ = proc.communicate()
                break
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(out or "", encoding="utf-8")
    return (-999 if interrupted else proc.returncode), (out or "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--actor-script", default=None)
    parser.add_argument("--descriptors", default=None)
    parser.add_argument("--initial-head", default=None)
    parser.add_argument("--episodes-per-iteration", type=int, default=100)
    parser.add_argument("--actor-workers", type=int, default=1)
    parser.add_argument("--total-episodes", type=int, default=3000000)
    parser.add_argument("--max-iterations", type=int, default=10**9)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--adv-norm", type=int, default=1)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="向基座 softmax(Q/τ) 的 KL 正则系数 β（0=关闭；试跑扫描 0.01/0.1/1）",
    )
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--keep-samples", action="store_true")
    parser.add_argument("--keep-checkpoints", type=int, default=4, help="保留最近 N 个 head/learner checkpoint")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--tag", default="ppo-loop")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = run_dir / "samples"
    heads_dir = run_dir / "heads"
    logs_dir = run_dir / "logs"
    learner_dir = run_dir / "learner"
    for d in (samples_dir, heads_dir, logs_dir, learner_dir, run_dir / CONTROL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    actor_script = Path(
        args.actor_script or (REPO_ROOT / "scripts" / "ai_danzero" / "out" / "actor.mjs")
    ).resolve()
    descriptors = Path(
        args.descriptors
        or (REPO_ROOT / "scripts" / "ai_danzero" / "out" / "episodeDescriptors.json")
    ).resolve()
    initial_head = Path(
        args.initial_head or (REPO_ROOT / "scripts" / "ai_danzero" / "out" / "head_init.bin")
    ).resolve()
    node_bin = shutil.which("node")
    if node_bin is None:
        raise SystemExit("ppo_loop: 找不到 node")
    if not actor_script.exists():
        raise SystemExit(f"ppo_loop: actor bundle 不存在：{actor_script}")
    if not descriptors.exists():
        raise SystemExit(f"ppo_loop: descriptors 不存在：{descriptors}")
    if not initial_head.exists():
        raise SystemExit(f"ppo_loop: initial head 不存在：{initial_head}")

    state_path = run_dir / STATE_FILE
    config = {
        "episodes_per_iteration": args.episodes_per_iteration,
        "total_episodes": args.total_episodes,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "adv_norm": args.adv_norm,
        "entropy_coef": args.entropy_coef,
        "kl_coef": args.kl_coef,
        "value_coef": args.value_coef,
        "clip": args.clip,
    }
    state = None if args.fresh else read_json(state_path)
    if state is None:
        state = {
            "iteration": 0,
            "episodes_done": 0,
            "head_path": str(initial_head),
            "seed": args.seed,
            "config": config,
        }
        atomic_write_json(state_path, state)
    else:
        print(
            f"[{args.tag}] resume state: iteration={state['iteration']} "
            f"episodes_done={state['episodes_done']} head={state['head_path']}"
        )

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    started = time.monotonic()
    reason = "target_reached"

    def write_progress(tag: str) -> None:
        atomic_write_json(
            run_dir / PROGRESS_FILE,
            {
                "iteration": state["iteration"],
                "episodes_done": state["episodes_done"],
                "reason": tag,
                "time": time.time(),
            },
        )

    write_progress("running")
    log_path = run_dir / LOG_FILE

    def prune_old(directory: Path, pattern: str, keep: int) -> None:
        if keep <= 0:
            return
        files = sorted(directory.glob(pattern))
        for old in files[:-keep]:
            old.unlink(missing_ok=True)

    while state["episodes_done"] < args.total_episodes and state["iteration"] < args.max_iterations:
        if _STOP_SIGNAL:
            reason = "signal"
            break
        if (run_dir / CONTROL_DIR / "STOP").exists():
            reason = "stop_file"
            break
        while (run_dir / CONTROL_DIR / "PAUSE").exists():
            if _STOP_SIGNAL or (run_dir / CONTROL_DIR / "STOP").exists():
                reason = "signal" if _STOP_SIGNAL else "stop_file"
                break
            write_progress("paused")
            time.sleep(0.1)
        if reason != "target_reached":
            break
        if args.max_minutes > 0 and time.monotonic() - started >= args.max_minutes * 60:
            reason = "time_budget"
            break
        if (run_dir / STOP_LOSS_FLAG).exists() and not args.force:
            reason = "stop_loss"
            break

        iteration = int(state["iteration"])
        episodes_done = int(state["episodes_done"])
        batch_eps = min(args.episodes_per_iteration, args.total_episodes - episodes_done)
        sample_path = samples_dir / f"iter_{iteration:06d}.bin"
        summary_path = samples_dir / f"iter_{iteration:06d}.json"
        student_head = heads_dir / f"head_iter_{iteration + 1:06d}.bin"
        t0 = time.monotonic()

        # ---- actor 阶段（可多进程并行；每个进程处理一段 episodeIndex）----
        workers = max(1, int(args.actor_workers))
        chunk = (batch_eps + workers - 1) // workers
        worker_specs = []
        for w in range(workers):
            offset = episodes_done + w * chunk
            eps_w = min(chunk, batch_eps - w * chunk)
            if eps_w <= 0:
                break
            sp = samples_dir / f"iter_{iteration:06d}_w{w}.bin"
            sm = samples_dir / f"iter_{iteration:06d}_w{w}.json"
            worker_specs.append((w, offset, eps_w, sp, sm))
        actor_procs = []
        actor_logs = []
        for w, offset, eps_w, sp, sm in worker_specs:
            cmd = [
                node_bin,
                str(actor_script),
                "--seed", str(args.seed),
                "--episodes", str(eps_w),
                "--episode-offset", str(offset),
                "--head", str(state["head_path"]),
                "--descriptors", str(descriptors),
                "--out", str(sp),
                "--summary", str(sm),
            ]
            log_file_path = logs_dir / f"actor_iter_{iteration:06d}_w{w}.log"
            log_file = open(log_file_path, "w", encoding="utf-8")
            actor_logs.append(log_file)
            actor_procs.append(
                subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log_file, stderr=subprocess.STDOUT)
            )
        actor_failed = False
        while any(p.poll() is None for p in actor_procs):
            if _STOP_SIGNAL:
                for p in actor_procs:
                    if p.poll() is None:
                        p.terminate()
                break
            time.sleep(0.05)
        for p in actor_procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        for lf in actor_logs:
            lf.close()
        if _STOP_SIGNAL:
            reason = "signal"
            break
        for p in actor_procs:
            if p.returncode != 0:
                actor_failed = True
        if actor_failed:
            print(f"[{args.tag}] actor 失败 rc={[p.returncode for p in actor_procs]}")
            reason = "actor_failed"
            break
        worker_summaries = [read_json(sm) or {} for (_w, _o, _e, _sp, sm) in worker_specs]
        tot_eps = sum(int(s.get("episodes", 0)) for s in worker_summaries)
        tot_dec = sum(int(s.get("decisions", 0)) for s in worker_summaries)
        actor_summary = {
            "episodes": tot_eps,
            "decisions": tot_dec,
            "meanDecisionsPerEpisode": tot_dec / max(1, tot_eps),
            "meanRewardNS": sum(
                float(s.get("meanRewardNS", 0.0)) * int(s.get("episodes", 0)) for s in worker_summaries
            ) / max(1, tot_eps),
            "nsWinRate": sum(
                float(s.get("nsWinRate", 0.0)) * int(s.get("episodes", 0)) for s in worker_summaries
            ) / max(1, tot_eps),
            "workers": len(worker_specs),
        }
        sample_files = [str(sp) for (_w, _o, _e, sp, _sm) in worker_specs]

        learner_cmd = [
            sys.executable,
            str(HERE / "train_ppo.py"),
            "--sample-files", ",".join(sample_files),
            "--run-dir", str(learner_dir),
            "--export-head", str(student_head),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--adv-norm", str(args.adv_norm),
            "--entropy-coef", str(args.entropy_coef),
            "--kl-coef", str(args.kl_coef),
            "--value-coef", str(args.value_coef),
            "--clip", str(args.clip),
            "--seed", str(args.seed + iteration * 7919),
            "--tag", f"{args.tag}-iter{iteration}",
        ]
        if iteration > 0:
            learner_cmd.append("--resume")
        rc, out = run_cmd(learner_cmd, REPO_ROOT, logs_dir / f"learner_iter_{iteration:06d}.log")
        if _STOP_SIGNAL:
            reason = "signal"
            break
        if rc != 0:
            print(f"[{args.tag}] learner 失败 rc={rc}:\n{out[-1500:]}")
            reason = "learner_failed"
            break
        metrics = read_json(learner_dir / "latest_metrics.json") or {}

        state["iteration"] = iteration + 1
        state["episodes_done"] = episodes_done + batch_eps
        state["head_path"] = str(student_head)
        atomic_write_json(state_path, state)
        record = {
            "iteration": iteration,
            "episodes": batch_eps,
            "episodes_done": state["episodes_done"],
            "actor": actor_summary,
            "metrics": metrics,
            "iterator_seconds": round(time.monotonic() - t0, 2),
        }
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if not args.keep_samples:
            for sp in sample_files:
                Path(sp).unlink(missing_ok=True)
            for (_w, _o, _e, _sp, sm) in worker_specs:
                sm.unlink(missing_ok=True)
        prune_old(learner_dir / "checkpoints", "ckpt_*.pt", args.keep_checkpoints)
        prune_old(heads_dir, "head_iter_*.bin", args.keep_checkpoints)
        print(
            f"[{args.tag}] iter {iteration} done: eps={state['episodes_done']} "
            f"rewardNS={actor_summary.get('meanRewardNS', float('nan')):.4f} "
            f"kl={metrics.get('approx_kl_after', float('nan')):.4g} "
            f"ev={metrics.get('explained_variance', float('nan')):.3f} "
            f"t={record['iterator_seconds']}s"
        )
        write_progress("running")

    write_progress(reason)
    print(f"[{args.tag}] exit reason={reason} iteration={state['iteration']} episodes={state['episodes_done']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

