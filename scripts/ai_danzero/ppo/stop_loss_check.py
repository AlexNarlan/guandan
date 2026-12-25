"""评估 + 300 万局止损检查（本地、外部定时/手动运行）。

作用：
  1. 调 `node eval.mjs`（已打包的 eval CLI）跑「当前头 vs 基座」单局配对权益增量评估；
  2. 读 loop_state.json 的已训局数：
     - 未到 --min-episodes → status=not_due（只记录，不写 stop_loss.flag）；
     - 已到阈值且 95% CI 下界 <= 0 → status=stop_loss，写 stop_loss.flag + stop_loss_report.json
       （ppo_loop.py 见到该 flag 会拒绝继续，除非 --force）；
     - 已到阈值且 CI 下界 > 0 → status=pass。
  3. 追加历史到 <run-dir>/eval_history.jsonl，并写最新 report。

用法：
  ~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/stop_loss_check.py \
    --run-dir ~/Downloads/gdv3-rl-run --pairs 300 --seed 20261225
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--head", default=None)
    parser.add_argument("--eval-script", default=None)
    parser.add_argument("--descriptors", default=None)
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--min-episodes", type=int, default=3_000_000)
    parser.add_argument("--tag", default="eval")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    state = read_json(run_dir / "loop_state.json") or {}
    episodes_done = int(state.get("episodes_done", 0))
    head = Path(args.head or state.get("head_path") or (REPO_ROOT / "scripts/ai_danzero/out/head_init.bin")).resolve()
    eval_script = Path(
        args.eval_script or (REPO_ROOT / "scripts" / "ai_danzero" / "out" / "eval.mjs")
    ).resolve()
    descriptors = Path(
        args.descriptors
        or (REPO_ROOT / "scripts" / "ai_danzero" / "out" / "episodeDescriptors.json")
    ).resolve()
    node_bin = shutil.which("node")
    if node_bin is None:
        raise SystemExit("stop_loss_check: 找不到 node")
    if not eval_script.exists():
        raise SystemExit(f"stop_loss_check: eval bundle 不存在：{eval_script}")
    if not head.exists():
        raise SystemExit(f"stop_loss_check: head 不存在：{head}")

    eval_out = run_dir / f"eval_ep{episodes_done}.json"
    cmd = [
        node_bin,
        str(eval_script),
        "--head", str(head),
        "--descriptors", str(descriptors),
        "--pairs", str(args.pairs),
        "--seed", str(args.seed),
        "--out", str(eval_out),
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"stop_loss_check: eval 失败 rc={proc.returncode}")
    summary = read_json(eval_out) or {}
    ci_low = float(summary.get("ciLow", float("nan")))
    ci_high = float(summary.get("ciHigh", float("nan")))
    mean = float(summary.get("meanEquityDelta", float("nan")))

    if episodes_done < args.min_episodes:
        status = "not_due"
    elif ci_low <= 0.0:
        status = "stop_loss"
    else:
        status = "pass"

    report = {
        "status": status,
        "tag": args.tag,
        "time": started,
        "episodes_done": episodes_done,
        "min_episodes": args.min_episodes,
        "head": str(head),
        "pairs": summary.get("pairs"),
        "games": summary.get("games"),
        "mean_equity_delta": mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std": summary.get("std"),
        "head_divergence_rate": summary.get("headDivergenceRate"),
        "eval_summary_file": str(eval_out),
    }
    atomic_write_json(run_dir / "eval_report.json", report)
    with open(run_dir / "eval_history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(report, ensure_ascii=False) + "\n")
    if status == "stop_loss":
        atomic_write_json(run_dir / "stop_loss_report.json", report)
        (run_dir / "stop_loss.flag").write_text(json.dumps(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
