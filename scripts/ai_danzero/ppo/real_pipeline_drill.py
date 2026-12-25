"""真实 actor/learner 管线的中断-恢复演练（非合成数据）。

A：fresh 连续跑 3 iterations（每 iter 20 局，1 actor worker）→ 记录最终 head 文件 sha256；
B：fresh 启动 → 第 1 个 iteration 进行中发 SIGINT（应终止 actor/停止循环、不提交未完成 iteration）→
   `--resume` 继续跑完 → 最终 head 文件应与 A **逐字节一致**（actor/learner 均可复现）。

用法：~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/real_pipeline_drill.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LOOP = str(HERE / "ppo_loop.py")
PY = sys.executable
BASE = Path("/tmp/ppo_real_drill")
COMMON = [
    "--episodes-per-iteration", "20",
    "--total-episodes", "60",
    "--epochs", "1",
    "--batch-size", "512",
    "--actor-workers", "1",
]


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_state(run_dir: Path) -> dict | None:
    p = run_dir / "loop_state.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def main() -> int:
    if BASE.exists():
        shutil.rmtree(BASE)
    BASE.mkdir(parents=True)
    results: dict = {}

    # ---- A 连续 ----
    dir_a = BASE / "A"
    rc = subprocess.run([PY, LOOP, "--run-dir", str(dir_a), "--fresh", *COMMON, "--tag", "A"], cwd=str(REPO)).returncode
    assert rc == 0, f"A rc={rc}"
    state_a = read_state(dir_a)
    head_a = Path(state_a["head_path"])
    assert state_a["episodes_done"] == 60 and state_a["iteration"] == 3, state_a
    sha_a = sha_file(head_a)
    results["A_continuous"] = {"episodes": state_a["episodes_done"], "head_sha256": sha_a}

    # ---- B SIGINT + resume ----
    dir_b = BASE / "B"
    proc = subprocess.Popen(
        [PY, LOOP, "--run-dir", str(dir_b), "--fresh", *COMMON, "--tag", "B"],
        cwd=str(REPO),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 60
    interrupted = False
    while time.monotonic() < deadline:
        st = read_state(dir_b)
        if st is not None and int(st["iteration"]) >= 1:
            # iteration 1 正在跑（actor 子进程阶段），发 SIGINT
            time.sleep(0.4)
            proc.send_signal(signal.SIGINT)
            interrupted = True
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    proc.wait(timeout=60)
    assert interrupted, "未能在 iteration1 期间中断"
    st_after = read_state(dir_b)
    assert st_after is not None and 1 <= int(st_after["iteration"]) < 3, st_after
    # ---- resume ----
    rc2 = subprocess.run(
        [PY, LOOP, "--run-dir", str(dir_b), *COMMON, "--tag", "B-resume"], cwd=str(REPO)
    ).returncode
    assert rc2 == 0, f"B resume rc={rc2}"
    state_b = read_state(dir_b)
    head_b = Path(state_b["head_path"])
    assert state_b["episodes_done"] == 60 and state_b["iteration"] == 3, state_b
    sha_b = sha_file(head_b)
    log_lines = [
        json.loads(line)
        for line in (dir_b / "loop_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    results["B_sigint_resume"] = {
        "iteration_before_resume": st_after["iteration"],
        "episodes_before_resume": st_after["episodes_done"],
        "final_episodes": state_b["episodes_done"],
        "log_entries": len(log_lines),
        "head_sha256": sha_b,
        "head_equal_A": sha_a == sha_b,
    }
    ok = sha_a == sha_b and state_b["episodes_done"] == 60
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("REAL_PIPELINE_DRILL_PASSED" if ok else "REAL_PIPELINE_DRILL_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
