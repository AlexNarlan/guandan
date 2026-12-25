"""真实 actor/learner 管线的中断-恢复演练（非合成数据）。

A：fresh 连续跑 3 iterations（每 iter 20 局，1 actor worker）→ 记录最终 head 文件 sha256；
B：fresh 启动 → 第 1 个 iteration 进行中发 SIGINT（应终止 actor/停止循环、不提交未完成 iteration）→
   `--resume` 继续跑完 → 最终 head 文件应与 A **逐字节一致**（actor/learner 均可复现）。

用法：~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/real_pipeline_drill.py
"""
from __future__ import annotations

import hashlib
import json
import os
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
    "--episodes-per-iteration", "12",
    "--total-episodes", "36",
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
    assert state_a["episodes_done"] == 36 and state_a["iteration"] == 3, state_a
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
    assert state_b["episodes_done"] == 36 and state_b["iteration"] == 3, state_b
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
        "head_equal_A": sha_a == sha_b,
    }

    # ---- C control/PAUSE 暂停→继续 ----
    dir_c = BASE / "C"
    proc = subprocess.Popen(
        [PY, LOOP, "--run-dir", str(dir_c), "--fresh", *COMMON, "--tag", "C"],
        cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        st = read_state(dir_c)
        if st is not None and int(st["iteration"]) >= 1:
            break
        time.sleep(0.05)
    control = dir_c / "control"
    control.mkdir(parents=True, exist_ok=True)
    (control / "PAUSE").write_text("pause", encoding="utf-8")
    paused_progress = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        prog_path = dir_c / "loop_progress.json"
        prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
        if prog.get("reason") == "paused":
            paused_progress = prog
            break
        time.sleep(0.05)
    assert paused_progress is not None, "未进入 paused 状态"
    ep_paused_1 = int(paused_progress["episodes_done"])
    time.sleep(0.5)
    prog2 = json.loads((dir_c / "loop_progress.json").read_text())
    ep_paused_2 = int(prog2["episodes_done"])
    alive_during_pause = proc.poll() is None
    (control / "PAUSE").unlink(missing_ok=True)
    proc.wait(timeout=120)
    state_c = read_state(dir_c)
    sha_c = sha_file(Path(state_c["head_path"]))
    results["C_pause_resume"] = {
        "paused_episodes": ep_paused_1,
        "episodes_after_0.5s": ep_paused_2,
        "alive": alive_during_pause,
        "final_episodes": state_c["episodes_done"],
        "head_equal_A": sha_c == sha_a,
    }

    # ---- D kill -9 崩溃恢复（杀整个进程组，含 actor 子进程）----
    dir_d = BASE / "D"
    proc = subprocess.Popen(
        [PY, LOOP, "--run-dir", str(dir_d), "--fresh", *COMMON, "--tag", "D"],
        cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        st = read_state(dir_d)
        if st is not None and int(st["iteration"]) >= 1:
            time.sleep(0.3)
            break
        time.sleep(0.05)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)
    st_d_before = read_state(dir_d)
    rc_resume_d = subprocess.run(
        [PY, LOOP, "--run-dir", str(dir_d), *COMMON, "--tag", "D-resume"], cwd=str(REPO)
    ).returncode
    state_d = read_state(dir_d)
    sha_d = sha_file(Path(state_d["head_path"]))
    results["D_kill9_resume"] = {
        "iteration_before_kill": st_d_before["iteration"] if st_d_before else None,
        "episodes_before_resume": st_d_before["episodes_done"] if st_d_before else None,
        "resume_rc": rc_resume_d,
        "final_episodes": state_d["episodes_done"],
        "head_equal_A": sha_d == sha_a,
    }

    # ---- E --max-minutes 有界/定时运行 → 第二次启动续跑 ----
    dir_e = BASE / "E"
    subprocess.run(
        [PY, LOOP, "--run-dir", str(dir_e), "--fresh", *COMMON, "--max-minutes", "0.01", "--tag", "E1"],
        cwd=str(REPO),
    )
    prog_e = json.loads((dir_e / "loop_progress.json").read_text())
    st_e1 = read_state(dir_e)
    subprocess.run([PY, LOOP, "--run-dir", str(dir_e), *COMMON, "--tag", "E2"], cwd=str(REPO))
    state_e = read_state(dir_e)
    sha_e = sha_file(Path(state_e["head_path"]))
    results["E_bounded_schedule"] = {
        "first_run_reason": prog_e.get("reason"),
        "first_run_episodes": st_e1["episodes_done"] if st_e1 else None,
        "final_episodes": state_e["episodes_done"],
        "head_equal_A": sha_e == sha_a,
    }

    # ---- F stop_loss.flag：拒绝继续；--force 才继续 ----
    dir_f = BASE / "F"
    dir_f.mkdir(parents=True, exist_ok=True)
    (dir_f / "stop_loss.flag").write_text("{}", encoding="utf-8")
    subprocess.run([PY, LOOP, "--run-dir", str(dir_f), *COMMON, "--tag", "F"], cwd=str(REPO))
    prog_f = json.loads((dir_f / "loop_progress.json").read_text())
    st_f1 = read_state(dir_f)
    subprocess.run(
        [PY, LOOP, "--run-dir", str(dir_f), *COMMON, "--force", "--tag", "F-force"], cwd=str(REPO)
    )
    state_f = read_state(dir_f)
    sha_f = sha_file(Path(state_f["head_path"]))
    results["F_stop_loss"] = {
        "blocked_reason": prog_f.get("reason"),
        "blocked_episodes": st_f1["episodes_done"] if st_f1 else 0,
        "final_episodes": state_f["episodes_done"],
        "head_equal_A": sha_f == sha_a,
    }

    ok = (
        results["B_sigint_resume"]["head_equal_A"]
        and results["C_pause_resume"]["head_equal_A"]
        and results["C_pause_resume"]["alive"]
        and results["C_pause_resume"]["paused_episodes"] == results["C_pause_resume"]["episodes_after_0.5s"]
        and results["D_kill9_resume"]["head_equal_A"]
        and results["E_bounded_schedule"]["head_equal_A"]
        and results["E_bounded_schedule"]["first_run_reason"] == "time_budget"
        and results["E_bounded_schedule"]["first_run_episodes"] < 36
        and results["F_stop_loss"]["blocked_reason"] == "stop_loss"
        and results["F_stop_loss"]["blocked_episodes"] == 0
        and results["F_stop_loss"]["head_equal_A"]
        and state_b["episodes_done"] == 36
        and state_c["episodes_done"] == 36
        and state_d["episodes_done"] == 36
        and state_e["episodes_done"] == 36
        and state_f["episodes_done"] == 36
        and sha_a == sha_b
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("REAL_PIPELINE_DRILL_PASSED" if ok else "REAL_PIPELINE_DRILL_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
