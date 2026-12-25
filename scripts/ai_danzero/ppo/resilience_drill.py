"""可恢复/可暂停/可定时——训练基础设施演练（子进程实测）。

场景（全部以 scenario A 连续 120 episode 的最终权重为基准，要求逐张量完全一致）：
  A 连续跑；B Ctrl-C(SIGINT)+resume；C control/PAUSE 暂停→恢复；D kill -9 + resume；
  E --max-minutes 有界运行两次（模拟定时轮转）；F 止损触发→拒绝续跑→--force 续跑并追平。

用法：~/.venvs/gdv3-rl/bin/python scripts/ai_danzero/ppo/resilience_drill.py
退出码 0 表示全部通过。
"""
from __future__ import annotations

import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checkpoint import (  # noqa: E402
    PROGRESS_FILE,
    STOP_LOSS_FLAG,
    STOP_LOSS_REPORT,
    latest_checkpoint,
    load_checkpoint,
    read_json,
)

PYTHON = sys.executable
TRAIN = str(HERE / "train_drill.py")
ROOT = Path("/tmp/ppo_resilience_drill")


def start(run_dir: Path, extra_args: list[str]) -> subprocess.Popen:
    cmd = [PYTHON, TRAIN, "--run-dir", str(run_dir), *extra_args]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_progress(run_dir: Path, min_episode: int, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        progress = read_json(run_dir / PROGRESS_FILE)
        if progress and int(progress.get("episode", 0)) >= min_episode:
            return progress
        time.sleep(0.02)
    raise TimeoutError(f"等待 progress>={min_episode} 超时（{run_dir}）")


def finish(proc: subprocess.Popen, timeout: float = 60.0) -> tuple[int, str]:
    out, _ = proc.communicate(timeout=timeout)
    return proc.returncode, out


def final_state(run_dir: Path) -> tuple[int, dict[str, torch.Tensor]]:
    path = latest_checkpoint(run_dir)
    assert path is not None, f"{run_dir} 没有 checkpoint"
    ckpt = load_checkpoint(path)
    return int(ckpt["meta"]["episode"]), ckpt["state_dicts"]["head"]


def states_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    if set(a) != set(b):
        return False
    return all(a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)


def fresh(name: str) -> Path:
    d = ROOT / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def main() -> int:
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    base_args = ["--episodes", "120", "--checkpoint-every", "10"]

    # ---- A：连续 120 ----
    dir_a = fresh("A")
    proc = start(dir_a, base_args)
    rc, out = finish(proc)
    ep_a, state_a = final_state(dir_a)
    assert rc == 0 and ep_a == 120, (rc, ep_a, out)
    results["A_continuous"] = {"episode": ep_a, "ok": True}

    # ---- B：SIGINT 中断 + resume ----
    dir_b = fresh("B")
    proc = start(dir_b, [*base_args, "--episode-sleep-ms", "8"])
    wait_progress(dir_b, 35)
    proc.send_signal(signal.SIGINT)
    rc, out = finish(proc)
    progress = read_json(dir_b / PROGRESS_FILE) or {}
    ep_after_int = int(progress.get("episode", 0))
    assert rc == 0, f"SIGINT 退出码 {rc}: {out[-500:]}"
    assert ep_after_int < 120, f"SIGINT 后应未完成: {ep_after_int}"
    proc2 = start(dir_b, [*base_args, "--resume"])
    rc2, out2 = finish(proc2)
    ep_b, state_b = final_state(dir_b)
    ok_b = rc2 == 0 and ep_b == 120 and states_equal(state_a, state_b)
    results["B_sigint_resume"] = {
        "episode_after_sigint": ep_after_int,
        "final_episode": ep_b,
        "weights_equal_A": states_equal(state_a, state_b),
        "ok": ok_b,
    }

    # ---- C：control/PAUSE 暂停→继续 ----
    dir_c = fresh("C")
    proc = start(dir_c, [*base_args, "--episode-sleep-ms", "8"])
    wait_progress(dir_c, 25)
    control_dir = dir_c / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    (control_dir / "PAUSE").write_text("pause", encoding="utf-8")
    time.sleep(0.35)
    p1 = read_json(dir_c / PROGRESS_FILE) or {}
    ep_paused_1 = int(p1.get("episode", 0))
    time.sleep(0.5)
    p2 = read_json(dir_c / PROGRESS_FILE) or {}
    ep_paused_2 = int(p2.get("episode", 0))
    alive_during_pause = proc.poll() is None
    (control_dir / "PAUSE").unlink(missing_ok=True)
    rc, out = finish(proc)
    ep_c, state_c = final_state(dir_c)
    ok_c = (
        alive_during_pause
        and ep_paused_1 == ep_paused_2
        and rc == 0
        and ep_c == 120
        and states_equal(state_a, state_c)
    )
    results["C_pause_resume"] = {
        "paused_episode": ep_paused_1,
        "episode_after_0.5s": ep_paused_2,
        "alive": alive_during_pause,
        "weights_equal_A": states_equal(state_a, state_c),
        "ok": ok_c,
    }

    # ---- D：kill -9 崩溃恢复 ----
    dir_d = fresh("D")
    proc = start(dir_d, [*base_args, "--episode-sleep-ms", "8"])
    wait_progress(dir_d, 45)
    proc.kill()
    proc.wait(timeout=10)
    ckpt_before = int(load_checkpoint(latest_checkpoint(dir_d))["meta"]["episode"])
    proc2 = start(dir_d, [*base_args, "--resume"])
    rc2, out2 = finish(proc2)
    ep_d, state_d = final_state(dir_d)
    ok_d = rc2 == 0 and ep_d == 120 and states_equal(state_a, state_d)
    results["D_kill9_resume"] = {
        "checkpoint_before_kill": ckpt_before,
        "final_episode": ep_d,
        "weights_equal_A": states_equal(state_a, state_d),
        "ok": ok_d,
    }

    # ---- E：定时/有界运行 --max-minutes，两次启动 ----
    dir_e = fresh("E")
    proc = start(dir_e, [*base_args, "--episode-sleep-ms", "8", "--max-minutes", "0.006"])
    rc, out = finish(proc)
    prog_e = read_json(dir_e / PROGRESS_FILE) or {}
    ep_e1 = int(prog_e.get("episode", 0))
    reason_e1 = prog_e.get("reason")
    assert rc == 0 and ep_e1 < 120 and reason_e1 == "time_budget", (rc, ep_e1, reason_e1, out[-300:])
    proc2 = start(dir_e, [*base_args, "--resume"])
    rc2, out2 = finish(proc2)
    ep_e, state_e = final_state(dir_e)
    ok_e = rc2 == 0 and ep_e == 120 and states_equal(state_a, state_e)
    results["E_bounded_schedule"] = {
        "first_run_episode": ep_e1,
        "first_reason": reason_e1,
        "final_episode": ep_e,
        "weights_equal_A": states_equal(state_a, state_e),
        "ok": ok_e,
    }

    # ---- F：止损触发 → 拒绝续跑 → --force 追平 ----
    dir_f = fresh("F")
    proc = start(dir_f, ["--episodes", "120", "--checkpoint-every", "10", "--stop-loss-episode", "30"])
    rc, out = finish(proc)
    prog_f = read_json(dir_f / PROGRESS_FILE) or {}
    ep_f1 = int(prog_f.get("episode", 0))
    flag_exists = (dir_f / STOP_LOSS_FLAG).exists()
    report_exists = (dir_f / STOP_LOSS_REPORT).exists()
    assert rc == 0 and ep_f1 == 30 and flag_exists and report_exists, (rc, ep_f1, flag_exists, report_exists, out[-300:])
    proc2 = start(dir_f, [*base_args, "--resume"])
    rc2, out2 = finish(proc2)
    prog_f2 = read_json(dir_f / PROGRESS_FILE) or {}
    refused_reason = prog_f2.get("reason")
    refused_ep = int(prog_f2.get("episode", 0))
    proc3 = start(dir_f, [*base_args, "--resume", "--force"])
    rc3, out3 = finish(proc3)
    ep_f, state_f = final_state(dir_f)
    ok_f = (
        rc2 == 0
        and refused_reason == "stop_loss_refused"
        and refused_ep == 30
        and rc3 == 0
        and ep_f == 120
        and states_equal(state_a, state_f)
    )
    results["F_stop_loss"] = {
        "stop_episode": ep_f1,
        "refused_reason": refused_reason,
        "force_final_episode": ep_f,
        "weights_equal_A": states_equal(state_a, state_f),
        "ok": ok_f,
    }

    all_ok = all(v["ok"] for v in results.values())
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("\nRESILIENCE_DRILL_PASSED" if all_ok else "\nRESILIENCE_DRILL_FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
