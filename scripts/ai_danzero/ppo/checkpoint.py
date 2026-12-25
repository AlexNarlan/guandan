"""原子 checkpoint 与训练目录/控制文件工具（暂停 / 停止 / 止损标记）。

设计目标（对应「可定时/可中断/可暂停/可恢复」验收）：
- checkpoint 采用 `写临时文件 → fsync → os.replace` 原子替换，kill -9 不会留下半截文件；
- 训练目录布局：
    run_dir/
      checkpoints/ckpt_<episode>.pt   （含 meta: episode、config、RNG 状态、优化器与模型 state_dict）
      progress.json                    （episode / reason / timestamp）
      control/PAUSE  control/STOP      （控制文件：出现即暂停 / 停止）
      stop_loss.flag  stop_loss_report.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

PROGRESS_FILE = "progress.json"
CONTROL_DIR = "control"
CHECKPOINT_DIR = "checkpoints"
STOP_LOSS_FLAG = "stop_loss.flag"
STOP_LOSS_REPORT = "stop_loss_report.json"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def list_checkpoints(run_dir: Path) -> list[Path]:
    ckpt_dir = run_dir / CHECKPOINT_DIR
    if not ckpt_dir.exists():
        return []
    files = [p for p in ckpt_dir.glob("ckpt_*.pt") if not p.name.endswith(".tmp")]
    # 文件名 ckpt_<episode>.pt；按 episode 排序（忽略损坏的临时文件）
    def episode_of(p: Path) -> int:
        try:
            return int(p.stem.split("_")[-1])
        except ValueError:
            return -1

    return sorted(files, key=episode_of)


def latest_checkpoint(run_dir: Path) -> Path | None:
    files = list_checkpoints(run_dir)
    return files[-1] if files else None


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def write_progress(run_dir: Path, episode: int, reason: str = "running") -> None:
    atomic_write_json(
        run_dir / PROGRESS_FILE,
        {"episode": episode, "reason": reason, "time": __import__("time").time()},
    )


def control_flag(run_dir: Path, name: str) -> bool:
    return (run_dir / CONTROL_DIR / name).exists()
