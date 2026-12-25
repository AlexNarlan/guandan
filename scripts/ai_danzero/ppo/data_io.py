"""PPOD v1 样本二进制解析（与 actorCore.ts 的 encodeSamples 严格一致）。"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"PPOD"
VERSION = 1
DECISION_BYTES = 804
EPISODE_HEADER_BYTES = 8
EPISODE_FOOTER_BYTES = 8

DECISION_DTYPE = np.dtype(
    {
        "names": ["q", "logprob", "chosen", "seat", "state", "a1", "a2", "perfect"],
        "formats": [
            ("<f4", (2,)),
            "<f4",
            "u1",
            "u1",
            ("i1", (513,)),
            ("u1", (54,)),
            ("u1", (54,)),
            ("u1", (162,)),
        ],
        "offsets": [0, 8, 16, 17, 20, 533, 587, 641],
        "itemsize": DECISION_BYTES,
    }
)


@dataclass
class SampleBatch:
    episode_index: np.ndarray  # (N,)
    state: np.ndarray  # (N,513) float32
    a1: np.ndarray  # (N,54) float32
    a2: np.ndarray  # (N,54) float32
    q: np.ndarray  # (N,2) float32
    chosen: np.ndarray  # (N,) int64
    logprob_old: np.ndarray  # (N,) float32
    perfect: np.ndarray  # (N,162) float32
    return_: np.ndarray  # (N,) float32（γ=1：整局权益增量，按行动方所在队伍视角）
    reward_ns: np.ndarray  # (E,) float32（每局北南队奖励，便于统计）
    winner_is_ns: np.ndarray  # (E,) uint8
    upgrade: np.ndarray  # (E,) uint8

    @property
    def n_decisions(self) -> int:
        return int(self.state.shape[0])

    @property
    def n_episodes(self) -> int:
        return int(self.reward_ns.shape[0])


def parse_sample_file(path: str | Path) -> SampleBatch:
    buf = Path(path).read_bytes()
    if len(buf) < 8 or buf[:4] != MAGIC:
        raise ValueError(f"{path}: 非法样本文件（缺少 PPOD magic）")
    version = struct.unpack_from("<I", buf, 4)[0]
    if version != VERSION:
        raise ValueError(f"{path}: 不支持的样本版本 {version}")
    off = 8
    chunks: list[np.ndarray] = []
    ep_indices: list[np.ndarray] = []
    reward_ns: list[float] = []
    winner: list[int] = []
    upgrade: list[int] = []
    n = len(buf)
    while off < n:
        ep_idx, n_dec = struct.unpack_from("<iI", buf, off)
        off += EPISODE_HEADER_BYTES
        end = off + n_dec * DECISION_BYTES
        if end + EPISODE_FOOTER_BYTES > n:
            raise ValueError(f"{path}: 文件被截断（episode {ep_idx}）")
        dec = np.frombuffer(buf, dtype=DECISION_DTYPE, count=n_dec, offset=off)
        chunks.append(dec)
        ep_indices.append(np.full(n_dec, ep_idx, dtype=np.int64))
        off = end
        r_ns, w_ns, up = struct.unpack_from("<fBB", buf, off)
        off += EPISODE_FOOTER_BYTES
        reward_ns.append(r_ns)
        winner.append(w_ns)
        upgrade.append(up)
    if off != n:
        raise ValueError(f"{path}: 尾部有未解析字节")
    if not chunks:
        raise ValueError(f"{path}: 空样本文件")
    all_dec = np.concatenate(chunks)
    ep_index = np.concatenate(ep_indices)
    seat = all_dec["seat"].astype(np.int64)
    # 逐局把 rewardNS 广播到该局每个决策，并按行动座位转到「行动方队伍」视角
    reward_ns_arr = np.asarray(reward_ns, dtype=np.float32)
    # 建立 episode_index -> rewardNS 映射（episodeIndex 单调但可能偏移）
    mapping = {int(i): float(r) for i, r in zip(range(len(reward_ns)), reward_ns)}
    # 由于 ep_indices 是原 episodeIndex，需按出现顺序映射：用一个顺序查找
    unique_eps, first_idx = np.unique(ep_index, return_index=True)
    order = np.argsort(first_idx)
    unique_eps_in_order = unique_eps[order]
    ep_to_reward = {int(e): float(reward_ns[i]) for i, e in enumerate(unique_eps_in_order)}
    per_decision_reward = np.asarray(
        [ep_to_reward[int(e)] for e in ep_index], dtype=np.float32
    )
    team_sign = np.where(seat % 2 == 0, 1.0, -1.0).astype(np.float32)
    return_ = per_decision_reward * team_sign
    return SampleBatch(
        episode_index=ep_index,
        state=all_dec["state"].astype(np.float32),
        a1=all_dec["a1"].astype(np.float32),
        a2=all_dec["a2"].astype(np.float32),
        q=all_dec["q"].astype(np.float32),
        chosen=all_dec["chosen"].astype(np.int64),
        logprob_old=all_dec["logprob"].astype(np.float32),
        perfect=all_dec["perfect"].astype(np.float32),
        return_=return_,
        reward_ns=reward_ns_arr,
        winner_is_ns=np.asarray(winner, dtype=np.uint8),
        upgrade=np.asarray(upgrade, dtype=np.uint8),
    )


def merge_batches(batches: list[SampleBatch]) -> SampleBatch:
    return SampleBatch(
        episode_index=np.concatenate([b.episode_index for b in batches]),
        state=np.concatenate([b.state for b in batches]),
        a1=np.concatenate([b.a1 for b in batches]),
        a2=np.concatenate([b.a2 for b in batches]),
        q=np.concatenate([b.q for b in batches]),
        chosen=np.concatenate([b.chosen for b in batches]),
        logprob_old=np.concatenate([b.logprob_old for b in batches]),
        perfect=np.concatenate([b.perfect for b in batches]),
        return_=np.concatenate([b.return_ for b in batches]),
        reward_ns=np.concatenate([b.reward_ns for b in batches]),
        winner_is_ns=np.concatenate([b.winner_is_ns for b in batches]),
        upgrade=np.concatenate([b.upgrade for b in batches]),
    )


def summarize_batch(batch: SampleBatch) -> dict:
    return {
        "episodes": batch.n_episodes,
        "decisions": batch.n_decisions,
        "mean_reward_ns": float(batch.reward_ns.mean()),
        "std_reward_ns": float(batch.reward_ns.std()),
        "ns_win_rate": float(batch.winner_is_ns.mean()),
        "mean_return": float(batch.return_.mean()),
        "mean_logprob_old": float(batch.logprob_old.mean()),
    }
