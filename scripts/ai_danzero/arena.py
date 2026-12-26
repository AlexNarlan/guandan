#!/usr/bin/env python3
"""通用跨引擎对局竞技场（rlcard 环境 + gd-agent-v1 外部智能体协议）。

支持任意组合的两个“选手”，在 rlcard-guandan-main 真实环境（双副牌 / 进贡 / 升级 / 过 A）中对局：
- `ours:<mode>`：我方 TS/WASM 智能体（经 gd-agent-v1 协议；mode = hard | danzero | search | quick）；
  可带查询参数：`ours:search?tier=balanced&equity=1`、`ours:hard?tuned=...`；
- `rlcard:<name>`：rlcard 内置智能体（random / base1..base8 / danzero / perfectdan / danzero_plus / dmc）；
- `ext:<command>`：任意实现 gd-agent-v1 的外部智能体进程（按 shell 词法拆分成 argv，每个座位一个进程）。

用法（400 局 = 200 对，每对同 seed 交换座位各打一局；8 路并行）：
  PYTHONPATH=~/Downloads/rlcard-guandan-main ~/.venvs/gdv3-rl/bin/python \
      scripts/ai_danzero/arena.py \
      --agent-a ours:hard --agent-b rlcard:danzero \
      --games 400 --workers 8 --seed 4000 --out /tmp/hard_vs_danzero.json

断点续跑：同一 `--out` 与相同参数重跑时，各 worker 的 `.part<N>.json` 会自动跳过已完成的对局。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shlex
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
RLCARD_REPO = Path(os.environ.get('RLCARD_REPO', str(Path.home() / 'Downloads' / 'rlcard-guandan-main')))
if str(RLCARD_REPO) not in sys.path:
    sys.path.insert(0, str(RLCARD_REPO))

import numpy as np  # noqa: E402

import guandan_rlcard  # noqa: E402
from gd_agent_client import GdAgentClient  # noqa: E402
from rlcard_bench import (  # noqa: E402
    DEFAULT_PERFECTDAN,
    build_opponent_agents,
    reset_agents,
)
from rlcard_external import ExternalRlcardAgent  # noqa: E402

DEFAULT_EXTERNAL_AGENT = HERE / 'out' / 'externalAgent.mjs'
OUR_MODES = ('hard', 'danzero', 'search', 'quick')


def parse_spec(spec: str) -> dict:
    if spec.startswith('ours:'):
        body = spec[len('ours:'):]
        mode, _, query = body.partition('?')
        if mode not in OUR_MODES:
            raise SystemExit(f'未知我方模式: {mode}（可选 {"/".join(OUR_MODES)}）')
        params = {}
        if query:
            for item in query.split('&'):
                if not item:
                    continue
                key, _, value = item.partition('=')
                params[key] = value or '1'
        return {'kind': 'ours', 'mode': mode, 'params': params, 'raw': spec}
    if spec.startswith('rlcard:'):
        name = spec[len('rlcard:'):]
        if not name:
            raise SystemExit('rlcard: 后需要智能体名')
        return {'kind': 'rlcard', 'name': name, 'raw': spec}
    if spec.startswith('ext:'):
        cmd = shlex.split(spec[len('ext:'):])
        if not cmd:
            raise SystemExit('ext: 后需要外部智能体命令')
        return {'kind': 'ext', 'command': cmd, 'raw': spec}
    raise SystemExit(f'无法解析选手规格: {spec}（应形如 ours:hard / rlcard:danzero / ext:<cmd>）')


def build_external_command(parsed: dict) -> list[str]:
    if parsed['kind'] == 'ext':
        return list(parsed['command'])
    params = parsed.get('params', {})
    cmd = ['node', str(DEFAULT_EXTERNAL_AGENT), '--agent', parsed['mode']]
    if 'tier' in params:
        cmd += ['--tier', params['tier']]
    if params.get('equity', '0') in ('1', 'true', 'yes'):
        cmd += ['--equity']
    if 'weights' in params:
        cmd += ['--weights', params['weights']]
    if 'kernel' in params:
        cmd += ['--kernel', params['kernel']]
    if 'tuned' in params:
        cmd += ['--tuned-params', params['tuned']]
    if 'rolloutTotal' in params:
        cmd += ['--rollout-total', params['rolloutTotal']]
    elif 'rolloutTotalCards' in params:
        cmd += ['--rollout-total', params['rolloutTotalCards']]
    if 'fatalThreshold' in params:
        cmd += ['--fatal-threshold', params['fatalThreshold']]
    elif 'endgameFatalThreshold' in params:
        cmd += ['--fatal-threshold', params['endgameFatalThreshold']]
    return cmd


class SideAgents:
    """一个选手在四个绝对座位上的 rlcard 智能体（我方/外部进程按座位隔离）。"""

    def __init__(self, spec: str, seed: int, perfectdan_model: Path):
        self.spec = spec
        self.parsed = parse_spec(spec)
        self.clients: list[GdAgentClient] = []
        if self.parsed['kind'] == 'rlcard':
            self.agents = build_opponent_agents(self.parsed['name'], seed, perfectdan_model)
            return
        command = build_external_command(self.parsed)
        cwd = str(REPO)
        agents = []
        for seat in range(4):
            client = GdAgentClient(command, cwd=cwd)
            self.clients.append(client)
            agents.append(
                ExternalRlcardAgent(seat, np.random.RandomState(seed + 11 + seat), client)
            )
        self.agents = agents

    def reset(self) -> None:
        reset_agents(self.agents)

    def close(self) -> None:
        for client in self.clients:
            client.close()
        self.clients.clear()

    @property
    def rule_mismatches(self) -> int:
        return sum(len(getattr(a, 'rule_mismatches', [])) for a in self.agents)


def run_episode(
    a_side_agents: SideAgents,
    b_side_agents: SideAgents,
    seed: int,
    a_side: int,
) -> dict:
    """a_side=0：A 坐 0/2（team0）；a_side=1：A 坐 1/3（team1）。"""
    a_seats = (0, 2) if a_side == 0 else (1, 3)
    agents = [
        a_side_agents.agents[s] if s in a_seats else b_side_agents.agents[s]
        for s in range(4)
    ]
    for agent in agents:
        reset_agents([agent])
    env = guandan_rlcard.make({'seed': seed})
    env.set_agents(agents)
    t0 = time.time()
    env.run()
    dt = time.time() - t0
    winner = int(env.game.winner_team)
    gwin = [int(env.game.gwin[0]), int(env.game.gwin[1])]
    deals = gwin[0] + gwin[1]
    return {
        'seed': seed,
        'a_side': a_side,
        'winner_team': winner,
        'gwin': gwin,
        'a_win': 1 if winner == a_side else 0,
        'a_deal_wins': gwin[a_side],
        'deals': deals,
        'seconds': dt,
    }


def _worker(
    worker_id: int,
    spec_a: str,
    spec_b: str,
    pairs: list[tuple[int, int]],
    base_seed: int,
    perfectdan_model: str,
    part_path: str,
    total_pairs: int,
) -> dict:
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    part = Path(part_path)
    done: dict[tuple[int, int], dict] = {}
    if part.exists():
        try:
            saved = json.loads(part.read_text(encoding='utf-8'))
            done = {
                (int(item['pair_index']), int(item['a_side'])): item
                for item in saved.get('episodes', [])
            }
        except Exception:
            done = {}

    pending = [
        (idx, seed)
        for idx, seed in pairs
        if not ((idx, 0) in done and (idx, 1) in done)
    ]
    if not pending:
        return {'worker': worker_id, 'episodes': list(done.values())}

    a_agents = SideAgents(spec_a, base_seed, Path(perfectdan_model))
    b_agents = SideAgents(spec_b, base_seed, Path(perfectdan_model))
    episodes = dict(done)
    try:
        for pair_index, seed in pending:
            for side in (0, 1):
                try:
                    result = run_episode(a_agents, b_agents, seed, side)
                except Exception as error:
                    print(
                        f'[arena] worker={worker_id} pair={pair_index} side={side} seed={seed} '
                        f'ERROR {type(error).__name__}: {str(error)[:1500]}',
                        flush=True,
                    )
                    raise
                episode = {
                    'worker': worker_id,
                    'pair_index': pair_index,
                    'seed': seed,
                    **result,
                }
                episodes[(pair_index, side)] = episode
                print(
                    f"[arena] worker={worker_id} pair={pair_index + 1}/{total_pairs} side={side} "
                    f"seed={seed} a_win={result['a_win']} winner=team{result['winner_team']} "
                    f"gwin={result['gwin']} deals={result['deals']} t={result['seconds']:.1f}s",
                    flush=True,
                )
            part.write_text(
                json.dumps(
                    {
                        'worker': worker_id,
                        'episodes': sorted(
                            episodes.values(), key=lambda e: (e['pair_index'], e['a_side'])
                        ),
                    },
                    ensure_ascii=False,
                ),
                encoding='utf-8',
            )
    finally:
        a_agents.close()
        b_agents.close()
    return {'worker': worker_id, 'episodes': list(episodes.values())}


def summarize(args, episodes: list[dict], pairs_total: int, elapsed: float) -> dict:
    games_expected = pairs_total * 2
    by_pair: dict[int, list[dict]] = {}
    for ep in episodes:
        by_pair.setdefault(int(ep['pair_index']), []).append(ep)
    complete_pairs = [idx for idx in range(pairs_total) if len(by_pair.get(idx, [])) == 2]
    incomplete = [idx for idx in range(pairs_total) if idx not in complete_pairs]
    complete_eps = [
        ep for idx in complete_pairs for ep in sorted(by_pair[idx], key=lambda e: e['a_side'])
    ]
    pair_values = [sum(ep['a_win'] for ep in by_pair[idx]) / 2 for idx in complete_pairs]
    n_pairs = len(pair_values)
    games = len(complete_eps)
    wins = sum(int(ep['a_win']) for ep in complete_eps)
    deals_a = sum(int(ep['a_deal_wins']) for ep in complete_eps)
    total_deals = sum(int(ep['deals']) for ep in complete_eps)
    mean_pair = statistics.mean(pair_values) if pair_values else 0.0
    sd = statistics.stdev(pair_values) if n_pairs > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n_pairs) if n_pairs > 0 else 0.0
    side_stats = {}
    for side in (0, 1):
        side_eps = [ep for ep in complete_eps if int(ep['a_side']) == side]
        side_wins = sum(int(ep['a_win']) for ep in side_eps)
        side_stats[str(side)] = {
            'games': len(side_eps),
            'wins': side_wins,
            'win_rate': side_wins / len(side_eps) if side_eps else 0.0,
        }
    return {
        'agent_a': args.agent_a,
        'agent_b': args.agent_b,
        'seed': args.seed,
        'pairs_requested': pairs_total,
        'pairs_completed': n_pairs,
        'incomplete_pairs': incomplete,
        'games_requested': games_expected,
        'games': games,
        'wins_a': wins,
        'win_rate_a': wins / games if games else 0.0,
        'pair_values': pair_values,
        'pair_mean_win_rate': mean_pair,
        'pair_ci_low': max(0.0, mean_pair - half),
        'pair_ci_high': min(1.0, mean_pair + half),
        'deal_wins_a': deals_a,
        'total_deals': total_deals,
        'deal_win_rate_a': deals_a / total_deals if total_deals else 0.0,
        'avg_deals_per_episode': total_deals / games if games else 0.0,
        'avg_episode_seconds': (
            statistics.mean([float(ep['seconds']) for ep in complete_eps])
            if complete_eps
            else 0.0
        ),
        'side_stats': side_stats,
        'total_seconds': elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent-a', default='ours:search')
    parser.add_argument('--agent-b', default='rlcard:base7')
    parser.add_argument('--games', type=int, default=0, help='总局数（必须为偶数；与 --pairs 二选一）')
    parser.add_argument('--pairs', type=int, default=0, help='对数；每对同 seed 交换座位各打一局')
    parser.add_argument('--workers', type=int, default=1, help='并行 worker 数（每 worker 独立一套进程）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default='', help='结果 JSON；同 --out 重跑可断点续跑（.partN.json）')
    parser.add_argument('--perfectdan-model', default=str(DEFAULT_PERFECTDAN))
    args = parser.parse_args()

    if args.pairs and args.games:
        raise SystemExit('--games 与 --pairs 只能二选一')
    if args.pairs:
        pairs_total = args.pairs
    elif args.games:
        if args.games % 2 != 0:
            raise SystemExit('--games 必须为偶数（每对两局交换座位）')
        pairs_total = args.games // 2
    else:
        pairs_total = 4
    if pairs_total <= 0:
        raise SystemExit('对局数必须 > 0')
    workers = max(1, min(args.workers, pairs_total))
    parse_spec(args.agent_a)
    parse_spec(args.agent_b)

    out_path = Path(args.out).resolve() if args.out else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    part_prefix = out_path if out_path is not None else Path(f'/tmp/gd_arena_{os.getpid()}')
    all_pairs = [(idx, args.seed + idx) for idx in range(pairs_total)]
    chunks: list[list[tuple[int, int]]] = [[] for _ in range(workers)]
    for pos, item in enumerate(all_pairs):
        chunks[pos % workers].append(item)


    t0 = time.time()
    print(
        f'[arena] A={args.agent_a} B={args.agent_b} games={pairs_total * 2} '
        f'pairs={pairs_total} workers={workers} seed={args.seed}',
        flush=True,
    )
    worker_results: list[dict] = []
    if workers == 1:
        worker_results.append(
            _worker(
                0,
                args.agent_a,
                args.agent_b,
                chunks[0],
                args.seed,
                args.perfectdan_model,
                f'{part_prefix}.part0.json',
                pairs_total,
            )
        )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _worker,
                    worker_id,
                    args.agent_a,
                    args.agent_b,
                    chunks[worker_id],
                    args.seed,
                    args.perfectdan_model,
                    f'{part_prefix}.part{worker_id}.json',
                    pairs_total,
                )
                for worker_id in range(workers)
            ]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                worker_results.append(result)
                print(
                    f"[arena] worker={result['worker']} finished "
                    f"({len(result['episodes'])} episodes)",
                    flush=True,
                )

    episodes: list[dict] = []
    for result in worker_results:
        episodes.extend(result['episodes'])
    episodes.sort(key=lambda e: (int(e['pair_index']), int(e['a_side'])))
    elapsed = time.time() - t0
    summary = summarize(args, episodes, pairs_total, elapsed)
    print(
        f"[arena] SUMMARY A={args.agent_a} vs B={args.agent_b}: "
        f"episode_win={summary['wins_a']}/{summary['games']} "
        f"({summary['win_rate_a'] * 100:.1f}%) "
        f"pair_mean={summary['pair_mean_win_rate'] * 100:.1f}% "
        f"CI[{summary['pair_ci_low'] * 100:.1f},{summary['pair_ci_high'] * 100:.1f}] "
        f"deal_win={summary['deal_wins_a']}/{summary['total_deals']} "
        f"({summary['deal_win_rate_a'] * 100:.1f}%) "
        f"deals/ep={summary['avg_deals_per_episode']:.1f} "
        f"avg_ep_s={summary['avg_episode_seconds']:.1f} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    if summary['incomplete_pairs']:
        print(
            f"[arena] WARNING incomplete pairs: {summary['incomplete_pairs'][:20]}"
            + (' ...' if len(summary['incomplete_pairs']) > 20 else ''),
            flush=True,
        )
    if out_path is not None:
        payload = dict(summary)
        payload['episodes'] = episodes
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'[arena] wrote {out_path}', flush=True)
    return 0 if not summary['incomplete_pairs'] else 2


if __name__ == '__main__':
    raise SystemExit(main())

