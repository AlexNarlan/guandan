"""与 rlcard-guandan-main 内置智能体做真实对局测试。

用 rlcard-guandan-main 的真实环境（双副牌/进贡/升级/过 A）作为对局平台：
- 我方：我们的 TS/WASM 智能体（经 rlcardBridgeCli.ts 常驻 Node 进程桥接，
  可用 DanZeroSearch（新大师：balanced/tactical）或纯 DanZero 基线）；
- 对手：rlcard-guandan 内置 random / base1..base8 / danzero / perfectdan。

用法（需先打包 bridge，见文件末尾 build 提示）：
  PYTHONPATH=~/Downloads/rlcard-guandan-main ~/.venvs/gdv3-rl/bin/python \
      scripts/ai_danzero/rlcard_bench.py \
      --ours search --tier balanced --opponent base7 --pairs 8 --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RLCARD_REPO = Path(os.environ.get('RLCARD_REPO', str(Path.home() / 'Downloads' / 'rlcard-guandan-main')))
if str(RLCARD_REPO) not in sys.path:
    sys.path.insert(0, str(RLCARD_REPO))

import guandan_rlcard  # noqa: E402
from guandan_rlcard.agents import GuandanAgent  # noqa: E402
from guandan_rlcard.baselines import get_agent_class  # noqa: E402

DEFAULT_BRIDGE = REPO / 'scripts' / 'ai_danzero' / 'out' / 'rlcardBridge.mjs'
DEFAULT_PERFECTDAN = (
    RLCARD_REPO / 'guandan_rlcard' / 'baselines' / 'perfectdan' / 'weights' / 'perfectdan' / 'models_v0.pt'
)


class BridgeAgent(GuandanAgent):
    """把 rlcard 状态经 stdin/stdout 发给常驻 Node 桥，由我们的 TS/WASM 智能体决策。"""

    def __init__(self, player_id, np_random, bridge: Path, mode: str, tier: str, equity: bool, cwd: Path):
        super().__init__(player_id, np_random)
        self.use_raw = True
        cmd = ['node', str(bridge), '--mode', mode, '--tier', tier, '--equity', '1' if equity else '0']
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(cwd),
        )
        self.steps = 0
        self._call({'cmd': 'reset'})

    def _call(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ''
            raise RuntimeError(f'rlcard bridge 进程退出: {err[-2000:]}')
        resp = json.loads(line)
        if 'error' in resp:
            raise RuntimeError(f'rlcard bridge 错误: {resp["error"][-2000:]}')
        return resp

    def reset(self, result=None):
        super().reset()
        self._call({'cmd': 'reset'})

    def step(self, state):
        # rlcard 已出完/无动作的协议：返回 []（不触发桥；避免把空动作当决策）
        if not state.get('actions') or not state.get('current_hand'):
            return []
        keys = (
            'self',
            'current_hand',
            'actions',
            'trace',
            'num_cards_left',
            'greaterPos',
            'greaterAction',
            'rank_list',
            'play_team',
            'rank_card',
            'finished_players',
        )
        payload = {k: state.get(k) for k in keys}
        payload['player_id'] = self.player_id
        resp = self._call({'cmd': 'decide', 'state': payload})
        self.steps += 1
        return state['actions'][int(resp['idx'])]

    def eval_step(self, state):
        return self.step(state)

    def close(self):
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({'cmd': 'quit'}) + '\n')
                self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def patch_perfectdan_torch():
    """PyTorch 2.16 macOS 上 LSTM 在 torch.no_grad() 内会报 'could not create a primitive'；
    在模型 forward 内重新开启 grad 作为评估期绕过（仅影响评估，不反向传播）。"""
    import torch
    from guandan_rlcard.baselines.perfectdan.models import GuandanLSTMPolicyNetwork, GuandanValueNetwork

    for cls in (GuandanLSTMPolicyNetwork, GuandanValueNetwork):
        if getattr(cls, '_grad_patched', False):
            continue
        orig = cls.forward

        def make(orig_fwd):
            def forward(self, *a, **kw):
                with torch.enable_grad():
                    return orig_fwd(self, *a, **kw)

            return forward

        cls.forward = make(orig)  # type: ignore[assignment]
        cls._grad_patched = True  # type: ignore[attr-defined]


def build_opponent_agents(name: str, seed: int, perfectdan_model: Path):
    """返回按座位 0..3 的 4 个对手智能体实例（复用，每局前 reset）。"""
    from gui.backend.agents import _build_ai_agent

    if name == 'perfectdan':
        patch_perfectdan_torch()

    os.environ.setdefault('GUANDAN_PERFECTDAN_MODEL', str(perfectdan_model))
    rng_base = seed + 101
    agents = []
    for seat in range(4):
        rng = np.random.RandomState(rng_base + seat)
        if name in ('perfectdan', 'danzero_plus', 'dmc'):
            agents.append(_build_ai_agent(name, seat, rng))
        else:
            cls = get_agent_class(name)
            agents.append(cls(seat, rng))
    return agents


def reset_agents(agents):
    for a in agents:
        if hasattr(a, 'reset'):
            try:
                a.reset()
            except TypeError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ours', default='search', choices=['search', 'quick', 'danzero', 'hard'])
    parser.add_argument('--tier', default='balanced', choices=['speed', 'balanced', 'deep'])
    parser.add_argument('--equity', action='store_true', help='新大师 rollout 启用整场权益表')
    parser.add_argument('--opponent', default='base7')
    parser.add_argument('--pairs', type=int, default=8, help='对数：每对同一 seed 下一局我方坐 0/2，另一局坐 1/3')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bridge', default=str(DEFAULT_BRIDGE))
    parser.add_argument('--perfectdan-model', default=str(DEFAULT_PERFECTDAN))
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    bridge = Path(args.bridge)
    if not bridge.exists():
        raise SystemExit(f'缺少 bridge 文件 {bridge}；先打包：见文件末尾说明')
    print(
        f'[bench] ours={args.ours} tier={args.tier} equity={args.equity} opponent={args.opponent} '
        f'pairs={args.pairs} seed={args.seed}',
        flush=True,
    )

    t0 = time.time()
    bridges = [
        BridgeAgent(seat, np.random.RandomState(args.seed + 11 + seat), bridge, args.ours, args.tier, args.equity, REPO)
        for seat in range(4)
    ]
    print(f'[bench] bridge ready in {time.time() - t0:.1f}s', flush=True)
    t_load = time.time()
    opps = build_opponent_agents(args.opponent, args.seed, Path(args.perfectdan_model))
    print(f'[bench] opponent {args.opponent} ready in {time.time() - t_load:.1f}s', flush=True)

    pair_values: list[float] = []
    our_episode_wins = 0
    our_deals = 0
    total_deals = 0
    episode_times: list[float] = []
    try:
        for pair in range(args.pairs):
            seed = args.seed + pair
            pair_wins = []
            for side in (0, 1):
                ours_team = side  # side=0 → 我方占 0/2（team0）；side=1 → 占 1/3（team1）
                ours_seats = (0, 2) if side == 0 else (1, 3)
                agents = [
                    bridges[s] if s in ours_seats else opps[s]
                    for s in range(4)
                ]
                for a in agents:
                    reset_agents([a])
                env = guandan_rlcard.make({'seed': seed})
                env.set_agents(agents)
                te = time.time()
                env.run()
                dt = time.time() - te
                episode_times.append(dt)
                winner = int(env.game.winner_team)
                win = 1 if winner == ours_team else 0
                deals = int(env.game.gwin[0] + env.game.gwin[1])
                our_episode_wins += win
                our_deals += int(env.game.gwin[ours_team])
                total_deals += deals
                pair_wins.append(win)
                print(
                    f'[bench] pair={pair} side={side} seed={seed} winner=team{winner} '
                    f'gwin={env.game.gwin} deals={deals} win={win} t={dt:.1f}s',
                    flush=True,
                )
            pair_values.append(sum(pair_wins) / 2)

    finally:
        for a in bridges:
            a.close()

    n_pairs = len(pair_values)
    games = n_pairs * 2
    mean_pair = statistics.mean(pair_values) if pair_values else 0.0
    sd = statistics.stdev(pair_values) if n_pairs > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n_pairs) if n_pairs > 0 else 0.0
    summary = {
        'ours': args.ours,
        'tier': args.tier,
        'equity': args.equity,
        'opponent': args.opponent,
        'pairs': n_pairs,
        'games': games,
        'pair_values': pair_values,
        'our_episode_wins': our_episode_wins,
        'our_episode_win_rate': our_episode_wins / games if games else 0.0,
        'pair_mean_win_rate': mean_pair,
        'pair_ci_low': max(0.0, mean_pair - half),
        'pair_ci_high': min(1.0, mean_pair + half),
        'our_deal_wins': our_deals,
        'total_deals': total_deals,
        'our_deal_win_rate': our_deals / total_deals if total_deals else 0.0,
        'avg_deals_per_episode': total_deals / games if games else 0.0,
        'avg_episode_seconds': statistics.mean(episode_times) if episode_times else 0.0,
        'total_seconds': time.time() - t0,
    }
    print(
        f"[bench] SUMMARY ours={args.ours}({args.tier}) vs {args.opponent}: "
        f"episode_win={summary['our_episode_wins']}/{games} ({summary['our_episode_win_rate'] * 100:.1f}%) "
        f"pair_mean={summary['pair_mean_win_rate'] * 100:.1f}% CI[{summary['pair_ci_low'] * 100:.1f},{summary['pair_ci_high'] * 100:.1f}] "
        f"deal_win={summary['our_deal_wins']}/{total_deals} ({summary['our_deal_win_rate'] * 100:.1f}%) "
        f"deals/ep={summary['avg_deals_per_episode']:.1f} avg_ep_s={summary['avg_episode_seconds']:.1f}",
        flush=True,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
