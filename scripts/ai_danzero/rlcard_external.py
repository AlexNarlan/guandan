#!/usr/bin/env python3
"""把 rlcard-guandan-main 的玩家状态适配到通用对外协议（gd-agent-v1）。

一个 ExternalRlcardAgent 包装一个 gd-agent-v1 客户端（如我们的 externalAgent.mjs），
在 rlcard 环境里表现为原生的 GuandanAgent：
- step：把 rlcard state 翻译成 canonical state（只包含公开信息 + 自己手牌）；
- tribute_act / back_act：把 rlcard 的合法进/还贡选项发给对端智能体选择；
- reset：每局（每副牌）重建对端智能体。

牌面映射：rlcard `SB`（小王）→ canonical `JS`；`HR`（大王）→ canonical `JB`；
其余 `H/S/C/D + 2..9/T/J/Q/K/A` 完全一致。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RLCARD_REPO = Path(os.environ.get('RLCARD_REPO', str(Path.home() / 'Downloads' / 'rlcard-guandan-main')))
if str(RLCARD_REPO) not in sys.path:
    sys.path.insert(0, str(RLCARD_REPO))

import numpy as np  # noqa: E402

from guandan_rlcard.agents import GuandanAgent  # noqa: E402
from guandan_rlcard.constants import CARD_RANK  # noqa: E402
from guandan_rlcard.game.card_utils import card_to_str  # noqa: E402

from gd_agent_client import GdAgentClient  # noqa: E402

RL_TO_CANON_TYPE = {
    'Single': 'single',
    'Pair': 'pair',
    'Trips': 'triple',
    'ThreeWithTwo': 'fullHouse',
    'ThreePair': 'consecutivePairs',
    'TwoTrips': 'steelPlate',
    'Straight': 'straight',
    'StraightFlush': 'straightFlush',
    'Bomb': 'bomb',
}


def canon_card(card_str: str) -> str:
    if card_str == 'SB':
        return 'JS'
    if card_str == 'HR':
        return 'JB'
    return card_str


def canon_action_type(action: list[Any]) -> str:
    if action[0] == 'Bomb' and str(action[1]) == 'R':
        return 'jokerBomb'
    return RL_TO_CANON_TYPE.get(str(action[0]), str(action[0]))


def canon_action(action: list[Any]) -> tuple[str, list[str]]:
    return canon_action_type(action), [canon_card(c) for c in action[2]]


def level_char(index: int) -> str:
    return CARD_RANK[index] if 0 <= index < len(CARD_RANK) - 2 else 'A'


class ExternalRlcardAgent(GuandanAgent):
    """rlcard 玩家适配器：所有决策转发给 gd-agent-v1 外部智能体。"""

    def __init__(self, player_id: int, np_random: np.random.RandomState, client: GdAgentClient):
        super().__init__(player_id, np_random)
        self.use_raw = True
        self.client = client
        self.decisions = 0
        self.rule_mismatches: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # canonical state
    # ------------------------------------------------------------------

    def _canonical_state(self, state: dict[str, Any], pid: int) -> dict[str, Any]:
        rank_list = list(state.get('rank_list') or [0, 0])
        play_team = int(state.get('play_team', 0))
        levels = [level_char(int(rank_list[0])), level_char(int(rank_list[1]))]
        level = levels[play_team % 2] if len(levels) > 1 else levels[0]
        hand = [canon_card(c) for c in (state.get('current_hand') or [])]
        counts = [int(x) for x in (state.get('num_cards_left') or [len(hand)] * 4)]
        actions = list(state.get('actions') or [])
        can_pass = any(a and a[0] == 'PASS' for a in actions)

        greater_pos = int(state.get('greaterPos', -1))
        greater_action = state.get('greaterAction')
        last_play = None
        if (
            can_pass
            and greater_pos >= 0
            and greater_pos != pid
            and isinstance(greater_action, list)
            and len(greater_action) >= 3
            and greater_action[0] != 'PASS'
        ):
            ltype, lcards = canon_action(greater_action)
            last_play = {'seat': greater_pos, 'cards': lcards, 'type': ltype}

        legal = []
        for action in actions:
            if not action or len(action) < 3 or action[0] == 'PASS':
                continue
            atype, acards = canon_action(action)
            legal.append({'cards': acards, 'type': atype})

        trace = list(state.get('trace') or [])
        remaining = [27, 27, 27, 27]
        play_history = []
        had_play = False
        passes_since_play = 3
        for entry in trace:
            abs_seat = int(entry[0])
            action = entry[1]
            if not action or action[0] == 'PASS':
                passes_since_play += 1
                play_history.append({
                    'seat': abs_seat,
                    'cards': None,
                    'remaining': remaining[abs_seat],
                    'leading': False,
                })
                continue
            _, cards = canon_action(action)
            remaining[abs_seat] = max(0, remaining[abs_seat] - len(cards))
            leading = (not had_play) or passes_since_play >= 3
            play_history.append({
                'seat': abs_seat,
                'cards': cards,
                'remaining': remaining[abs_seat],
                'leading': leading,
            })
            had_play = True
            passes_since_play = 0

        finished = [int(x) for x in (state.get('finished_players') or [])]
        return {
            'seat': pid,
            'level': level,
            'teamLevels': levels,
            'hand': hand,
            'handCounts': counts,
            'lastPlay': last_play,
            'canPass': can_pass,
            'legal': legal,
            'finished': finished,
            'playHistory': play_history,
        }

    # ------------------------------------------------------------------
    # rlcard Agent / Player API
    # ------------------------------------------------------------------

    def step(self, state: dict[str, Any]) -> list[Any]:
        actions = list(state.get('actions') or [])
        if not actions or not state.get('current_hand'):
            return []
        pid = int(state.get('self', self.player_id))
        payload = self._canonical_state(state, pid)
        action = self.client.decide(payload)
        self.decisions += 1
        return self._map_action(action, actions, payload)

    def eval_step(self, state: dict[str, Any]) -> list[Any]:
        return self.step(state)

    def _map_action(self, action: Any, actions: list[Any], payload: dict[str, Any]) -> list[Any]:
        if action == 'pass' or (isinstance(action, dict) and action.get('pass')):
            for candidate in actions:
                if candidate and candidate[0] == 'PASS':
                    return candidate
            return ['PASS', 'PASS', 'PASS']
        if not isinstance(action, dict) or 'cards' not in action:
            raise RuntimeError(f'外部智能体返回非法动作: {action!r}')
        target_cards = tuple(sorted(action['cards']))
        target_type = action.get('type')
        for candidate in actions:
            if not candidate or candidate[0] == 'PASS' or len(candidate) < 3:
                continue
            ctype, ccards = canon_action(candidate)
            if tuple(sorted(ccards)) == target_cards and (
                target_type is None or ctype == target_type
            ):
                return candidate
        # 退化匹配：同牌面、类型判定不同（如兼容层的三带二 vs 炸弹）
        for candidate in actions:
            if not candidate or candidate[0] == 'PASS' or len(candidate) < 3:
                continue
            _, ccards = canon_action(candidate)
            if tuple(sorted(ccards)) == target_cards:
                return candidate
        detail = {
            'chosen': action,
            'actions': [canon_action(a) for a in actions if a and a[0] != 'PASS'],
            'hand': payload.get('hand'),
            'lastPlay': payload.get('lastPlay'),
        }
        self.rule_mismatches.append(detail)
        raise RuntimeError(
            'rlcard_external: 外部智能体返回的动作不在 rlcard 合法动作列表中: '
            + repr(detail)[:2000]
        )

    def reset(self, result: Any = None) -> None:
        super().reset()
        self.client.reset()

    # ------------------------------------------------------------------
    # Tribute / return
    # ------------------------------------------------------------------

    def _hand_texts(self) -> list[str]:
        return [canon_card(card_to_str(card)) for card in self.current_hand]

    def tribute_act(self, actions: list[Any], level_rank: str) -> list[Any]:
        if not actions:
            raise RuntimeError('rlcard_external: 没有合法进贡动作')
        options = [canon_card(a[2][0]) for a in actions]
        picked = self.client.tribute(self._hand_texts(), level_rank, options)
        for action in actions:
            if canon_card(action[2][0]) == picked:
                self.execute_tribute(action)
                return action
        raise RuntimeError(f'rlcard_external: 进贡返回 {picked} 不在合法集合 {options}')

    def back_act(self, actions: list[Any], level_rank: str, tribute_result: Any) -> list[Any]:
        if not actions:
            raise RuntimeError('rlcard_external: 没有合法还贡动作')
        options = [canon_card(a[2][0]) for a in actions]
        picked = self.client.return_card(self._hand_texts(), level_rank, options)
        for action in actions:
            if canon_card(action[2][0]) == picked:
                self.execute_back(action)
                return action
        raise RuntimeError(f'rlcard_external: 还贡返回 {picked} 不在合法集合 {options}')

