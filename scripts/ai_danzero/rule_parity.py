#!/usr/bin/env python3
"""跨引擎规则对齐审计：对比我方 TS 引擎与 rlcard-guandan-main 的合法动作 / 可还贡牌。

用法（先打包 ruleProbeCli → out/ruleProbe.mjs）：
  PYTHONPATH=~/Downloads/rlcard-guandan-main ~/.venvs/gdv3-rl/bin/python \
      scripts/ai_danzero/rule_parity.py --cases 200 --seed 1

输出：按牌型分类的 missing（仅 rlcard 生成）/ extra（仅我方生成）计数与样例；
全部一致时返回 0，否则返回 1。
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
RLCARD_REPO = Path(os.environ.get('RLCARD_REPO', str(Path.home() / 'Downloads' / 'rlcard-guandan-main')))
if str(RLCARD_REPO) not in sys.path:
    sys.path.insert(0, str(RLCARD_REPO))

from guandan_rlcard.constants import CARD_RANK_INDEX, SUITS  # noqa: E402
from guandan_rlcard.game.action_compare import get_gt_actions  # noqa: E402
from guandan_rlcard.game.card_utils import card_from_str, natural_card_cmp  # noqa: E402
from guandan_rlcard.game.judger import GuandanJudger  # noqa: E402
from guandan_rlcard.game.player import GuandanPlayer  # noqa: E402

DEFAULT_PROBE = REPO / 'scripts' / 'ai_danzero' / 'out' / 'ruleProbe.mjs'

RANK_CHARS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
RL_TYPE_TO_OURS = {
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


def build_deck():
    deck = []
    for _ in range(2):
        for suit in SUITS:
            for rank in RANK_CHARS:
                deck.append(suit + rank)
        deck.append('SB')
        deck.append('HR')
    return deck


def to_canonical(card_str: str) -> str:
    if card_str == 'SB':
        return 'JS'
    if card_str == 'HR':
        return 'JB'
    return card_str


def action_sig(action):
    kind = str(action[0])
    if kind == 'Bomb' and str(action[1]) == 'R':
        our = 'jokerBomb'
    else:
        our = RL_TYPE_TO_OURS.get(kind, kind)
    cards = tuple(sorted(to_canonical(c) for c in action[2]))
    return our, cards


class Probe:
    def __init__(self, script: Path):
        self.proc = subprocess.Popen(
            ['node', str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(REPO),
        )

    def call(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('probe exited: ' + (self.proc.stderr.read() if self.proc.stderr else ''))
        resp = json.loads(line)
        if not resp.get('ok', False):
            raise RuntimeError(resp.get('error', 'probe error'))
        return resp

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.write(json.dumps({'cmd': 'quit'}) + '\n')
                self.proc.stdin.flush()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def rl_hand(strs):
    return [card_from_str(s) for s in strs]


def rl_full_actions(strs, level_char):
    return GuandanJudger.playable_actions_from_hand(rl_hand(strs), CARD_RANK_INDEX[level_char])


def rl_filter_actions(strs, level_char, last_action):
    actions = rl_full_actions(strs, level_char)
    if last_action is None:
        return actions
    greater = SimpleNamespace(player_id=0, played_action=last_action)
    return [a for a in get_gt_actions(CARD_RANK_INDEX[level_char], greater, actions) if a[0] != 'PASS']


def pick_last_action(rng, deck, level_char):
    """从一个随机手牌里选出一手合法牌作为桌面 lastPlay。"""
    while True:
        sub = rng.sample(deck, rng.randint(5, 16))
        actions = rl_full_actions(sub, level_char)
        if actions:
            act = rng.choice(actions)
            if act[0] != 'PASS' and len(act[2]) <= 10:
                return act


def remove_cards(pool, cards):
    out = list(pool)
    for c in cards:
        out.remove(c)
    return out


def audit_legal(probe, cases, seed, full_hands):
    rng = random.Random(seed)
    deck = build_deck()
    mismatches = []
    stats = Counter()
    examples = defaultdict(list)

    for i in range(cases):
        level_char = rng.choice(RANK_CHARS)
        level = '10' if level_char == 'T' else level_char
        last_action = None
        if i % 2 == 1:
            last_action = pick_last_action(rng, deck, level_char)
            pool = remove_cards(deck, last_action[2])
            hand_size = 27 if (full_hands and i < 20) else rng.randint(8, 20)
            hand = rng.sample(pool, min(hand_size, len(pool)))
        else:
            hand_size = 27 if (full_hands and i < 20) else rng.randint(8, 20)
            hand = rng.sample(deck, hand_size)

        rl_actions = rl_filter_actions(hand, level_char, last_action)
        rl_set = {action_sig(a) for a in rl_actions}
        last_payload = None
        if last_action is not None:
            last_payload = {
                'cards': [to_canonical(c) for c in last_action[2]],
                'type': action_sig(last_action)[0],
            }
        resp = probe.call({
            'cmd': 'legal',
            'hand': [to_canonical(c) for c in hand],
            'level': level,
            'lastPlay': last_payload,
        })
        our_set = {(item['type'], tuple(item['cards'])) for item in resp['legal']}
        missing = rl_set - our_set
        extra = our_set - rl_set

        # missing 分两类：
        # - enumerable：我方 evaluateAll 接受但 HintEngine 未逐一枚举等价牌张组合（非规则差异，不阻塞对局）
        # - semantic：我方引擎判定非法 / 牌型不同（真正的规则差异，必须修复）
        semantic_missing = []
        enumeration_missing = []
        compat_missing = []
        for t, cards in sorted(missing):
            ev = probe.call({'cmd': 'evaluate', 'cards': list(cards), 'level': level})
            accepted_types = {h['type'] for h in ev['hands']}
            if t in accepted_types:
                enumeration_missing.append((t, cards))
                continue
            # 兼容层：rlcard 允许逢人配多解（如 888+两张逢人配同时声明三带二）；
            # 我方产品规则默认禁止炸弹降级，桥接按 keepNonBomb 兼容解析。
            compat_ev = probe.call(
                {'cmd': 'evaluate', 'cards': list(cards), 'level': level, 'compat': True}
            )
            if t in {h['type'] for h in compat_ev['hands']}:
                compat_missing.append((t, cards))
            else:
                semantic_missing.append((t, cards))

        if missing or extra:
            mismatches.append((i, level_char, hand, last_action, semantic_missing, sorted(extra)))
            for t, _ in semantic_missing:
                stats[f'semantic_missing:{t}'] += 1
            for t, _ in compat_missing:
                stats[f'compat_missing:{t}'] += 1
            for t, _ in enumeration_missing:
                stats[f'enum_missing:{t}'] += 1
            for t, cards in compat_missing[:1]:
                if len(examples[f'compat_missing:{t}']) < 2:
                    examples[f'compat_missing:{t}'].append(cards)
            for t, _ in extra:
                stats[f'extra:{t}'] += 1
            for t, cards in semantic_missing:
                if len(examples[f'semantic_missing:{t}']) < 3:
                    examples[f'semantic_missing:{t}'].append(cards)
            for t, cards in sorted(extra):
                if len(examples[f'extra:{t}']) < 3:
                    examples[f'extra:{t}'].append(cards)
            for t, cards in enumeration_missing[:1]:
                if len(examples[f'enum_missing:{t}']) < 2:
                    examples[f'enum_missing:{t}'].append(cards)
    semantic_mismatch_cases = [
        item for item in mismatches if item[4] or item[5]
    ]
    return mismatches, semantic_mismatch_cases, stats, examples


def audit_beats(probe):
    """跨引擎大小比较审计：炸弹档位边界（含 9/10 张炸 / 同花顺 / 天王炸）。"""
    cases = []
    # 构造炸弹链（以 7 为主，另混入 8/9/10 与天王炸、同花顺）
    bomb_cards = {
        '4@7': ['S7', 'C7', 'D7', 'H7'],
        '5@7': ['S7', 'C7', 'D7', 'H7', 'S7'],
        '5@8': ['S8', 'C8', 'D8', 'H8', 'S8'],
        '6@7': ['S7', 'C7', 'D7', 'H7', 'S7', 'C7'],
        '7@7': ['S7', 'C7', 'D7', 'H7', 'S7', 'C7', 'D7'],
        '8@7': ['S7', 'C7', 'D7', 'H7', 'S7', 'C7', 'D7', 'H7'],
        '9@7': ['S7', 'C7', 'D7', 'H7', 'S7', 'C7', 'D7', 'H7', 'H5'],
        '10@7': ['S7', 'C7', 'D7', 'H7', 'S7', 'C7', 'D7', 'H7', 'H5', 'H5'],
        '9@8': ['S8', 'C8', 'D8', 'H8', 'S8', 'C8', 'D8', 'H8', 'H5'],
    }
    for a, b in [('4@7', '5@7'), ('5@7', '6@7'), ('6@7', '7@7'), ('7@7', '8@7'),
                 ('8@7', '9@7'), ('9@7', '10@7'), ('9@7', '9@8'), ('10@7', '9@8')]:
        cases.append(('5', bomb_cards[a], bomb_cards[b], 'bomb', 'bomb'))
        cases.append(('5', bomb_cards[b], bomb_cards[a], 'bomb', 'bomb'))
    # 同花顺 vs 5 张炸 / 6 张炸；天王炸 vs 10 张炸
    cases.append(('5', ['S3', 'S4', 'S5', 'S6', 'S7'], bomb_cards['5@7'], 'straightFlush', 'bomb'))
    cases.append(('5', bomb_cards['5@7'], ['S3', 'S4', 'S5', 'S6', 'S7'], 'bomb', 'straightFlush'))
    cases.append(('5', ['S3', 'S4', 'S5', 'S6', 'S7'], bomb_cards['6@7'], 'straightFlush', 'bomb'))
    cases.append(('5', ['S3', 'S4', 'S5', 'S6', 'S7'], bomb_cards['6@7'], 'bomb', 'straightFlush'))
    cases.append(('5', ['JS', 'JS', 'JB', 'JB'], bomb_cards['10@7'], 'jokerBomb', 'bomb'))
    cases.append(('5', bomb_cards['10@7'], ['JS', 'JS', 'JB', 'JB'], 'bomb', 'jokerBomb'))
    cases.append(('5', ['JS', 'JS', 'JB', 'JB'], ['S3', 'S4', 'S5', 'S6', 'S7'], 'jokerBomb', 'straightFlush'))
    # rlcard 动作格式
    def rl_action(cards, kind):
        if kind == 'jokerBomb':
            return ['Bomb', 'R', ['SB', 'SB', 'HR', 'HR']]
        rl_kind = {v: k for k, v in RL_TYPE_TO_OURS.items()}[kind]
        key = cards[0][1] if len(cards) else '2'
        return [rl_kind, key, cards]
    for level, cand, prev, ctype, ptype in cases:
        level_char = 'A' if level == 'A' else level
        greater = SimpleNamespace(player_id=0, played_action=rl_action(prev, ptype))
        rl_beats = any(a[0] != 'PASS' for a in get_gt_actions(
            CARD_RANK_INDEX[level_char], greater, [rl_action(cand, ctype)]
        ))
        resp = probe.call({
            'cmd': 'beats', 'level': level,
            'candidate': {'cards': cand, 'type': ctype},
            'previous': {'cards': prev, 'type': ptype},
        })
        if bool(resp['beats']) != rl_beats:
            return [(level, cand, prev, ctype, ptype, rl_beats, resp['beats'])], len(cases)
    return [], len(cases)


def audit_tribute(probe, cases, seed):
    rng = random.Random(seed + 13)
    deck = build_deck()
    mismatches = []
    for i in range(cases):
        level_char = rng.choice(RANK_CHARS)
        level = '10' if level_char == 'T' else level_char
        hand = rng.sample(deck, rng.randint(4, 20))
        player = GuandanPlayer(0, None)
        # rlcard 的 legal_tribute_actions 假定手牌已按 natural_card_cmp 排序（发牌后由 dealer 排序）
        sorted_hand = sorted(rl_hand(hand), key=functools.cmp_to_key(natural_card_cmp))
        player.set_current_hand(sorted_hand)
        legal = {to_canonical(a[2][0]) for a in player.legal_tribute_actions(level_char)}
        resp = probe.call({'cmd': 'tribute', 'hand': [to_canonical(c) for c in hand], 'level': level})
        chosen = resp['cards'][0] if resp['cards'] else None
        if chosen is not None and chosen not in legal:
            mismatches.append((i, level_char, hand, chosen, sorted(legal)))
        if chosen is None and legal:
            mismatches.append((i, level_char, hand, chosen, sorted(legal)))
    return mismatches


def audit_returnable(probe, cases, seed):
    rng = random.Random(seed + 7)
    deck = build_deck()
    mismatches = []
    for i in range(cases):
        level_char = rng.choice(RANK_CHARS)
        level = '10' if level_char == 'T' else level_char
        hand = rng.sample(deck, rng.randint(4, 20))
        player = GuandanPlayer(0, None)
        player.set_current_hand(rl_hand(hand))
        rl_cards = sorted(to_canonical(a[2][0]) for a in player.legal_back_actions(level_char))
        resp = probe.call({'cmd': 'returnable', 'hand': [to_canonical(c) for c in hand], 'level': level})
        our_cards = sorted(resp['cards'])
        if rl_cards != our_cards:
            mismatches.append((i, level_char, hand, rl_cards, our_cards))
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', default=str(DEFAULT_PROBE))
    parser.add_argument('--cases', type=int, default=200)
    parser.add_argument('--returnable-cases', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--full-hands', action='store_true', help='前 20 个案例用 27 张满手牌')
    parser.add_argument('--max-show', type=int, default=10)
    args = parser.parse_args()

    probe = Probe(Path(args.probe))
    try:
        all_mismatches, semantic_mismatches, stats, examples = audit_legal(

            probe, args.cases, args.seed, args.full_hands
        )
        ret_mismatches = audit_returnable(probe, args.returnable_cases, args.seed)
        tribute_mismatches = audit_tribute(probe, args.returnable_cases, args.seed)
        beats_mismatches, beats_count = audit_beats(probe)
    finally:
        probe.close()

    print(
        f'[rule_parity] legal cases={args.cases} cases_with_any_missing_or_extra={len(all_mismatches)} '
        f'semantic_mismatched_cases={len(semantic_mismatches)} stats={dict(stats)}'
    )
    for t, cards_list in sorted(examples.items()):
        print(f'  example {t}: {cards_list}')
    for item in semantic_mismatches[: args.max_show]:
        i, level_char, hand, last_action, missing, extra = item
        print(f'  case#{i} level={level_char} hand={hand} last={last_action}')
        print(f'    semantic_missing={missing[:5]} extra={extra[:5]}')
    print(
        f'[rule_parity] returnable cases={args.returnable_cases} '
        f'mismatched={len(ret_mismatches)}'
    )
    for item in ret_mismatches[: args.max_show]:
        i, level_char, hand, rl_cards, our_cards = item
        print(f'  returnable case#{i} level={level_char} hand={hand} rl={rl_cards} ours={our_cards}')
    print(
        f'[rule_parity] tribute cases={args.returnable_cases} '
        f'mismatched={len(tribute_mismatches)} beats_cases={beats_count} '
        f'mismatched={len(beats_mismatches)}'
    )
    for item in tribute_mismatches[: args.max_show]:
        i, level_char, hand, chosen, legal = item
        print(f'  tribute case#{i} level={level_char} hand={hand} chosen={chosen} rl_legal={legal}')
    for item in beats_mismatches[: args.max_show]:
        level, cand, prev, ctype, ptype, rl_beats, our_beats = item
        print(
            f'  beats level={level} cand={ctype}:{cand} prev={ptype}:{prev} '
            f'rl={rl_beats} ours={our_beats}'
        )

    return 1 if (semantic_mismatches or ret_mismatches or tribute_mismatches or beats_mismatches) else 0


if __name__ == '__main__':
    raise SystemExit(main())

