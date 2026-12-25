#!/usr/bin/env python3
"""过程存档快速统计 / 可疑手排查脚手架（gzip JSONL）。

读取整场基准（RoundRecord）或单局复式（DuelGameRecord）的 gzip JSONL，自动识别字段：
  - 整场：pairIndex / seatMode / roundNumber / level / teamLevelsBefore / tribute / newTeam / newWonRound
  - 单局：dealIndex / roundIndex / newMasterSeats / result.upgrade / newWon

用法：
  python3 scripts/ai_danzero/analyzeRecords.py <file.jsonl.gz> [--flags N] [--limit-rounds N]

输出：
  1) 总体：局数、每局手数、过牌率、炸弹/同花顺等特殊牌型次数、各座位出牌/过牌数；
  2) 候选「明显失误」清单（启发式定位，仅用于缩小复核范围，最终结论需引擎重放 / 裁判复核）：
     - F1 拆炸：出牌时把当时手里 >=4 张的同点数（潜在炸弹）拆出不足 4 张；
     - F2 藏炸过牌：面对非炸弹出牌选择 pass，但手里仍保留 >=4 张同点数；
     - F3 剩 1/2 张过牌：手里只剩 1~2 张时选择 pass（收尾异常，供复核）。
"""
import gzip
import json
import sys
from collections import Counter, defaultdict

# 炸弹类牌型（4 炸 / 同花顺 / 天王炸）：可压任意非炸弹，也可互相压
BOMB_TYPES = {'bomb', 'straightFlush', 'jokerBomb'}


def rank_of(card_id: str) -> str:
    parts = card_id.split('-')
    if parts[0] in ('smallJoker', 'bigJoker'):
        return parts[0]
    return parts[1]


def load(path):
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def record_id(rec):
    if 'pairIndex' in rec:
        return {
            'kind': 'wholematch',
            'match': f"p{rec['pairIndex']}-s{rec['seatMode']}",
            'round': rec['roundNumber'],
            'level': rec.get('level'),
            'newTeam': rec.get('newTeam'),
            'newWonRound': rec.get('newWonRound'),
        }
    return {
        'kind': 'duel',
        'match': f"deal{rec['dealIndex']}-r{rec['roundIndex']}",
        'round': rec['roundIndex'] + 1,
        'level': rec.get('level'),
        'newTeam': None,
        'newMasterSeats': rec.get('newMasterSeats'),
    }


def analyse_round(rec, flags_out, limit_flags):
    rid = record_id(rec)
    hands = {seat: Counter(rank_of(c) for c in cards)
             for seat, cards in rec['hands'].items()}
    abs_to_rel = {'north': 0, 'east': 1, 'south': 2, 'west': 3}
    new_team = rec.get('newTeam') if 'pairIndex' in rec else None
    new_master_seats = rec.get('newMasterSeats')

    def is_new_master(seat_name):
        if new_team is not None:
            return (seat_name in ('north', 'south')) == (new_team == 'northSouth')
        if new_master_seats is not None:
            return abs_to_rel[seat_name] in new_master_seats
        return None

    events = rec['events']
    last_action = None
    passes = 0
    plays = 0
    bombs_played = 0
    by_seat_plays = Counter()
    by_seat_passes = Counter()
    for idx, ev in enumerate(events):
        seat = ev['seat']
        action = ev['action']
        if action is None:
            passes += 1
            by_seat_passes[seat] += 1
            # F2 藏炸过牌：面对非炸弹出牌 pass，但手里仍有 >=4 张同点数
            if last_action is not None and last_action['type'] not in BOMB_TYPES:
                for rank, count in hands[seat].items():
                    if count >= 4:
                        if len(flags_out) < limit_flags:
                            flags_out.append({
                                **rid, 'flag': 'F2_pass_holding_bomb', 'event': idx,
                                'seat': seat, 'isNew': is_new_master(seat),
                                'rank': rank, 'held': count,
                                'lastType': last_action['type'],
                                'lastSize': last_action['size'],
                                'remaining': ev['remaining'],
                            })
                        break
            # F3 剩 1/2 张时 pass
            if ev['remaining'] <= 2 and not ev['leading']:
                if len(flags_out) < limit_flags:
                    flags_out.append({
                        **rid, 'flag': 'F3_pass_with_1_or_2_cards', 'event': idx,
                        'seat': seat, 'isNew': is_new_master(seat),
                        'remaining': ev['remaining'],
                    })
            continue
        plays += 1
        by_seat_plays[seat] += 1
        cards = action['cards']
        size = action['size']
        if action['type'] in BOMB_TYPES:
            bombs_played += 1
        played_ranks = Counter(rank_of(c) for c in cards)
        for rank, n in played_ranks.items():
            before = hands[seat].get(rank, 0)
            if before >= 4 and n < before:
                if len(flags_out) < limit_flags:
                    flags_out.append({
                        **rid, 'flag': 'F1_break_bomb_candidate', 'event': idx,
                        'seat': seat, 'isNew': is_new_master(seat),
                        'rank': rank, 'played': n, 'heldBefore': before,
                        'type': action['type'], 'size': size,
                        'remaining': ev['remaining'],
                    })
        for rank, n in played_ranks.items():
            hands[seat][rank] -= n
        last_action = {'seat': seat, 'type': action['type'], 'size': size, 'key': action['key']}
    return {
        'events': len(events), 'plays': plays, 'passes': passes, 'bombs': bombs_played,
        'by_seat_plays': by_seat_plays, 'by_seat_passes': by_seat_passes, 'rid': rid,
    }


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    path = args[0]
    limit_flags = 40
    limit_rounds = 0
    i = 1
    while i < len(args):
        if args[i] == '--flags' and i + 1 < len(args):
            limit_flags = int(args[i + 1]); i += 2
        elif args[i] == '--limit-rounds' and i + 1 < len(args):
            limit_rounds = int(args[i + 1]); i += 2
        else:
            i += 1

    rounds = 0
    total_events = 0
    total_plays = 0
    total_passes = 0
    total_bombs = 0
    seat_plays = defaultdict(Counter)
    seat_passes = defaultdict(Counter)
    kind = None
    flags = []
    for rec in load(path):
        if limit_rounds and rounds >= limit_rounds:
            break
        rounds += 1
        stats = analyse_round(rec, flags, limit_flags)
        kind = stats['rid']['kind']
        total_events += stats['events']
        total_plays += stats['plays']
        total_passes += stats['passes']
        total_bombs += stats['bombs']
        for seat, n in stats['by_seat_plays'].items():
            seat_plays[seat]['plays'] += n
        for seat, n in stats['by_seat_passes'].items():
            seat_passes[seat]['passes'] += n

    print(f'存档类型: {kind}；分析局数: {rounds}')
    print(f'总事件(手): {total_events}；出牌 {total_plays}；过牌 {total_passes}'
          f'（过牌率 {total_passes / max(1, total_events) * 100:.1f}%）；炸弹/大牌型 {total_bombs}')
    print('按座位：')
    for seat in ('north', 'east', 'south', 'west'):
        print(f'  {seat:5s} 出牌 {seat_plays[seat]["plays"]:5d}  过牌 {seat_passes[seat]["passes"]:5d}')
    print(f'\n候选可疑手（启发式，仅缩小复核范围；共 {len(flags)} 条）：')
    for item in flags:
        print(json.dumps(item, ensure_ascii=False))


if __name__ == '__main__':
    main()
