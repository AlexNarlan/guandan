#!/usr/bin/env python3
"""从整场对局存档提取「单局 episode 起始状态 + 上一局结果」描述符（按整场出现比例采样用）。

每个整场 round 产生一个描述符：
  state: {nsLevel, ewLevel, activeLevel, activeIsMine}（以南北队为视角；activeIsMine = activeLevel==nsLevel）
  prev:  null（首局无进贡）或 {first, second, third, fourth, isDoubleDown, winningTeam, upgrade,
                               lastPlace, tributeModeForNextRound}（来自上一 round 的 result，供 beginTribute 使用）

用法：
  python3 scripts/ai_danzero/ppo/extract_episode_descriptors.py [archive.jsonl.gz] [out.json]
默认读写：
  ~/Downloads/gdv3-records/wholematch-p200-vs-old-eq1.jsonl.gz
  scripts/ai_danzero/out/episodeDescriptors.json
"""
import gzip
import json
import os
import sys
from collections import defaultdict

DEFAULT_ARCHIVE = os.path.expanduser(
    '~/Downloads/gdv3-records/wholematch-p200-vs-old-eq1.jsonl.gz'
)
DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'out', 'episodeDescriptors.json'
)

SEATS = ('north', 'east', 'south', 'west')
NS = {'north', 'south'}


def prev_from_result(res):
    """把存档 result 转成 beginTribute 需要的「上一局结果」字段。"""
    winner = res['winningTeam']
    is_double = bool(res['isDoubleDown'])
    if is_double:
        losing = [s for s in SEATS if (s in NS) != (winner == 'northSouth')]
        last_place = losing
    else:
        last_place = [res['fourth']]
    return {
        'first': res['first'],
        'second': res['second'],
        'third': res.get('third'),
        'fourth': res.get('fourth'),
        'isDoubleDown': is_double,
        'winningTeam': winner,
        'upgrade': int(res['upgrade']),
        'lastPlace': last_place,
        'tributeModeForNextRound': 'double' if is_double else 'single',
    }


def main():
    archive = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ARCHIVE
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    by_match = defaultdict(list)
    with gzip.open(archive, 'rt', encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            by_match[(r['pairIndex'], r['seatMode'])].append(r)

    descriptors = []
    for key in sorted(by_match):
        rounds = sorted(by_match[key], key=lambda r: r['roundNumber'])
        prev_res = None
        for r in rounds:
            tl = r['teamLevelsBefore']
            ns, ew, level = tl['northSouth'], tl['eastWest'], r['level']
            descriptors.append({
                'state': {
                    'nsLevel': ns,
                    'ewLevel': ew,
                    'activeLevel': level,
                    'activeIsMine': level == ns,
                },
                'prev': prev_from_result(prev_res['result']) if prev_res is not None else None,
            })
            prev_res = r

    os.makedirs(os.path.dirname(out), exist_ok=True)
    payload = {'source': archive, 'count': len(descriptors), 'descriptors': descriptors}
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False)
    with_tribute = sum(1 for d in descriptors if d['prev'] is not None)
    print(f'descriptors={len(descriptors)} (with_prev={with_tribute}, no_tribute={len(descriptors) - with_tribute})')
    print('written ->', out)


if __name__ == '__main__':
    main()
