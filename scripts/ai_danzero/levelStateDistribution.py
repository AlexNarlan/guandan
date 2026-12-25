#!/usr/bin/env python3
"""统计整场对局存档中「级别状态」的出现分布（供单局 episode RL 采样用）。

用法：
  python3 scripts/ai_danzero/levelStateDistribution.py [archive.jsonl.gz] [out.json]

输出 JSON：
  rounds / uniqueStates / activeIsMineShare / aInvolvedShare / aVsAShare / topStates / states
状态约定（以南北队为视角）：myLevel=northSouth 级数、oppLevel=eastWest 级数、
activeIsMine=(本局所打级数 === northSouth 级数)。
"""
import gzip
import json
import os
import sys
from collections import Counter

DEFAULT_ARCHIVE = os.path.expanduser(
    '~/Downloads/gdv3-records/wholematch-p200-vs-old-eq1.jsonl.gz'
)
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out',
                           'levelStateDistribution.json')


def main():
    archive = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ARCHIVE
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    counts = Counter()
    total = 0
    with gzip.open(archive, 'rt', encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            tl = r['teamLevelsBefore']
            ns, ew = tl['northSouth'], tl['eastWest']
            level = r['level']
            state = (ns, ew, level == ns)
            counts[state] += 1
            total += 1

    states = [
        {
            'myLevel': my,
            'oppLevel': opp,
            'activeIsMine': active,
            'count': c,
            'share': c / total,
        }
        for (my, opp, active), c in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    active_share = sum(c for (my, opp, act), c in counts.items() if act) / total
    a_involved = sum(c for (my, opp, act), c in counts.items() if 'A' in (my, opp)) / total
    a_vs_a = sum(c for (my, opp, act), c in counts.items() if my == 'A' and opp == 'A') / total
    payload = {
        'source': archive,
        'rounds': total,
        'uniqueStates': len(counts),
        'activeIsMineShare': active_share,
        'aInvolvedShare': a_involved,
        'aVsAShare': a_vs_a,
        'states': states,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print(f'rounds={total} uniqueStates={len(counts)} activeIsMine={active_share:.3f} '
          f'A_involved={a_involved:.3f} A_vs_A={a_vs_a:.3f}')
    print('top 10:', [(s['myLevel'], s['oppLevel'], s['activeIsMine'], s['count'])
                      for s in states[:10]])
    print('written ->', out)


if __name__ == '__main__':
    main()
