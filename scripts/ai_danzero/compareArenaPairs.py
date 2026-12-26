#!/usr/bin/env python3
"""按 pair 对两份 arena.py 结果做配对差分析（同 seed / 同对手 / 同座位对调）。

用法：
  python compareArenaPairs.py <base.json> <new.json> [--label-base 30/5] [--label-new 40/6]

输出：pair 满分（每对 0/0.5/1）的均值差、按 pair 聚类的 95% CI、翻转对统计；
      单局（deal）胜率差（按 pair 聚类）。要求两份结果的 pair/side 集合一致。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def load(path: Path) -> dict[int, dict[int, dict]]:
    data = json.loads(path.read_text(encoding='utf-8'))
    out: dict[int, dict[int, dict]] = {}
    for ep in data.get('episodes', []):
        out.setdefault(int(ep['pair_index']), {})[int(ep['a_side'])] = ep
    for idx, sides in out.items():
        if set(sides) != {0, 1}:
            raise SystemExit(f'{path}: pair {idx} 不完整: sides={sorted(sides)}')
    return out


def paired_ci(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {'n': 0, 'mean': 0.0, 'se': 0.0, 'ci_low': 0.0, 'ci_high': 0.0}
    mean = statistics.mean(values)
    se = statistics.stdev(values) / math.sqrt(n) if n > 1 else 0.0
    return {
        'n': n,
        'mean': mean,
        'se': se,
        'ci_low': mean - 1.96 * se,
        'ci_high': mean + 1.96 * se,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base')
    parser.add_argument('new')
    parser.add_argument('--label-base', default='base')
    parser.add_argument('--label-new', default='new')
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    base = load(Path(args.base))
    new = load(Path(args.new))
    if set(base) != set(new):
        raise SystemExit(
            f'pair 集合不一致: base={len(base)} new={len(new)} '
            f'only_base={sorted(set(base) - set(new))[:10]} only_new={sorted(set(new) - set(base))[:10]}'
        )
    for idx in base:
        if set(base[idx]) != set(new[idx]):
            raise SystemExit(f'pair {idx} side 不一致')

    pair_rows = []
    for idx in sorted(base):
        b_eps = [base[idx][s] for s in (0, 1)]
        n_eps = [new[idx][s] for s in (0, 1)]
        b_score = sum(e['a_win'] for e in b_eps) / 2
        n_score = sum(e['a_win'] for e in n_eps) / 2
        b_deals = sum(e['deals'] for e in b_eps)
        n_deals = sum(e['deals'] for e in n_eps)
        b_dw = sum(e['a_deal_wins'] for e in b_eps)
        n_dw = sum(e['a_deal_wins'] for e in n_eps)
        pair_rows.append({
            'pair_index': idx,
            'base_score': b_score,
            'new_score': n_score,
            'score_diff': n_score - b_score,
            'base_deal_rate': b_dw / b_deals if b_deals else 0.0,
            'new_deal_rate': n_dw / n_deals if n_deals else 0.0,
            'deal_rate_diff': (n_dw / n_deals if n_deals else 0.0)
            - (b_dw / b_deals if b_deals else 0.0),
        })

    score_diff = [r['score_diff'] for r in pair_rows]
    deal_diff = [r['deal_rate_diff'] for r in pair_rows]
    base_mean = statistics.mean(r['base_score'] for r in pair_rows)
    new_mean = statistics.mean(r['new_score'] for r in pair_rows)
    improved = sum(1 for d in score_diff if d > 1e-9)
    worse = sum(1 for d in score_diff if d < -1e-9)
    same = len(score_diff) - improved - worse
    base_deal = statistics.mean(r['base_deal_rate'] for r in pair_rows)
    new_deal = statistics.mean(r['new_deal_rate'] for r in pair_rows)

    summary = {
        'pairs': len(pair_rows),
        'games_per_arm': len(pair_rows) * 2,
        'base_label': args.label_base,
        'new_label': args.label_new,
        'base_pair_mean': base_mean,
        'new_pair_mean': new_mean,
        'pair_score_diff': paired_ci(score_diff),
        'pair_flips': {'improved': improved, 'worse': worse, 'same': same},
        'base_deal_mean_pair': base_deal,
        'new_deal_mean_pair': new_deal,
        'deal_rate_diff': paired_ci(deal_diff),
        'base_avg_seconds': statistics.mean(
            e['seconds'] for sides in base.values() for e in sides.values()
        ),
        'new_avg_seconds': statistics.mean(
            e['seconds'] for sides in new.values() for e in sides.values()
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).write_text(
            json.dumps({'summary': summary, 'pairs': pair_rows}, ensure_ascii=False, indent=1),
            encoding='utf-8',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
