#!/usr/bin/env python3
"""整场（过 A）基准跨臂比较：逐场结果（WM_RESULT_PATH 产出的 gzip JSON）配对分析。

用法：
  python3 scripts/ai_danzero/compareWholeMatchArms.py <armA.json.gz> <armB.json.gz> [labelA labelB]

输出：
  - 每臂整场胜率 + 按 pairIndex 聚类 95% CI；
  - 配对差（B − A，同一 pairIndex/seatMode 同牌流配对）：按 pairIndex 聚类的 diff 95% CI；
  - 座位对调分列、平均局数、回合胜率。
"""
import gzip
import json
import math
import sys
from collections import defaultdict


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        data = json.load(fh)
    return {(r['pairIndex'], r['seatMode']): r for r in data}


def cluster_ci(samples):
    """samples: list of (cluster_id, value)"""
    clusters = defaultdict(list)
    total = 0
    s = 0.0
    for cid, v in samples:
        clusters[cid].append(v)
        total += 1
        s += v
    mean = s / total
    g = len(clusters)
    if g <= 1:
        return mean, mean, mean
    sum_sq = 0.0
    for vals in clusters.values():
        diff = sum(vals) - len(vals) * mean
        sum_sq += diff * diff
    var = (g / (g - 1)) * sum_sq / (total * total)
    se = math.sqrt(var)
    return mean, mean - 1.96 * se, mean + 1.96 * se


def pct(x):
    return f'{x * 100:.1f}%'


def summarize(arm, label):
    wins = sum(1 for r in arm.values() if r['newWon'])
    n = len(arm)
    rate_ci = cluster_ci([(r['pairIndex'], 1.0 if r['newWon'] else 0.0) for r in arm.values()])
    seat0 = [r for r in arm.values() if r['seatMode'] == 0]
    seat1 = [r for r in arm.values() if r['seatMode'] == 1]
    rounds = sum(r['rounds'] for r in arm.values())
    nrw = sum(r['newRoundWins'] for r in arm.values())
    print(f'{label}: matches={n}, 胜率 {pct(wins / n)}（{wins}/{n}）cluster-95%CI [{pct(rate_ci[1])}, {pct(rate_ci[2])}]')
    print(f'  seat0 {pct(sum(r["newWon"] for r in seat0) / len(seat0))} ({sum(r["newWon"] for r in seat0)}/{len(seat0)}) | '
          f'seat1 {pct(sum(r["newWon"] for r in seat1) / len(seat1))} ({sum(r["newWon"] for r in seat1)}/{len(seat1)}) | '
          f'平均局数 {rounds / n:.2f} | 回合胜率 {pct(nrw / rounds)}')


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    path_a, path_b = sys.argv[1], sys.argv[2]
    label_a = sys.argv[3] if len(sys.argv) > 3 else 'A'
    label_b = sys.argv[4] if len(sys.argv) > 4 else 'B'
    arm_a = load(path_a)
    arm_b = load(path_b)
    summarize(arm_a, label_a)
    summarize(arm_b, label_b)
    shared = sorted(set(arm_a) & set(arm_b))
    # 配对差：B - A（1/0），按 pairIndex 聚类
    diffs = []
    both = 0
    for key in shared:
        wa = 1.0 if arm_a[key]['newWon'] else 0.0
        wb = 1.0 if arm_b[key]['newWon'] else 0.0
        diffs.append((key[0], wb - wa))
        if wa == wb:
            both += 1
    mean, low, high = cluster_ci(diffs)
    se = (high - low) / (2 * 1.96) if high > low else 0.0
    z = mean / se if se > 0 else 0.0
    print(f'\n配对差（{label_b} − {label_a}，n={len(shared)} 场，配对一致率 {both}/{len(shared)} = {pct(both / len(shared))}）:')
    print(f'  Δ胜率 = {pct(mean)} [{pct(low)}, {pct(high)}]（se={pct(se)}，z={z:.2f}）')
    # 也给出翻转方向计数
    flip_a = sum(1 for key in shared if arm_a[key]['newWon'] and not arm_b[key]['newWon'])
    flip_b = sum(1 for key in shared if arm_b[key]['newWon'] and not arm_a[key]['newWon'])
    print(f'  翻转：A 赢→B 输 {flip_a} 场；A 输→B 赢 {flip_b} 场')


if __name__ == '__main__':
    main()
