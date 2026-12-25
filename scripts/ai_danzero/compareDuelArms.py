#!/usr/bin/env python3
"""单局复式基准跨臂配对比较（RWS_RESULT_PATH 产出的 gzip JSON）。

用法：
  python3 scripts/ai_danzero/compareDuelArms.py <armA.json.gz> <armB.json.gz> [labelA labelB]

输出：
  - 每臂：胜率 + 按 dealIndex 聚类 95% CI；每局净升级分 + 聚类 CI；
  - 配对差（B − A，同 dealIndex/roundIndex 同牌流配对）：净分差、胜率差的聚类 95% CI。
"""
import gzip
import json
import math
import sys
from collections import defaultdict


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        data = json.load(fh)
    return {(r['dealIndex'], r['roundIndex']): r for r in data}


def cluster_ci(samples):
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
    acc = 0.0
    for vals in clusters.values():
        diff = sum(vals) - len(vals) * mean
        acc += diff * diff
    var = (g / (g - 1)) * acc / (total * total)
    se = math.sqrt(var)
    return mean, mean - 1.96 * se, mean + 1.96 * se


def net_of(r):
    return r['upgrade'] if r['newWon'] else -r['upgrade']


def pct(x):
    return f'{x * 100:.1f}%'


def summarize(arm, label):
    net = cluster_ci([(k[0], net_of(r)) for k, r in arm.items()])
    win = cluster_ci([(k[0], 1.0 if r['newWon'] else 0.0) for k, r in arm.items()])
    print(f'{label}: games={len(arm)}, 胜率 {pct(win[0])} [{pct(win[1])}, {pct(win[2])}], '
          f'每局净分 {net[0]:.3f} [{net[1]:.3f}, {net[2]:.3f}]')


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
    net_diffs = []
    win_diffs = []
    both = 0
    for key in shared:
        ra, rb = arm_a[key], arm_b[key]
        wa = 1.0 if ra['newWon'] else 0.0
        wb = 1.0 if rb['newWon'] else 0.0
        net_diffs.append((key[0], net_of(rb) - net_of(ra)))
        win_diffs.append((key[0], wb - wa))
        if ra['newWon'] == rb['newWon'] and ra['upgrade'] == rb['upgrade']:
            both += 1
    for name, diffs, scale in (('净分差', net_diffs, 1.0), ('胜率差', win_diffs, 1.0)):
        mean, low, high = cluster_ci(diffs)
        se = (high - low) / (2 * 1.96) if high > low else 0.0
        z = mean / se if se > 0 else 0.0
        if name == '胜率差':
            print(f'\n配对差（{label_b} − {label_a}，n={len(shared)} 局，逐局完全一致 {both}/{len(shared)} = {pct(both / len(shared))}）:')
            print(f'  {name} = {pct(mean)} [{pct(low)}, {pct(high)}]（se={pct(se)}，z={z:.2f}）')
        else:
            print(f'  {name} = {mean:.3f} [{low:.3f}, {high:.3f}]（se={se:.3f}，z={z:.2f}）')
    flip_a = sum(1 for k in shared if arm_a[k]['newWon'] and not arm_b[k]['newWon'])
    flip_b = sum(1 for k in shared if arm_b[k]['newWon'] and not arm_a[k]['newWon'])
    print(f'  翻转：A 赢→B 输 {flip_a} 局；A 输→B 赢 {flip_b} 局')


if __name__ == '__main__':
    main()
