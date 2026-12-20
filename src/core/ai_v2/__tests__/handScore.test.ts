import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { comboFromHand, comboPointOf } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import type { AIConfig } from '../config';
import { classifyDecomposition, estimateHands, handScore } from '../decompose';
import type { Decomposition } from '../decompose';
import type { Combo, Level } from '../types';

const LEVEL: Level = '2';

/** 用引擎判定一组牌并转成 Combo */
function combo(specs: string[], level: Level = LEVEL): Combo {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试牌组不合法：${specs.join(' ')}`);
  return comboFromHand(hand, level);
}

/**
 * unseen = 点数 3..9 的 7 个对子（14 张）。据此：
 * - 单张 3/4/5/6：被更高单张压 → 非 master；单张 10/J/Q/K：unseen 里没有更大的单张 → master
 * - 单张 7/8/9：nBeat ≤ 2 → master
 * - 对子 5/6/7/8/9：被更高对子压 → 非 master；对子 A：级牌对 / 对王均不在 unseen → nBeat=0 → master
 */
const UNSEEN_SPECS = [
  'S3', 'C3', 'S4', 'C4', 'S5', 'C5', 'S6', 'C6',
  'S7', 'C7', 'S8', 'C8', 'S9', 'C9',
];
const belief = Belief.fromSnapshot({
  level: LEVEL,
  unseen: cards(...UNSEEN_SPECS),
  count: { 0: 27, 1: 27, 2: 27, 3: 27 },
});

describe('HandScore 公式与 5 手牌的排序（规格 3.2）', () => {
  it('手工构造 5 手牌：炸弹多 > 大牌多 > 混合 > 逢人配浪费 > 小牌多', () => {
    // 1) 炸弹 + 小单张：S=1, B=1, 孤立小单张=1
    //    score = -(1.0*1 + 0.4*1) - 0.8*max(0, 1-0-1) - 0 - 0.2*1 = -1.6
    const bombHeavy: Decomposition = [combo(['S6', 'C6', 'D6', 'H6']), combo(['S3'])];

    // 2) 四张大牌单张：M=4 → -(0.7*4) = -2.8
    const bigCards: Decomposition = [
      combo(['S10']),
      combo(['SJ']),
      combo(['SQ']),
      combo(['SK']),
    ];

    // 3) 混合：单 10 是 master(M=1)，对 5 / 对 6 是小牌(S=2)
    //    -(1.0*2 + 0.7*1) - 0.8*max(0, 2-1-0=1) = -2.7 - 0.8 = -3.5
    const mixed: Decomposition = [
      combo(['S10']),
      combo(['S5', 'C5']),
      combo(['S6', 'C6']),
    ];

    // 4) 逢人配浪费：对 5（红桃 2 当配）→ ω=0.5；单 6 小牌 S；单 8 master M
    //    S=2(对5, 单6), M=1(单8), 配浪费=1, 孤立小单张=2（单 6、单 8）
    //    score = -(1.0*2 + 0.7) - 0.8*max(0, 2-1-0=1) - 0.5*1 - 0.2*2
    //          = -2.7 - 0.8 - 0.5 - 0.4 = -4.4
    const wildWaste: Decomposition = [
      combo(['S5', 'H2']), // 红桃 2 是逢人配 → 对 5（wildUsed=1）
      combo(['S6']),
      combo(['S8']),
    ];

    // 5) 四张小单张（3/4/5/6 都不是 master）：S=4, 孤立小单张=4, 缺夺回领出权 max(0, 4-0-0)=4
    //    score = -(1.0*4) - 0.8*4 - 0.2*4 = -4 - 3.2 - 0.8 = -8.0
    const smallSingles: Decomposition = [
      combo(['S3']),
      combo(['S4']),
      combo(['S5']),
      combo(['S6']),
    ];

    expect(wildWaste[0].wildUsed).toBe(1);

    const scores = [bombHeavy, bigCards, mixed, wildWaste, smallSingles].map((decomposition) =>
      handScore(decomposition, belief),
    );
    expect(scores[0]).toBeCloseTo(-1.6, 10);
    expect(scores[1]).toBeCloseTo(-2.8, 10);
    expect(scores[2]).toBeCloseTo(-3.5, 10);
    expect(scores[3]).toBeCloseTo(-4.4, 10);
    expect(scores[4]).toBeCloseTo(-8.0, 10);
    // 排序符合直觉：炸弹多的高于小牌多的
    for (let i = 1; i < scores.length; i += 1) {
      expect(scores[i]).toBeLessThan(scores[i - 1]);
    }
  });

  it('estimateHands 返回 S + M + B（后面里程碑用于估计手数）', () => {
    const bombAndSingle: Decomposition = [combo(['S6', 'C6', 'D6', 'H6']), combo(['S3'])];
    expect(estimateHands(bombAndSingle, belief)).toBe(2);

    const three = [combo(['S10']), combo(['S5', 'C5']), combo(['S6', 'C6'])];
    expect(estimateHands(three, belief)).toBe(3);

    expect(estimateHands([], belief)).toBe(0);
  });

  it('classifyDecomposition 返回 S / M / B / 逢人配浪费 / 孤立小单张', () => {
    const parts = classifyDecomposition(
      [combo(['S5', 'H2']), combo(['S6']), combo(['S8'])],
      belief,
    );
    expect(parts.S).toBe(2);
    expect(parts.M).toBe(1);
    expect(parts.B).toBe(0);
    expect(parts.wildWaste).toBe(1);
    expect(parts.isolatedSingles).toBe(2); // 单 6、单 8（≤ 8 点）
  });

  it('逢人配用炸弹 / 同花顺 / 顺子里不计浪费', () => {
    // 3 张 7 + 红桃 2（配）→ 4 张 7 炸弹：wildUsed=1 但 wildWaste=0
    const bombWild = [combo(['S7', 'C7', 'D7', 'H2'])];
    expect(bombWild[0].type).toBe('bomb');
    expect(bombWild[0].wildUsed).toBe(1);
    expect(classifyDecomposition(bombWild, belief).wildWaste).toBe(0);

    // 顺子用配：5-6-7-8 + 红桃 2 当 9 → straight wildUsed=1，wildWaste=0
    const straightWild = [combo(['S5', 'C6', 'D7', 'S8', 'H2'])];
    expect(straightWild[0].type).toBe('straight');
    expect(straightWild[0].wildUsed).toBe(1);
    expect(classifyDecomposition(straightWild, belief).wildWaste).toBe(0);

    // 对子用配：S5 + 红桃 2 → pair wildUsed=1，wildWaste=1
    const pairWild = [combo(['S5', 'H2'])];
    expect(pairWild[0].type).toBe('pair');
    expect(classifyDecomposition(pairWild, belief).wildWaste).toBe(1);
  });

  it('AIConfig 权重全部生效（wS / wM / wB / λ / ω / 孤立单张）', () => {
    const custom: AIConfig = {
      ...DEFAULT_AI_CONFIG,
      wS: 2.0,
      wM: 1.5,
      wB: 1.0,
      lambda: 1.0,
      omega: 1.0,
      isolatedSingleWeight: 0.5,
    };
    // 炸弹 + 单 3：S=1, B=1, 孤立=1 → -(2.0*1 + 1.0*1) - 1.0*max(0, 1-0-1) - 0.5*1 = -3.5
    const bombAndSingle = [combo(['S6', 'C6', 'D6', 'H6']), combo(['S3'])];
    expect(handScore(bombAndSingle, belief, custom)).toBeCloseTo(-3.5, 10);

    // 对 5（配）+ 单 6 + 单 8：S=2, M=1, 配浪费=1, 孤立=2
    // -(2.0*2 + 1.5) - 1.0*max(0, 2-1-0) - 1.0*1 - 0.5*2 = -5.5 - 1.0 - 1.0 - 1.0 = -8.5
    const wildWaste = [combo(['S5', 'H2']), combo(['S6']), combo(['S8'])];
    expect(handScore(wildWaste, belief, custom)).toBeCloseTo(-8.5, 10);

    // 用默认配置时同一手牌分不同
    expect(handScore(wildWaste, belief)).toBeCloseTo(-4.4, 10);
  });

  it('缺少夺回领出权资源时按 λ 追加惩罚（S - M - B > 0）', () => {
    // 3 张小单张 + 1 张大牌：S=3, M=1, λ 项 = 0.8*max(0, 3-1-0=2) = 1.6
    const decomposition = [combo(['S3']), combo(['S4']), combo(['S5']), combo(['S10'])];
    // -(1.0*3 + 0.7*1) - 1.6 - 0.2*3 = -3.7 - 1.6 - 0.6 = -5.9
    expect(handScore(decomposition, belief)).toBeCloseTo(-5.9, 10);
  });

  it('级牌单张点数为 15（不算孤立小单张），逢人配单张算浪费', () => {
    const wildSingle = combo(['H2']); // 红桃 2 单独当级牌单张
    expect(wildSingle.type).toBe('single');
    expect(comboPointOf(wildSingle)).toBe(15);
    const parts = classifyDecomposition([wildSingle], belief);
    expect(parts.isolatedSingles).toBe(0);
    expect(parts.wildWaste).toBe(1);
  });
});
