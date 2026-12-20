import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate, isWildCard } from '../../CardEvaluator';
import { createDeck, mulberry32, shuffle } from '../../Deck';
import { comboBombTier, comboPointOf } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import { clearDecomposeCache, decompose, greedyDecompose } from '../decompose';
import type { Decomposition } from '../decompose';
import type { Card, Level } from '../types';

/** 用给定的 unseen 集合构造 belief（用于精确控制 isMaster 分类） */
function beliefWithUnseen(level: Level, unseenSpecs: string[]): Belief {
  return Belief.fromSnapshot({
    level,
    unseen: cards(...unseenSpecs),
    count: { 0: 27, 1: 27, 2: 27, 3: 27 },
  });
}

/** 以“整副牌 − 手牌”作为 unseen 的 belief（测试牌 id 不在牌库时 unseen 为整副牌） */
function beliefForHand(hand: readonly Card[], level: Level): Belief {
  const ids = new Set(hand.map((card) => card.id));
  const unseen = createDeck().filter((card) => !ids.has(card.id));
  return Belief.fromSnapshot({
    level,
    unseen,
    count: { 0: hand.length, 1: 27, 2: 27, 3: 27 },
  });
}

/**
 * 校验一个拆法：
 * 1. 每个组合都能被引擎 evaluate 识别，且牌型 / 点数 / 炸弹等级 / 逢人配用量一致；
 * 2. 所有组合的牌合起来恰好等于原手牌（不多不少、不重复）。
 * 返回违规描述，null 表示合法。
 */
function violationOf(
  decomposition: Decomposition,
  hand: readonly Card[],
  level: Level,
): string | null {
  const ids: string[] = [];
  for (const combo of decomposition) {
    const evaluated = evaluate(combo.cards, level);
    if (!evaluated) return `组合 ${combo.type} 无法被引擎识别`;
    if (evaluated.kind !== combo.type) return `牌型不一致：${combo.type} vs ${evaluated.kind}`;
    if (evaluated.value !== comboPointOf(combo)) {
      return `点数不一致：${comboPointOf(combo)} vs ${evaluated.value}`;
    }
    if (evaluated.bombTier !== comboBombTier(combo)) return '炸弹等级不一致';
    if (combo.size !== combo.cards.length) return '张数不一致';
    const wildUsed = combo.cards.filter((card) => isWildCard(card, level)).length;
    if (wildUsed !== combo.wildUsed) return `逢人配用量不一致：${combo.wildUsed} vs ${wildUsed}`;
    for (const card of combo.cards) ids.push(card.id);
  }
  ids.sort();
  const expected = hand.map((card) => card.id).sort();
  if (ids.length !== expected.length) return `牌张不守恒：${ids.length} vs ${expected.length}`;
  for (let i = 0; i < ids.length; i += 1) {
    if (ids[i] !== expected[i]) return '牌张不守恒（内容不同）';
  }
  return null;
}

describe('decompose 验收用例（规格 3.1 / 第 9 节）', () => {
  it('三个 7 加一张逢人配：最优拆法含 4 张 7 的炸弹，而不是三条或对子', () => {
    const level: Level = '5';
    const hand = cards('S7', 'C7', 'D7', 'H5'); // 红桃 5 是逢人配
    const belief = beliefForHand(hand, level);
    const result = decompose(hand, level, belief);
    const best = result[0];

    expect(best).toHaveLength(1);
    const bomb = best[0];
    expect(bomb.type).toBe('bomb');
    expect(bomb.size).toBe(4);
    expect(bomb.wildUsed).toBe(1);
    expect(comboPointOf(bomb)).toBe(7);
    expect(violationOf(best, hand, level)).toBeNull();
  });

  it('同花色连续 5 张加散牌：拆出同花顺，而不是普通顺子', () => {
    const level: Level = '2';
    const spades = cards('S3', 'S4', 'S5', 'S6', 'S7');
    const hand = [...spades, ...cards('C9', 'DK')];
    const belief = beliefForHand(hand, level);
    const result = decompose(hand, level, belief);
    const best = result[0];

    const sf = best.find((combo) => combo.type === 'straightFlush');
    expect(sf).toBeDefined();
    expect(comboPointOf(sf!)).toBe(7);
    expect(sf!.cards.map((card) => card.id).sort()).toEqual(
      spades.map((card) => card.id).sort(),
    );
    // 同花色的 5 连张只能按同花顺打，任何拆法都不应出现普通顺子
    for (const decomposition of result) {
      expect(decomposition.some((combo) => combo.type === 'straight')).toBe(false);
      expect(violationOf(decomposition, hand, level)).toBeNull();
    }
  });

  it('含 AA2233：用 A 低位拆出木板（AA2233，顶点 3）', () => {
    const level: Level = '5';
    const hand = cards('SA', 'CA', 'S2', 'C2', 'D3', 'H3');
    const belief = beliefForHand(hand, level);
    const result = decompose(hand, level, belief);
    const best = result[0];

    expect(best).toHaveLength(1);
    expect(best[0].type).toBe('consecutivePairs');
    expect(comboPointOf(best[0])).toBe(3); // A 作 1：A-A-2-2-3-3，顶点 3
    expect(best[0].size).toBe(6);
    expect(violationOf(best, hand, level)).toBeNull();
  });

  it('A 低位分支同样能找到 A2345 顺子与 AAA222 钢板', () => {
    const level: Level = '5';
    // A2345：A 作 1，顶点 5
    const straightHand = cards('SA', 'S2', 'C3', 'D4', 'C5');
    const straightBest = decompose(
      straightHand,
      level,
      beliefForHand(straightHand, level),
    )[0];
    expect(straightBest).toHaveLength(1);
    expect(straightBest[0].type).toBe('straight');
    expect(comboPointOf(straightBest[0])).toBe(5);
    expect(violationOf(straightBest, straightHand, level)).toBeNull();

    // AAA222：两连三张，顶点 2（在 A 低位分支里枚举）
    const steelHand = cards('SA', 'CA', 'DA', 'S2', 'C2', 'D2');
    const steelBelief = beliefForHand(steelHand, level);
    const steelResult = decompose(steelHand, level, steelBelief);
    const steelPlate = steelResult
      .flat()
      .find((combo) => combo.type === 'steelPlate');
    expect(steelPlate).toBeDefined();
    expect(steelPlate!.size).toBe(6);
    expect(comboPointOf(steelPlate!)).toBe(2);
    for (const decomposition of steelResult) {
      expect(violationOf(decomposition, steelHand, level)).toBeNull();
    }
  });

  it('打 2 时逢人配（红桃 2）加 5、6、7、8：拆法用配补 9 成顺子，不把它当最小的 2', () => {
    const level: Level = '2';
    const wild = cards('H2')[0];
    const hand = [wild, ...cards('S5', 'C6', 'D7', 'S8')];
    const belief = beliefForHand(hand, level);
    const result = decompose(hand, level, belief);
    const best = result[0];

    expect(best).toHaveLength(1);
    const straight = best[0];
    expect(straight.type).toBe('straight');
    expect(straight.wildUsed).toBe(1);
    expect(comboPointOf(straight)).toBe(9); // 5-6-7-8 + 配当 9
    expect(straight.cards.some((card) => card.id === wild.id)).toBe(true);
    expect(violationOf(best, hand, level)).toBeNull();
    // 没有把逢人配当成单张 2 使用
    for (const decomposition of result) {
      expect(
        decomposition.some((combo) => combo.type === 'single' && combo.wildUsed === 1),
      ).toBe(false);
    }
  });
});

describe('decompose 三带二合并与兜底', () => {
  it('只有 333、一对 A 和其他小牌时：A 对是大牌（master）不并入三带二', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C3', 'D3', 'SA', 'CA', 'D4', 'C6', 'D8', 'S9');
    // unseen 含 7..10 的对子：对 7/8/9/10 都不是 master，唯独对 A 是 master（nBeat=0）
    const belief = beliefWithUnseen(level, [
      'S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10',
    ]);
    const result = decompose(hand, level, belief);
    const best = result[0];

    const triple = best.find((combo) => combo.type === 'triple');
    const pairA = best.find((combo) => combo.type === 'pair' && comboPointOf(combo) === 14);
    expect(triple).toBeDefined();
    expect(comboPointOf(triple!)).toBe(3);
    expect(pairA).toBeDefined();
    expect(best.some((combo) => combo.type === 'fullHouse')).toBe(false);
    expect(violationOf(best, hand, level)).toBeNull();
  });

  it('有可搭的小对子时三条合并成三带二，A 对仍不并入', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C3', 'D3', 'S5', 'C5', 'SA', 'CA', 'C8', 'D9', 'S10');
    const belief = beliefWithUnseen(level, [
      'S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10',
    ]);
    const result = decompose(hand, level, belief);
    const best = result[0];

    const fullHouse = best.find((combo) => combo.type === 'fullHouse');
    expect(fullHouse).toBeDefined();
    expect(comboPointOf(fullHouse!)).toBe(3); // 333 + 55
    expect(fullHouse!.size).toBe(5);
    expect(best.some((combo) => combo.type === 'triple')).toBe(false);
    const pairA = best.find((combo) => combo.type === 'pair' && comboPointOf(combo) === 14);
    expect(pairA).toBeDefined();
    expect(violationOf(best, hand, level)).toBeNull();
  });

  it('同点数三条 + 对子不会被非法合并成三带二（5 张同点只能按炸弹）', () => {
    const level: Level = '5';
    const hand = cards('S3', 'C3', 'D3', 'H3', 'S3', 'S9', 'C9');
    const belief = beliefForHand(hand, level);
    const result = decompose(hand, level, belief);
    expect(result.length).toBeGreaterThan(0);
    for (const decomposition of result) {
      expect(violationOf(decomposition, hand, level)).toBeNull();
    }
  });

  it('合并资格随 belief 状态变化（缓存键包含 belief 状态指纹）', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C3', 'D3', 'S5', 'C5', 'SA', 'CA', 'C8', 'D9', 'S10');
    const mergeBelief = beliefWithUnseen(level, [
      'S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10',
    ]);
    // unseen 只有 2 张 7：对 5 只被对 7 压 → nBeat=1 → pair 5 是 master → 不合并
    const allMasterBelief = beliefWithUnseen(level, ['S7', 'C7']);
    const merged = decompose(hand, level, mergeBelief)[0];
    const notMerged = decompose(hand, level, allMasterBelief)[0];

    expect(merged.some((combo) => combo.type === 'fullHouse')).toBe(true);
    expect(notMerged.some((combo) => combo.type === 'fullHouse')).toBe(false);
    expect(violationOf(merged, hand, level)).toBeNull();
    expect(violationOf(notMerged, hand, level)).toBeNull();
  });

  it('节点上限截断时正常回退（返回合法结果、不抛异常）', () => {
    const level: Level = '5';
    const hand = cards('S3', 'C3', 'D3', 'S5', 'C5', 'SA', 'CA', 'C8', 'D9', 'S10');
    const belief = beliefForHand(hand, level);
    const limited = decompose(hand, level, belief, {
      ...DEFAULT_AI_CONFIG,
      decomposeNodeLimit: 5,
    });
    expect(limited.length).toBeGreaterThan(0);
    expect(limited.length).toBeLessThanOrEqual(3);
    for (const decomposition of limited) {
      expect(violationOf(decomposition, hand, level)).toBeNull();
    }
  });

  it('缓存：同一输入命中缓存返回同一结果；清空后重算结果一致；输入确定可复现', () => {
    const level: Level = '9';
    const hand = cards('S3', 'C3', 'D3', 'S7', 'S8', 'C9', 'D9', 'H9', 'SA', 'DK', 'CQ', 'SJ');
    const belief = beliefForHand(hand, level);
    clearDecomposeCache();
    const first = decompose(hand, level, belief);
    const cached = decompose(hand, level, belief);
    expect(cached).toBe(first);
    clearDecomposeCache();
    const recomputed = decompose(hand, level, belief);
    expect(recomputed).not.toBe(first);
    const signatures = (list: readonly Decomposition[]): string[] =>
      list.map((decomposition) =>
        decomposition
          .map((combo) => `${combo.type}:${combo.key}`)
          .sort()
          .join('|'),
      );
    expect(signatures(recomputed)).toEqual(signatures(first));
  });

  it('贪心兜底拆法：牌张守恒、组合合法且可复现', () => {
    const level: Level = '2';
    const hand = cards(
      'S7', 'C7', 'D7', 'H7', 'S3', 'S4', 'S5', 'S6', 'S7', 'C8', 'D8', 'H8',
      'S9', 'C9', 'D10', 'SJ', 'CQ', 'SK', 'SA', 'LJ', 'BJ', 'H2',
    );
    const belief = beliefForHand(hand, level);
    const greedy = greedyDecompose(hand, level, belief);
    expect(greedy.length).toBeGreaterThan(0);
    expect(violationOf(greedy, hand, level)).toBeNull();
    // 有 4 张 7 时贪心应拆出 7 炸弹
    expect(greedy.some((combo) => combo.type === 'bomb' && comboPointOf(combo) === 7)).toBe(true);
    // 逢人配最后作为级牌单张
    expect(
      greedy.some((combo) => combo.type === 'single' && combo.wildUsed === 1 && comboPointOf(combo) === 15),
    ).toBe(true);
    // 确定性
    const again = greedyDecompose(hand, level, belief);
    expect(again.map((combo) => combo.key)).toEqual(greedy.map((combo) => combo.key));
  });
});

describe('decompose 随机 200 手 27 张牌（性能与不变量）', () => {
  it('p95 < 50ms；每个拆法牌张守恒且组合全部合法；超节点上限回退正常', () => {
    clearDecomposeCache();
    const levels: readonly Level[] = ['2', '5', '9', 'K'];
    const times: number[] = [];
    let checked = 0;

    for (let dealIdx = 0; dealIdx < 50 && checked < 200; dealIdx += 1) {
      const level = levels[dealIdx % levels.length];
      const deck = shuffle(createDeck(), mulberry32(9000 + dealIdx));
      for (let i = 0; i < 4 && checked < 200; i += 1) {
        const hand = deck.slice(i * 27, (i + 1) * 27);
        const handIds = new Set(hand.map((card) => card.id));
        const unseen = deck.filter((card) => !handIds.has(card.id));
        const belief = Belief.fromSnapshot({
          level,
          unseen,
          count: { 0: 27, 1: 27, 2: 27, 3: 27 },
        });

        const start = performance.now();
        const result = decompose(hand, level, belief);
        times.push(performance.now() - start);

        expect(result.length).toBeGreaterThan(0);
        expect(result.length).toBeLessThanOrEqual(3);
        for (const decomposition of result) {
          expect(violationOf(decomposition, hand, level)).toBeNull();
        }
        // 前 10 手额外校验“节点上限截断”回退
        if (checked < 10) {
          const limited = decompose(hand, level, belief, {
            ...DEFAULT_AI_CONFIG,
            decomposeNodeLimit: 20,
          });
          expect(limited.length).toBeGreaterThan(0);
          for (const decomposition of limited) {
            expect(violationOf(decomposition, hand, level)).toBeNull();
          }
        }
        checked += 1;
      }
    }

    expect(checked).toBe(200);
    times.sort((a, b) => a - b);
    const p95Index = Math.min(times.length - 1, Math.floor(times.length * 0.95));
    const p95 = times[p95Index];
    const p50 = times[Math.floor(times.length * 0.5)];
    console.log(
      `【M2 拆牌性能】200 手 27 张牌：p50=${p50.toFixed(1)}ms，p95=${p95.toFixed(1)}ms，` +
        `max=${times[times.length - 1].toFixed(1)}ms`,
    );
    expect(p95).toBeLessThan(50);
  }, 120_000);
});
