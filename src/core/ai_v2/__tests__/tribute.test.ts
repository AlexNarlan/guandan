import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { returnCardOptions, tributeCardOptions } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import { bestDecomposition, handScore } from '../decompose';
import { HeuristicAgent } from '../decision';
import { chooseReturnCard, chooseTributeCard, isolationOfCard, returnScore } from '../tribute';
import type { Card, Level, Observation, Seat } from '../types';

function beliefWithUnseen(level: Level, unseenSpecs: string[]): Belief {
  return Belief.fromSnapshot({
    level,
    unseen: cards(...unseenSpecs),
    count: { 0: 27, 1: 27, 2: 27, 3: 27 },
  });
}

function makeObservation(hand: Card[], level: Level = '2'): Observation {
  const handCounts: Record<Seat, number> = { 0: hand.length, 1: 27, 2: 27, 3: 27 };
  return {
    hand,
    handCounts,
    playHistory: [],
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: [],
    level,
    tribute: null,
  };
}

describe('模块 E：进贡与还贡（规格第 5 节）', () => {
  it('进贡：同点数的多张最大牌里，选不破坏同花顺的那张（规格 §9 用例 6）', () => {
    const level: Level = '2';
    // 黑桃 9-K 同花顺 + 一张梅花 K + 小牌：最大点数 K 有两张可选
    const hand = cards('S9', 'S10', 'SJ', 'SQ', 'SK', 'CK', 'S3', 'C4');
    const spadeK = hand[4];
    const clubK = hand[5];
    const options = tributeCardOptions(hand, level);
    expect(options).toHaveLength(2); // 两张 K 都是“必须进贡的牌”候选
    expect(options.map((card) => card.rank)).toEqual(['K', 'K']);

    const belief = beliefWithUnseen(level, []);
    const chosen = chooseTributeCard(makeObservation(hand, level), options, belief);
    // 拿走梅花 K 保留黑桃同花顺 → HandScore 更高
    expect(chosen.id).toBe(clubK.id);
    const keepSf = handScore(
      bestDecomposition(
        hand.filter((c) => c.id !== clubK.id),
        level,
        belief,
      ),
      belief,
    );
    const breakSf = handScore(
      bestDecomposition(
        hand.filter((c) => c.id !== spadeK.id),
        level,
        belief,
      ),
      belief,
    );
    expect(keepSf).toBeGreaterThan(breakSf);
  });

  it('(c) 还贡：从合法集合里选对自己影响最小、最孤立的牌', () => {
    const level: Level = '2';
    // 黑桃 3-7 同花顺 + 孤立的梅花 10：还掉 C10 完全不伤牌型
    const hand = cards('S3', 'S4', 'S5', 'S6', 'S7', 'C10');
    const options = returnCardOptions(hand, level);
    expect(options).toHaveLength(6);

    const belief = beliefWithUnseen(level, []);
    const chosen = chooseReturnCard(makeObservation(hand, level), options, belief);
    expect(chosen.rank).toBe('10');
    expect(chosen.suit).toBe('clubs');

    // 还出 C10 后同花顺仍在
    const remaining = hand.filter((card) => card.id !== chosen.id);
    const afterDecomposition = bestDecomposition(remaining, level, belief);
    expect(afterDecomposition.some((combo) => combo.type === 'straightFlush')).toBe(true);

    // 校验 returnScore 公式：HandScore(hand - c) + 0.3 × isolation(c)
    const expectedScore =
      handScore(afterDecomposition, belief) + 0.3 * isolationOfCard(chosen, hand);
    expect(returnScore(chosen, hand, level, belief)).toBeCloseTo(expectedScore, 10);
    // C10 的孤立度为 2.0（无同点数、无相邻点数、无同花色近邻）→ 加分 0.6
    expect(returnScore(chosen, hand, level, belief)).toBeCloseTo(
      handScore(afterDecomposition, belief) + 0.6,
      10,
    );
    // 选中的牌在候选里 returnScore 最高
    for (const option of options) {
      expect(returnScore(chosen, hand, level, belief)).toBeGreaterThanOrEqual(
        returnScore(option, hand, level, belief) - 1e-9,
      );
    }
  });

  it('还贡并列时选点数最小的牌', () => {
    const level: Level = '2';
    // 拆掉 S9 或 C10 后剩余牌型完全相同（都是 3 个 master 组合），HandScore 并列；孤立度也并列
    const hand = cards('S9', 'C10', 'SA', 'CA', 'SK', 'CK');
    const belief = beliefWithUnseen(level, []);
    const options = returnCardOptions(hand, level);
    expect(options).toHaveLength(2);

    const s9 = options.find((card) => card.rank === '9')!;
    const c10 = options.find((card) => card.rank === '10')!;
    expect(returnScore(s9, hand, level, belief)).toBeCloseTo(
      returnScore(c10, hand, level, belief),
      10,
    );

    const chosen = chooseReturnCard(makeObservation(hand, level), options, belief);
    expect(chosen.rank).toBe('9'); // 并列取点数最小
  });

  it('isolation：没有同点数 / 相邻点数 / 同花色近邻的牌最孤立', () => {
    const hand = cards('S5', 'C5', 'S6', 'C7', 'D10');
    // S5：有对子 C5、有相邻 S6、有同花近邻 S6 → 0
    expect(isolationOfCard(hand[0], hand)).toBeCloseTo(0, 10);
    // D10：没有同点数（+1）、相邻 9/J 没有（+0.5）、同花色 ±2 内没有（+0.5）→ 2.0
    expect(isolationOfCard(hand[4], hand)).toBeCloseTo(2.0, 10);
    // C7：没有同点数（+1）；有相邻点数 S6 不加；有同花近邻 C5（±2）不加 → 1.0
    expect(isolationOfCard(hand[3], hand)).toBeCloseTo(1.0, 10);
  });

  it('还贡评分使用 AIConfig 的孤立度权重', () => {
    const level: Level = '2';
    const hand = cards('S5', 'SA', 'CA');
    const belief = beliefWithUnseen(level, []);
    const noWeight = { ...DEFAULT_AI_CONFIG, returnIsolationWeight: 0 };
    const s5 = hand[0];
    const scoreWithout = returnScore(s5, hand, level, belief, noWeight);
    const remaining = hand.filter((card) => card.id !== s5.id);
    expect(scoreWithout).toBeCloseTo(
      handScore(bestDecomposition(remaining, level, belief), belief),
      10,
    );
    expect(returnScore(s5, hand, level, belief) - scoreWithout).toBeCloseTo(
      DEFAULT_AI_CONFIG.returnIsolationWeight * isolationOfCard(s5, hand),
      10,
    );
  });

  it('HeuristicAgent.chooseTribute / chooseReturn 使用模块 E，并守卫空集合', () => {
    const level: Level = '2';
    const agent = new HeuristicAgent();

    const returnHand = cards('S3', 'S4', 'S5', 'S6', 'S7', 'C10');
    const returnObs = makeObservation(returnHand, level);
    const returned = agent.chooseReturn(returnObs, returnCardOptions(returnHand, level));
    expect(returned.rank).toBe('10');
    expect(returnCardOptions(returnHand, level)).toContain(returned);

    const tributeHand = cards('S9', 'S10', 'SJ', 'SQ', 'SK', 'CK', 'S3', 'C4');
    const tributeObs = makeObservation(tributeHand, level);
    const tributed = agent.chooseTribute(tributeObs, tributeCardOptions(tributeHand, level));
    expect(tributed.suit).toBe('clubs');
    expect(tributed.rank).toBe('K');
    expect(tributeCardOptions(tributeHand, level)).toContain(tributed);

    expect(() => agent.chooseTribute(tributeObs, [])).toThrowError();
    expect(() => agent.chooseReturn(returnObs, [])).toThrowError();
  });
});
