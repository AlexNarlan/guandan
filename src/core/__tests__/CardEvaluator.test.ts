import { describe, expect, it } from 'vitest';
import {
  BIG_JOKER_VALUE,
  BOMB_TIER,
  LEVEL_CARD_VALUE,
  NORMAL_RANKS,
  SMALL_JOKER_VALUE,
} from '../types';
import type { BombTierValue, Card, Level, NormalRank, PatternKind, Rank, Suit } from '../types';
import {
  canBeat,
  canCardsBeat,
  compareHands,
  effectiveRankValue,
  evaluate,
  evaluateAll,
  evaluateAs,
  isWildCard,
} from '../CardEvaluator';

// ---------------------------------------------------------------------------
// 测试辅助：用简写字符串构造牌
//   S/H/C/D + 点数，如 'S5' = 黑桃 5、'H10' = 红桃 10、'SA' = 黑桃 A
//   'LJ' = 小王（Little Joker），'BJ' = 大王（Big Joker）
// 每次调用生成唯一 id，可安全地重复构造相同花色点数的两张牌（两副牌）。
// ---------------------------------------------------------------------------

const SUIT_BY_PREFIX: Record<string, Suit> = {
  S: 'spades',
  H: 'hearts',
  C: 'clubs',
  D: 'diamonds',
};

let nextCardId = 0;

function parseCard(spec: string): Card {
  const id = `test-card-${nextCardId++}`;
  if (spec === 'LJ') return { id, suit: null, rank: 'smallJoker' };
  if (spec === 'BJ') return { id, suit: null, rank: 'bigJoker' };
  const suit = SUIT_BY_PREFIX[spec[0]];
  const rank = spec.slice(1) as NormalRank;
  return { id, suit, rank };
}

function cards(...specs: string[]): Card[] {
  return specs.map(parseCard);
}

interface ExpectedBest {
  kind: PatternKind;
  value: number;
  mainRank?: Rank;
  bombTier?: BombTierValue;
  length?: number;
}

/** 断言一手牌的最强解释为指定牌型，并返回该解释 */
function expectBest(specs: string[], level: Level, expected: ExpectedBest) {
  const hand = evaluate(cards(...specs), level);
  expect(hand, `[${specs.join(' ')}] 打 ${level} 应识别为 ${expected.kind}`).not.toBeNull();
  expect(hand!.kind).toBe(expected.kind);
  expect(hand!.value).toBe(expected.value);
  expect(hand!.length).toBe(expected.length ?? specs.length);
  if (expected.mainRank !== undefined) expect(hand!.mainRank).toBe(expected.mainRank);
  if (expected.bombTier !== undefined) expect(hand!.bombTier).toBe(expected.bombTier);
  return hand!;
}

/** 断言一手牌完全非法 */
function expectInvalid(specs: string[], level: Level) {
  expect(evaluate(cards(...specs), level), `[${specs.join(' ')}] 打 ${level} 应为非法牌型`).toBeNull();
  expect(evaluateAll(cards(...specs), level)).toEqual([]);
}

/** 序列位置 → 点数字符串（1 与 14 为 A） */
function seqRank(value: number): string {
  if (value === 1 || value === 14) return 'A';
  return NORMAL_RANKS[value - 2];
}

describe('基础牌型识别', () => {
  it('识别单张：普通牌、级牌、大小王', () => {
    expectBest(['S5'], '2', { kind: 'single', value: 5, mainRank: '5' });
    expectBest(['SA'], '5', { kind: 'single', value: 14, mainRank: 'A' });
    expectBest(['S5'], '5', { kind: 'single', value: LEVEL_CARD_VALUE, mainRank: '5' });
    expectBest(['H5'], '5', { kind: 'single', value: LEVEL_CARD_VALUE, mainRank: '5' });
    expectBest(['LJ'], '5', { kind: 'single', value: SMALL_JOKER_VALUE, mainRank: 'smallJoker' });
    expectBest(['BJ'], '5', { kind: 'single', value: BIG_JOKER_VALUE, mainRank: 'bigJoker' });
  });

  it('识别对子：普通对子、级牌对子、王对子', () => {
    expectBest(['S7', 'C7'], '5', { kind: 'pair', value: 7, mainRank: '7' });
    expectBest(['S5', 'C5'], '5', { kind: 'pair', value: LEVEL_CARD_VALUE, mainRank: '5' });
    expectBest(['LJ', 'LJ'], '5', { kind: 'pair', value: SMALL_JOKER_VALUE, mainRank: 'smallJoker' });
    expectBest(['BJ', 'BJ'], '5', { kind: 'pair', value: BIG_JOKER_VALUE, mainRank: 'bigJoker' });
  });

  it('识别三张：普通三张、级牌三张', () => {
    expectBest(['S7', 'C7', 'D7'], '5', { kind: 'triple', value: 7, mainRank: '7' });
    expectBest(['S5', 'C5', 'D5'], '5', { kind: 'triple', value: LEVEL_CARD_VALUE, mainRank: '5' });
  });

  it('识别三带二，并以三张的点数作为大小', () => {
    expectBest(['S7', 'C7', 'D7', 'S8', 'C8'], '2', { kind: 'fullHouse', value: 7, mainRank: '7' });
    // 级牌作三张
    expectBest(['S5', 'C5', 'D5', 'S8', 'C8'], '5', { kind: 'fullHouse', value: 15, mainRank: '5' });
    // 对子可以是两张相同的王
    expectBest(['S7', 'C7', 'D7', 'LJ', 'LJ'], '5', { kind: 'fullHouse', value: 7, mainRank: '7' });
  });

  it('识别顺子（5 张连牌，A 可作 1 或 14，级牌按自然点数）', () => {
    expectBest(['S3', 'H4', 'C5', 'D6', 'S7'], '2', { kind: 'straight', value: 7, mainRank: '7' });
    // 打 5 时 C5（非红桃级牌）在顺子中按自然点数 5 计算
    expectBest(['S3', 'H4', 'C5', 'D6', 'S7'], '5', { kind: 'straight', value: 7, mainRank: '7' });
    // A2345 是最小顺子
    expectBest(['SA', 'H3', 'C2', 'D4', 'S5'], '2', { kind: 'straight', value: 5, mainRank: '5' });
    // 10JQKA 是最大顺子
    expectBest(['S10', 'HJ', 'CQ', 'DK', 'SA'], '2', { kind: 'straight', value: 14, mainRank: 'A' });
    // 打 A 时，黑桃 A 在顺子中按自然点数 14 计算
    expectBest(['S10', 'HJ', 'CQ', 'DK', 'SA'], 'A', { kind: 'straight', value: 14, mainRank: 'A' });
  });

  it('识别连对（3 连对，6 张）', () => {
    expectBest(['S3', 'C3', 'S4', 'C4', 'S5', 'C5'], '2', {
      kind: 'consecutivePairs',
      value: 5,
      mainRank: '5',
    });
    // AA2233 是最小连对
    expectBest(['SA', 'CA', 'S2', 'C2', 'S3', 'C3'], '5', {
      kind: 'consecutivePairs',
      value: 3,
      mainRank: '3',
    });
    // QQKKAA 是最大连对
    expectBest(['SQ', 'CQ', 'SK', 'CK', 'SA', 'CA'], '5', {
      kind: 'consecutivePairs',
      value: 14,
      mainRank: 'A',
    });
  });

  it('识别钢板（2 连三张，6 张）', () => {
    expectBest(['S3', 'C3', 'D3', 'S4', 'C4', 'D4'], '2', {
      kind: 'steelPlate',
      value: 4,
      mainRank: '4',
    });
    // AAA222 是最小钢板
    expectBest(['SA', 'CA', 'DA', 'S2', 'C2', 'D2'], '5', {
      kind: 'steelPlate',
      value: 2,
      mainRank: '2',
    });
    // KKKAAA 是最大钢板
    expectBest(['SK', 'CK', 'DK', 'SA', 'CA', 'DA'], '5', {
      kind: 'steelPlate',
      value: 14,
      mainRank: 'A',
    });
  });

  it('识别普通炸弹（4 - 10 张同点数）并给出正确的炸弹等级', () => {
    const level: Level = '5';
    expectBest(['S7', 'C7', 'D7', 'H7'], level, {
      kind: 'bomb',
      value: 7,
      mainRank: '7',
      bombTier: BOMB_TIER.FOUR,
    });
    expectBest(['S7', 'S7', 'C7', 'C7', 'D7'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.FIVE,
    });
    expectBest(['S7', 'S7', 'C7', 'C7', 'D7', 'D7'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.SIX,
    });
    expectBest(['S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.SEVEN,
    });
    expectBest(['S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.EIGHT,
    });
    // 8 张自然 7 + 1 张红桃 5（逢人配）= 9 张炸；+ 两张逢人配 = 10 张炸
    expectBest(['S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7', 'H5'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.NINE,
    });
    expectBest(['S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7', 'H5', 'H5'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.TEN,
    });
    // 打 5 时 5 张 5 是级牌炸弹，点数高于 A
    expectBest(['S5', 'S5', 'C5', 'C5', 'D5'], level, {
      kind: 'bomb',
      value: LEVEL_CARD_VALUE,
      mainRank: '5',
      bombTier: BOMB_TIER.FIVE,
    });
  });

  it('识别同花顺炸弹（5 张同花连牌）', () => {
    expectBest(['S3', 'S4', 'S5', 'S6', 'S7'], '5', {
      kind: 'straightFlush',
      value: 7,
      mainRank: '7',
      bombTier: BOMB_TIER.STRAIGHT_FLUSH,
    });
    // 花色不同则不是同花顺，只能是普通顺子
    const hand = evaluate(cards('S3', 'H4', 'C5', 'D6', 'S7'), '2')!;
    expect(hand.kind).toBe('straight');
    expect(hand.bombTier).toBe(BOMB_TIER.NONE);
    expect(
      evaluateAll(cards('S3', 'H4', 'C5', 'D6', 'S7'), '2').some((h) => h.kind === 'straightFlush'),
    ).toBe(false);
  });

  it('识别天王炸（4 张王）', () => {
    expectBest(['LJ', 'LJ', 'BJ', 'BJ'], '5', {
      kind: 'jokerBomb',
      value: BIG_JOKER_VALUE,
      mainRank: 'bigJoker',
      bombTier: BOMB_TIER.JOKER,
    });
  });

  it('同花顺的 10JQKA 最大，A2345 最小', () => {
    expectBest(['S10', 'SJ', 'SQ', 'SK', 'SA'], '2', {
      kind: 'straightFlush',
      value: 14,
      mainRank: 'A',
      bombTier: BOMB_TIER.STRAIGHT_FLUSH,
    });
    expectBest(['SA', 'S2', 'S3', 'S4', 'S5'], '2', {
      kind: 'straightFlush',
      value: 5,
      mainRank: '5',
      bombTier: BOMB_TIER.STRAIGHT_FLUSH,
    });
  });
});

describe('逢人配（红桃级牌百搭）', () => {
  const level: Level = '5';

  it('只有红桃级牌是逢人配', () => {
    expect(isWildCard(parseCard('H5'), '5')).toBe(true);
    expect(isWildCard(parseCard('H2'), '2')).toBe(true);
    expect(isWildCard(parseCard('HA'), 'A')).toBe(true);
    expect(isWildCard(parseCard('H5'), '2')).toBe(false);
    expect(isWildCard(parseCard('S5'), '5')).toBe(false);
    expect(isWildCard(parseCard('C5'), '5')).toBe(false);
    expect(isWildCard(parseCard('D5'), '5')).toBe(false);
    expect(isWildCard(parseCard('LJ'), '5')).toBe(false);
    expect(isWildCard(parseCard('BJ'), '5')).toBe(false);
  });

  it('两张红桃 5 本身是级牌对子', () => {
    expectBest(['H5', 'H5'], level, { kind: 'pair', value: LEVEL_CARD_VALUE, mainRank: '5' });
    const hand = evaluate(cards('H5', 'H5'), level)!;
    expect(hand.wildAssignments).toEqual([]);
  });

  it('逢人配补齐对子与三张', () => {
    const pair = evaluate(cards('S7', 'H5'), level)!;
    expect(pair.kind).toBe('pair');
    expect(pair.value).toBe(7);
    expect(pair.mainRank).toBe('7');
    expect(pair.wildAssignments).toHaveLength(1);
    expect(pair.wildAssignments[0]).toMatchObject({
      asRank: '7',
      asSuit: null,
      card: { suit: 'hearts', rank: '5' },
    });

    expectBest(['S7', 'C7', 'H5'], level, { kind: 'triple', value: 7, mainRank: '7' });
    // 一张真 5 + 一张红桃 5 也视为级牌对子
    expectBest(['S5', 'H5'], level, { kind: 'pair', value: LEVEL_CARD_VALUE, mainRank: '5' });
  });

  it('逢人配补齐同花顺，并枚举所有窗口', () => {
    const hand = evaluate(cards('S6', 'S7', 'S8', 'S9', 'H5'), level)!;
    expect(hand.kind).toBe('straightFlush');
    expect(hand.bombTier).toBe(BOMB_TIER.STRAIGHT_FLUSH);
    expect(hand.value).toBe(10);
    expect(hand.mainRank).toBe('10');
    expect(hand.wildAssignments).toHaveLength(1);
    expect(hand.wildAssignments[0]).toMatchObject({ asRank: '10', asSuit: 'spades' });

    // 红桃 5 也可以当黑桃 5，组成 5-9 同花顺；全部同花顺解释按牌力从强到弱排列
    const flushes = evaluateAll(cards('S6', 'S7', 'S8', 'S9', 'H5'), level).filter(
      (h) => h.kind === 'straightFlush',
    );
    expect(flushes.map((h) => h.value)).toEqual([10, 9]);
    expect(flushes[1].mainRank).toBe('9');
    expect(flushes[1].wildAssignments[0]).toMatchObject({ asRank: '5', asSuit: 'spades' });
  });

  it('逢人配不能改变非百搭牌的花色，非同花只能算普通顺子', () => {
    const all = evaluateAll(cards('S6', 'S7', 'S8', 'H9', 'H5'), level);
    expect(all.some((h) => h.kind === 'straightFlush')).toBe(false);
    expect(all.every((h) => h.kind === 'straight')).toBe(true);
    expect(all[0].value).toBe(10);
  });

  it('逢人配补齐钢板', () => {
    const hand = evaluate(cards('S6', 'C6', 'D6', 'S7', 'C7', 'H5'), level)!;
    expect(hand.kind).toBe('steelPlate');
    expect(hand.value).toBe(7);
    expect(hand.mainRank).toBe('7');
    expect(hand.length).toBe(6);
    expect(hand.wildAssignments).toHaveLength(1);
    expect(hand.wildAssignments[0]).toMatchObject({ asRank: '7', asSuit: null });
  });

  it('两张逢人配补齐钢板', () => {
    // 6 6 6 + 7 + 两张红桃 5 → 666777
    const hand = evaluate(cards('S6', 'C6', 'D6', 'S7', 'H5', 'H5'), level)!;
    expect(hand.kind).toBe('steelPlate');
    expect(hand.value).toBe(7);
    expect(hand.wildAssignments.map((w) => w.asRank)).toEqual(['7', '7']);
  });
});

describe('逢人配进阶场景', () => {
  const level: Level = '5';

  it('逢人配补齐 6 张炸', () => {
    const hand = evaluate(cards('S7', 'C7', 'D7', 'H7', 'H5', 'H5'), level)!;
    expect(hand.kind).toBe('bomb');
    expect(hand.bombTier).toBe(BOMB_TIER.SIX);
    expect(hand.value).toBe(7);
    expect(hand.mainRank).toBe('7');
    expect(hand.length).toBe(6);
    expect(hand.wildAssignments.map((w) => w.asRank)).toEqual(['7', '7']);
    // 6 张 7 炸压过同花顺
    const flush = evaluate(cards('S10', 'SJ', 'SQ', 'SK', 'SA'), level)!;
    expect(canBeat(hand, flush)).toBe(true);
  });

  it('逢人配补齐 4 张炸与 5 张炸', () => {
    const four = expectBest(['S7', 'C7', 'D7', 'H5'], level, {
      kind: 'bomb',
      value: 7,
      mainRank: '7',
      bombTier: BOMB_TIER.FOUR,
    });
    expect(four.wildAssignments.map((w) => w.asRank)).toEqual(['7']);

    const five = expectBest(['S7', 'C7', 'D7', 'H7', 'H5'], level, {
      kind: 'bomb',
      value: 7,
      bombTier: BOMB_TIER.FIVE,
    });
    expect(five.wildAssignments.map((w) => w.asRank)).toEqual(['7']);
  });

  it('逢人配补齐三带二', () => {
    const hand = evaluate(cards('S7', 'C7', 'D7', 'S8', 'H5'), level)!;
    expect(hand.kind).toBe('fullHouse');
    expect(hand.value).toBe(7);
    expect(hand.wildAssignments[0]).toMatchObject({ asRank: '8', asSuit: null });
  });

  it('逢人配在顺子中补齐中间缺口', () => {
    const hand = evaluate(cards('S3', 'H4', 'C5', 'H5', 'S7'), level)!;
    expect(hand.kind).toBe('straight');
    expect(hand.value).toBe(7);
    expect(hand.wildAssignments[0]).toMatchObject({ asRank: '6', asSuit: null });
  });

  it('两张逢人配补齐连对：不能凭空组成非级牌点数的对子（与 rlcard 对齐）', () => {
    const all = evaluateAll(cards('S6', 'C6', 'S7', 'C7', 'H5', 'H5'), level);
    const pairRuns = all.filter((h) => h.kind === 'consecutivePairs');
    // 667788 需要两张逢人配当 88（非级牌对子）不合法；只剩 556677（两张逢人配当级牌对子 55）
    expect(pairRuns.map((h) => h.value)).toEqual([7]);
    expect(pairRuns[0].mainRank).toBe('7');
    expect(pairRuns[0].wildAssignments.map((w) => w.asRank)).toEqual(['5', '5']);

    // 同一组牌还能解释为钢板 666777（两张逢人配分别补 6、7）
    const plate = evaluateAs(cards('S6', 'C6', 'S7', 'C7', 'H5', 'H5'), level, 'steelPlate');
    expect(plate).not.toBeNull();
    expect(plate!.value).toBe(7);

    // 最强解释：同点数下钢板优先于连对
    const best = evaluate(cards('S6', 'C6', 'S7', 'C7', 'H5', 'H5'), level)!;
    expect(best.kind).toBe('steelPlate');
    expect(best.value).toBe(7);
  });

  it('打 A 时红桃 A 作为逢人配', () => {
    const all = evaluateAll(cards('S10', 'HJ', 'CQ', 'DK', 'HA'), 'A');
    expect(all.map((h) => h.value)).toEqual([14, 13]);
    expect(all[0].kind).toBe('straight');
    expect(all[0].mainRank).toBe('A');
    expect(all[0].wildAssignments[0]).toMatchObject({ asRank: 'A', asSuit: null });
    expect(all[1].mainRank).toBe('K');
    expect(all[1].wildAssignments[0]).toMatchObject({ asRank: '9', asSuit: null });
  });

  it('逢人配不能当作大小王', () => {
    expectInvalid(['LJ', 'H5'], level);
    expectInvalid(['BJ', 'H5'], level);
    expectInvalid(['LJ', 'BJ', 'H5'], level);
    expectInvalid(['LJ', 'LJ', 'BJ', 'H5'], level);
    // 三带二里逢人配也不能补成王对子
    expectInvalid(['S7', 'C7', 'D7', 'LJ', 'H5'], level);
  });
});

describe('逢人配多重解释：取牌型等级最高、同牌型下有效点数最大', () => {
  it('♠10 ♠J ♠Q ♠K + ♥2：既可当 9-K，也可当 10-J-Q-K-A，只保留 10JQKA 同花顺炸弹解释', () => {
    const all = evaluateAll(cards('S10', 'SJ', 'SQ', 'SK', 'H2'), '2');
    // 最强解释是同花顺炸弹：禁止降级为普通顺子，evaluateAll 只保留同花顺窗口
    const flushes = all.filter((h) => h.kind === 'straightFlush');
    const straights = all.filter((h) => h.kind === 'straight');
    expect(flushes.map((h) => h.value)).toEqual([14, 13]);
    expect(flushes.map((h) => h.mainRank)).toEqual(['A', 'K']);
    expect(straights).toEqual([]);
    expect(all.every((h) => h.bombTier === BOMB_TIER.STRAIGHT_FLUSH)).toBe(true);

    // 同花顺炸弹等级 3，且取点数最大的 10JQKA
    const best = evaluate(cards('S10', 'SJ', 'SQ', 'SK', 'H2'), '2')!;
    expect(best.kind).toBe('straightFlush');
    expect(best.bombTier).toBe(BOMB_TIER.STRAIGHT_FLUSH);
    expect(best.value).toBe(14);
    expect(best.mainRank).toBe('A');
    expect(best.wildAssignments[0]).toMatchObject({ asRank: 'A', asSuit: 'spades' });

    // 该组牌永远只能是同花顺炸弹：指定同花顺取最强窗口，指定普通顺子被禁止（返回 null）
    expect(evaluateAs(cards('S10', 'SJ', 'SQ', 'SK', 'H2'), '2', 'straightFlush')!.value).toBe(14);
    expect(evaluateAs(cards('S10', 'SJ', 'SQ', 'SK', 'H2'), '2', 'straight')).toBeNull();
  });

  it('AA + KK + ♥配：既可当 AAA 带 KK，也可当 KKK 带 AA，取三张点数更大的 AAA 带 KK', () => {
    const specs = ['SA', 'CA', 'SK', 'CK', 'H5'];
    const all = evaluateAll(cards(...specs), '5');
    const fullHouses = all.filter((h) => h.kind === 'fullHouse');
    expect(fullHouses.map((h) => h.value)).toEqual([14, 13]);
    expect(fullHouses.map((h) => h.mainRank)).toEqual(['A', 'K']);

    const best = evaluate(cards(...specs), '5')!;
    expect(best.kind).toBe('fullHouse');
    expect(best.value).toBe(14);
    expect(best.mainRank).toBe('A');
    expect(best.wildAssignments[0]).toMatchObject({ asRank: 'A', asSuit: null });

    // 指定三带二解释时仍取 AAA 带 KK，且逢人配的第二种解释（KKK 带 AA）也可被枚举到
    const asFullHouse = evaluateAs(cards(...specs), '5', 'fullHouse')!;
    expect(asFullHouse.value).toBe(14);
    expect(fullHouses[1].wildAssignments[0]).toMatchObject({ asRank: 'K', asSuit: null });
  });

  it('2 3 4 5 + ♥配：既可当 A2345，也可当 23456，取点数更大的 23456 顺子', () => {
    const specs = ['S2', 'H3', 'C4', 'D5', 'H5'];
    const all = evaluateAll(cards(...specs), '5');
    const straights = all.filter((h) => h.kind === 'straight');
    expect(straights.map((h) => h.value)).toEqual([6, 5]);
    expect(straights.map((h) => h.mainRank)).toEqual(['6', '5']);
    expect(straights[0].wildAssignments[0]).toMatchObject({ asRank: '6', asSuit: null });
    expect(straights[1].wildAssignments[0]).toMatchObject({ asRank: 'A', asSuit: null });

    const best = evaluate(cards(...specs), '5')!;
    expect(best.kind).toBe('straight');
    expect(best.value).toBe(6);
    expect(best.mainRank).toBe('6');
  });

  it('同时能配出同花顺与普通顺子时，只保留同花顺炸弹解释（禁止炸弹降级）', () => {
    // ♠5 ♠6 ♠8 ♠9 + ♥2：同花顺 ♠5-9 与普通顺子 5-9 并存，只保留同花顺炸弹
    const specs = ['S5', 'S6', 'S8', 'S9', 'H2'];
    const all = evaluateAll(cards(...specs), '2');
    expect(all.map((h) => [h.kind, h.value])).toEqual([['straightFlush', 9]]);
    const best = evaluate(cards(...specs), '2')!;
    expect(best.kind).toBe('straightFlush');
    expect(best.bombTier).toBe(BOMB_TIER.STRAIGHT_FLUSH);
    expect(best.wildAssignments[0]).toMatchObject({ asRank: '7', asSuit: 'spades' });
    expect(evaluateAs(cards(...specs), '2', 'straight')).toBeNull();
  });

  it('两张逢人配：穷举所有窗口并取最大的 10JQKA 同花顺', () => {
    // ♠10 ♠J ♠Q + 两张 ♥2：缺口 K、A 时组成最大同花顺 10-J-Q-K-A
    const specs = ['S10', 'SJ', 'SQ', 'H2', 'H2'];
    const flushes = evaluateAll(cards(...specs), '2').filter((h) => h.kind === 'straightFlush');
    expect(flushes.map((h) => h.value)).toEqual([14, 13, 12]);
    expect(flushes[0].mainRank).toBe('A');
    expect(flushes[0].wildAssignments.map((w) => w.asRank)).toEqual(['K', 'A']);

    const best = evaluate(cards(...specs), '2')!;
    expect(best.kind).toBe('straightFlush');
    expect(best.value).toBe(14);
    expect(best.mainRank).toBe('A');
  });

  it('A2345 边界：A 作 1 时逢人配补 5 组成最小的 A2345 同花顺', () => {
    const specs = ['SA', 'S2', 'S3', 'S4', 'H5'];
    const all = evaluateAll(cards(...specs), '5');
    expect(all[0].kind).toBe('straightFlush');
    expect(all[0].value).toBe(5);
    expect(all[0].mainRank).toBe('5');
    expect(all[0].wildAssignments[0]).toMatchObject({ asRank: '5', asSuit: 'spades' });
  });

  it('两张逢人配补齐连对 / 钢板时保留合法解释（非级牌对子不可凭空补齐）', () => {
    // 两张 ♥5 + 6 6 7 7：连对只剩 5-6-7（两张逢人配当级牌对 55）；钢板 666777 合法
    const specs = ['S6', 'C6', 'S7', 'C7', 'H5', 'H5'];
    const all = evaluateAll(cards(...specs), '5');
    expect(all.map((h) => [h.kind, h.value])).toEqual([
      ['steelPlate', 7],
      ['consecutivePairs', 7],
    ]);
    const best = evaluate(cards(...specs), '5')!;
    expect(best.kind).toBe('steelPlate');
    expect(best.value).toBe(7);
    expect(best.wildAssignments.map((w) => w.asRank)).toEqual(['6', '7']);
  });
});

describe('炸弹大小判定', () => {
  const level: Level = '5';

  function buildBombChain() {
    return [
      evaluate(cards('S7', 'C7', 'D7', 'H7'), level)!, // 4 张炸
      evaluate(cards('S7', 'S7', 'C7', 'C7', 'D7'), level)!, // 5 张炸
      evaluate(cards('S3', 'S4', 'S5', 'S6', 'S7'), level)!, // 同花顺
      evaluate(cards('S7', 'S7', 'C7', 'C7', 'D7', 'D7'), level)!, // 6 张炸
      evaluate(cards('S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7'), level)!, // 7 张炸
      evaluate(cards('S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7'), level)!, // 8 张炸
      evaluate(cards('S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7', 'H5'), level)!, // 9 张炸
      evaluate(cards('S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7', 'H5', 'H5'), level)!, // 10 张炸
      evaluate(cards('LJ', 'LJ', 'BJ', 'BJ'), level)!, // 天王炸
    ];
  }

  it('炸弹等级严格递增：4 张炸 < 5 张炸 < 同花顺 < 6 张炸 < 7 张炸 < 8 张炸 < 9 张炸 < 10 张炸 < 天王炸', () => {
    const chain = buildBombChain();
    expect(chain.map((h) => h.bombTier)).toEqual([
      BOMB_TIER.FOUR,
      BOMB_TIER.FIVE,
      BOMB_TIER.STRAIGHT_FLUSH,
      BOMB_TIER.SIX,
      BOMB_TIER.SEVEN,
      BOMB_TIER.EIGHT,
      BOMB_TIER.NINE,
      BOMB_TIER.TEN,
      BOMB_TIER.JOKER,
    ]);

    for (let low = 0; low < chain.length; low += 1) {
      for (let high = low + 1; high < chain.length; high += 1) {
        const smaller = chain[low];
        const bigger = chain[high];
        expect(
          canBeat(bigger, smaller),
          `炸弹等级 ${bigger.bombTier} 应压过 ${smaller.bombTier}`,
        ).toBe(true);
        expect(canBeat(smaller, bigger)).toBe(false);
        expect(compareHands(bigger, smaller)).toBe(1);
        expect(compareHands(smaller, bigger)).toBe(-1);
      }
    }
  });

  it('同花顺压 5 张炸，即使同花顺点数很小', () => {
    const lowFlush = evaluate(cards('SA', 'S2', 'S3', 'S4', 'S5'), level)!; // A2345 同花顺
    const bigFiveBomb = evaluate(cards('SA', 'SA', 'CA', 'CA', 'DA'), level)!; // 5 张 A 炸
    expect(lowFlush.kind).toBe('straightFlush');
    expect(lowFlush.value).toBe(5);
    expect(bigFiveBomb.bombTier).toBe(BOMB_TIER.FIVE);
    expect(bigFiveBomb.value).toBe(14);
    expect(canBeat(lowFlush, bigFiveBomb)).toBe(true);
    expect(canBeat(bigFiveBomb, lowFlush)).toBe(false);
  });

  it('6 张炸压同花顺，哪怕同花顺是最大的 10JQKA', () => {
    const maxFlush = evaluate(cards('S10', 'SJ', 'SQ', 'SK', 'SA'), level)!;
    const lowSixBomb = evaluate(cards('S2', 'S2', 'C2', 'C2', 'D2', 'D2'), level)!;
    expect(maxFlush.value).toBe(14);
    expect(canBeat(lowSixBomb, maxFlush)).toBe(true);
    expect(canBeat(maxFlush, lowSixBomb)).toBe(false);
  });

  it('同级炸弹比较点数，级牌炸弹大于 A 炸弹', () => {
    const levelBomb = evaluate(cards('S5', 'C5', 'D5', 'H5'), level)!; // 4 张 5（含 1 张百搭）
    const aceBomb = evaluate(cards('SA', 'CA', 'DA', 'HA'), level)!; // 4 张 A
    const kingBomb = evaluate(cards('SK', 'CK', 'DK', 'HK'), level)!; // 4 张 K
    expect(levelBomb.value).toBe(LEVEL_CARD_VALUE);
    expect(canBeat(levelBomb, aceBomb)).toBe(true);
    expect(canBeat(aceBomb, kingBomb)).toBe(true);
    expect(canBeat(kingBomb, aceBomb)).toBe(false);

    // 点数相同的同级炸弹互相压不过
    const anotherAceBomb = evaluate(cards('SA', 'CA', 'DA', 'HA'), level)!;
    expect(canBeat(aceBomb, anotherAceBomb)).toBe(false);
    expect(compareHands(aceBomb, anotherAceBomb)).toBe(0);
  });

  it('同花顺之间比较最大牌，点数相同则互相压不过', () => {
    const spades3to7 = evaluate(cards('S3', 'S4', 'S5', 'S6', 'S7'), level)!;
    const spades7toJ = evaluate(cards('S7', 'S8', 'S9', 'S10', 'SJ'), level)!;
    const diamonds3to7 = evaluate(cards('D3', 'D4', 'D5', 'D6', 'D7'), level)!;
    expect(canBeat(spades7toJ, spades3to7)).toBe(true);
    expect(canBeat(spades3to7, diamonds3to7)).toBe(false);
    expect(compareHands(spades3to7, diamonds3to7)).toBe(0);
  });

  it('带逢人配的同花顺与自然同花顺同权比较', () => {
    // 红桃 5 当黑桃 10，组成 6-10 同花顺
    const wildFlush = evaluate(cards('S6', 'S7', 'S8', 'S9', 'H5'), level)!;
    const naturalFlush = evaluate(cards('C6', 'C7', 'C8', 'C9', 'C10'), level)!;
    const spades5to9 = evaluate(cards('S5', 'S6', 'S7', 'S8', 'S9'), level)!;
    expect(wildFlush.value).toBe(10);
    expect(compareHands(wildFlush, naturalFlush)).toBe(0);
    expect(canBeat(wildFlush, naturalFlush)).toBe(false);
    expect(canBeat(wildFlush, spades5to9)).toBe(true);
  });

  it('天王炸是最大的炸弹，天王炸之间互相压不过', () => {
    const jokerBomb = evaluate(cards('LJ', 'LJ', 'BJ', 'BJ'), level)!;
    const eightBomb = evaluate(cards('SA', 'SA', 'CA', 'CA', 'DA', 'DA', 'HA', 'HA'), level)!;
    const anotherJokerBomb = evaluate(cards('LJ', 'LJ', 'BJ', 'BJ'), level)!;
    expect(canBeat(jokerBomb, eightBomb)).toBe(true);
    expect(canBeat(eightBomb, jokerBomb)).toBe(false);
    expect(canBeat(jokerBomb, anotherJokerBomb)).toBe(false);
    expect(compareHands(jokerBomb, anotherJokerBomb)).toBe(0);
  });

  it('炸弹可以压任意非炸弹，非炸弹不能压炸弹', () => {
    const fourBombOfTwo = evaluate(cards('S2', 'C2', 'D2', 'S2'), level)!;
    const singleBigJoker = evaluate(cards('BJ'), level)!;
    const pairOfLevel = evaluate(cards('S5', 'C5'), level)!;
    expect(canBeat(fourBombOfTwo, singleBigJoker)).toBe(true);
    expect(canBeat(fourBombOfTwo, pairOfLevel)).toBe(true);
    expect(canBeat(singleBigJoker, fourBombOfTwo)).toBe(false);
    expect(canBeat(pairOfLevel, fourBombOfTwo)).toBe(false);
  });

  it('打 2 时级牌炸弹 2222 大于 A 炸弹 AAAA', () => {
    const levelTwoBomb = evaluate(cards('S2', 'C2', 'D2', 'H2'), '2')!;
    const aceBomb = evaluate(cards('SA', 'CA', 'DA', 'HA'), '2')!;
    expect(levelTwoBomb.kind).toBe('bomb');
    expect(levelTwoBomb.bombTier).toBe(BOMB_TIER.FOUR);
    expect(levelTwoBomb.value).toBe(LEVEL_CARD_VALUE);
    expect(aceBomb.value).toBe(14);
    expect(canBeat(levelTwoBomb, aceBomb)).toBe(true);
    expect(canBeat(aceBomb, levelTwoBomb)).toBe(false);
  });
});

describe('非炸弹牌型的大小比较', () => {
  const level: Level = '5';

  it('单张：大王 > 小王 > 级牌 > A > K > ... > 2', () => {
    const orderedSpecs = [
      'S2',
      'S3',
      'S4',
      'S6',
      'S7',
      'S8',
      'S9',
      'S10',
      'SJ',
      'SQ',
      'SK',
      'SA',
      'S5',
      'LJ',
      'BJ',
    ];
    const hands = orderedSpecs.map((spec) => evaluate(cards(spec), level)!);
    hands.forEach((hand) => expect(hand.kind).toBe('single'));
    expect(hands[11].mainRank).toBe('A');
    expect(hands[11].value).toBe(14);
    expect(hands[12].value).toBe(LEVEL_CARD_VALUE);
    expect(hands[13].value).toBe(SMALL_JOKER_VALUE);
    expect(hands[14].value).toBe(BIG_JOKER_VALUE);

    for (let i = 0; i < hands.length - 1; i += 1) {
      expect(
        canBeat(hands[i + 1], hands[i]),
        `${orderedSpecs[i + 1]} 应大于 ${orderedSpecs[i]}`,
      ).toBe(true);
      expect(canBeat(hands[i], hands[i + 1])).toBe(false);
    }
  });

  it('对子：级牌对子大于 A 对子，王对子大于级牌对子', () => {
    const pairA = evaluate(cards('SA', 'CA'), level)!;
    const pairLevel = evaluate(cards('S5', 'C5'), level)!;
    const pairSmallJoker = evaluate(cards('LJ', 'LJ'), level)!;
    const pairBigJoker = evaluate(cards('BJ', 'BJ'), level)!;
    expect(canBeat(pairLevel, pairA)).toBe(true);
    expect(canBeat(pairSmallJoker, pairLevel)).toBe(true);
    expect(canBeat(pairBigJoker, pairSmallJoker)).toBe(true);
    expect(canBeat(pairA, pairLevel)).toBe(false);
    expect(canBeat(pairSmallJoker, pairBigJoker)).toBe(false);
  });

  it('三张比较点数，级牌三张大于 A 三张', () => {
    const tripleSix = evaluate(cards('S6', 'C6', 'D6'), level)!;
    const tripleSeven = evaluate(cards('S7', 'C7', 'D7'), level)!;
    const tripleAce = evaluate(cards('SA', 'CA', 'DA'), level)!;
    const tripleLevel = evaluate(cards('S5', 'C5', 'D5'), level)!;
    expect(canBeat(tripleSeven, tripleSix)).toBe(true);
    expect(canBeat(tripleAce, tripleSeven)).toBe(true);
    expect(canBeat(tripleLevel, tripleAce)).toBe(true);
    expect(canBeat(tripleAce, tripleLevel)).toBe(false);
  });

  it('三带二只比较三张的点数，对子大小无关', () => {
    const eightsWithThrees = evaluate(cards('S8', 'C8', 'D8', 'S3', 'C3'), level)!; // 888 带 33
    const sevensWithAces = evaluate(cards('S7', 'C7', 'D7', 'SA', 'CA'), level)!; // 777 带 AA
    expect(canBeat(eightsWithThrees, sevensWithAces)).toBe(true);
    expect(canBeat(sevensWithAces, eightsWithThrees)).toBe(false);

    // 三张相同、对子不同视为一样大
    const eightsWithAces = evaluate(cards('S8', 'C8', 'D8', 'SA', 'CA'), level)!;
    expect(canBeat(eightsWithThrees, eightsWithAces)).toBe(false);
    expect(compareHands(eightsWithThrees, eightsWithAces)).toBe(0);
  });

  it('顺子从小到大：A2345 < 23456 < ... < 10JQKA', () => {
    const straightLevel: Level = 'A';
    const suits = ['C', 'D', 'S', 'H', 'C'];
    const straights = Array.from({ length: 10 }, (_, i) => {
      const specs = suits.map((suit, k) => `${suit}${seqRank(i + 1 + k)}`);
      return evaluate(cards(...specs), straightLevel)!;
    });
    expect(straights.map((h) => h.value)).toEqual([5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    expect(straights.every((h) => h.kind === 'straight')).toBe(true);

    for (let i = 0; i < straights.length - 1; i += 1) {
      expect(canBeat(straights[i + 1], straights[i])).toBe(true);
      expect(canBeat(straights[i], straights[i + 1])).toBe(false);
    }
  });

  it('打 5 时，顺子里的 5 按自然点数 5 计算', () => {
    const straight34567 = evaluate(cards('S3', 'H4', 'C5', 'D6', 'S7'), level)!;
    const straight45678 = evaluate(cards('C4', 'D5', 'S6', 'H7', 'C8'), level)!;
    const another34567 = evaluate(cards('H3', 'D4', 'S5', 'C6', 'H7'), level)!;
    expect(straight34567.value).toBe(7);
    expect(straight45678.value).toBe(8);
    expect(canBeat(straight45678, straight34567)).toBe(true);
    // 同为 34567，即使其中包含级牌（非红桃），大小也相同
    expect(compareHands(straight34567, another34567)).toBe(0);
    expect(canBeat(straight34567, another34567)).toBe(false);
  });

  it('连对从小到大比较最大点，AA2233 最小、QQKKAA 最大', () => {
    const pairLevel: Level = 'A';
    const pairRuns = Array.from({ length: 12 }, (_, i) => {
      const specs: string[] = [];
      for (let k = 0; k < 3; k += 1) {
        const rank = seqRank(i + 1 + k);
        specs.push(`C${rank}`, `D${rank}`);
      }
      return evaluate(cards(...specs), pairLevel)!;
    });
    expect(pairRuns.map((h) => h.value)).toEqual([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    expect(pairRuns.every((h) => h.kind === 'consecutivePairs')).toBe(true);

    for (let i = 0; i < pairRuns.length - 1; i += 1) {
      expect(canBeat(pairRuns[i + 1], pairRuns[i])).toBe(true);
      expect(canBeat(pairRuns[i], pairRuns[i + 1])).toBe(false);
    }
  });

  it('钢板从小到大比较最大点，AAA222 最小、KKKAAA 最大', () => {
    const plateLevel: Level = 'A';
    const plates = Array.from({ length: 13 }, (_, i) => {
      const specs: string[] = [];
      for (let k = 0; k < 2; k += 1) {
        const rank = seqRank(i + 1 + k);
        specs.push(`C${rank}`, `D${rank}`, `S${rank}`);
      }
      return evaluate(cards(...specs), plateLevel)!;
    });
    expect(plates.map((h) => h.value)).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    expect(plates.every((h) => h.kind === 'steelPlate')).toBe(true);

    for (let i = 0; i < plates.length - 1; i += 1) {
      expect(canBeat(plates[i + 1], plates[i])).toBe(true);
      expect(canBeat(plates[i], plates[i + 1])).toBe(false);
    }
  });

  it('不同牌型（非炸弹）之间无法比较', () => {
    const pair = evaluate(cards('SA', 'CA'), level)!;
    const single = evaluate(cards('BJ'), level)!;
    const triple = evaluate(cards('S3', 'C3', 'D3'), level)!;
    const fullHouse = evaluate(cards('S7', 'C7', 'D7', 'S8', 'C8'), level)!;
    const straight = evaluate(cards('S3', 'H4', 'C5', 'D6', 'S7'), level)!;
    expect(compareHands(pair, single)).toBeNull();
    expect(canBeat(pair, single)).toBe(false);
    expect(canBeat(single, pair)).toBe(false);
    expect(canBeat(triple, pair)).toBe(false);
    expect(canBeat(fullHouse, triple)).toBe(false);
    expect(canBeat(straight, fullHouse)).toBe(false);
  });
});

describe('非法牌型拦截', () => {
  it('4 张顺子（包括 4 张同花连牌）是非法的', () => {
    expectInvalid(['S3', 'H4', 'C5', 'D6'], '2');
    expectInvalid(['S3', 'S4', 'S5', 'S6'], '2');
  });

  it('三带一、四带一、两对都是非法的', () => {
    expectInvalid(['S7', 'C7', 'D7', 'S8'], '2');
    expectInvalid(['S7', 'C7', 'D7', 'H7', 'S8'], '2');
    expectInvalid(['S7', 'C7', 'S8', 'C8'], '2');
    // 三张 + 两张不同点数的散牌也不是三带二
    expectInvalid(['S7', 'C7', 'D7', 'S8', 'C9'], '2');
  });

  it('断档的顺子 / 连对 / 钢板是非法的', () => {
    expectInvalid(['S3', 'H4', 'C6', 'D7', 'S8'], '2');
    expectInvalid(['S3', 'C3', 'S4', 'C4', 'S6', 'C6'], '2');
    expectInvalid(['S3', 'C3', 'D3', 'S5', 'C5', 'D5'], '2');
  });

  it('长度不符的连续牌型是非法的', () => {
    expectInvalid(['S3', 'H4', 'C5', 'D6', 'S7', 'C8'], '2'); // 6 张顺子
    expectInvalid(['S3', 'C3', 'S4', 'C4', 'S5', 'C5', 'S6', 'C6'], '2'); // 4 连对（8 张）
    expectInvalid(['S3', 'S4', 'S5', 'S6', 'S7', 'S8'], '5'); // 6 张同花顺
    expectInvalid(['S3', 'C3', 'D3', 'S4', 'C4', 'D4', 'S5', 'C5', 'D5'], '2'); // 3 连三张（9 张）
  });

  it('同花但非连续的 5 张牌、含重复点数的同花牌非法', () => {
    expectInvalid(['S3', 'S4', 'S5', 'S6', 'S8'], '2');
    expectInvalid(['S3', 'S3', 'S4', 'S5', 'S6'], '2');
  });

  it('含王的顺子 / 连对 / 钢板非法', () => {
    expectInvalid(['S3', 'H4', 'C5', 'D6', 'LJ'], '2');
    expectInvalid(['S10', 'HJ', 'CQ', 'DK', 'BJ'], '2');
    expectInvalid(['LJ', 'LJ', 'BJ', 'S3', 'S4', 'S5'], '2');
  });

  it('王不能组成三张或普通炸弹，两张不同的王也不是对子', () => {
    expectInvalid(['LJ', 'LJ', 'BJ'], '5');
    expectInvalid(['LJ', 'LJ', 'BJ', 'BJ', 'BJ'], '5'); // 5 张王不存在合法牌型（超过两副牌的上限也非法）
    expectInvalid(['LJ', 'BJ'], '5');
    expectInvalid(['LJ', 'LJ', 'LJ', 'LJ'], '5');
  });

  it('超过 10 张的炸弹非法', () => {
    // 两副牌同点数自然牌最多 8 张 + 两张逢人配 = 10 张；再叠一张不同点数不构成炸弹
    expectInvalid(['S7', 'S7', 'C7', 'C7', 'D7', 'D7', 'H7', 'H7', 'H5', 'H5', 'S8'], '5');
  });

  it('重复使用同一张牌、空出牌返回 null', () => {
    const card = parseCard('S5');
    expect(evaluate([card, card], '2')).toBeNull();
    expect(evaluate([], '2')).toBeNull();
    expect(evaluateAll([], '2')).toEqual([]);
  });

  it('普通牌型张数不符或点数不符时非法', () => {
    expectInvalid(['S7', 'C7', 'S8'], '2'); // 不是三张
    expectInvalid(['S7', 'S8'], '2'); // 不是对子
    // 两个不连续的三张（777999）既不是钢板也不是炸弹
    expectInvalid(['S7', 'C7', 'D7', 'S9', 'C9', 'D9'], '2');
    // 8 张不同组合的散牌
    expectInvalid(['S7', 'C7', 'D7', 'S8', 'C8', 'D8', 'S9', 'C9'], '2');
  });
});

describe('多重解释与跟牌校验', () => {
  const level: Level = '5';

  it('3 3 3 + 两张红桃 5：最强解释是 5 张 3 炸弹，禁止降级为 333 带 55 的三带二', () => {
    const specs = ['S3', 'C3', 'D3', 'H5', 'H5'];
    const all = evaluateAll(cards(...specs), level);
    expect(all.map((h) => h.kind)).toEqual(['bomb']);

    const bomb = evaluate(cards(...specs), level)!;
    expect(bomb.kind).toBe('bomb');
    expect(bomb.bombTier).toBe(BOMB_TIER.FIVE);
    expect(bomb.value).toBe(3);
    expect(bomb.wildAssignments.map((w) => w.asRank)).toEqual(['3', '3']);

    // 构成炸弹后不再提供普通非炸弹解释
    expect(evaluateAs(cards(...specs), level, 'fullHouse')).toBeNull();
    expect(evaluateAs(cards(...specs), level, 'triple')).toBeNull();
  });

  it('canCardsBeat：同牌型比点数，炸弹可以压非炸弹', () => {
    const pairOfSeven = evaluate(cards('S7', 'C7'), level)!;
    expect(canCardsBeat(cards('S8', 'H5'), pairOfSeven, level)).toBe(true); // 逢人配补成对 8
    expect(canCardsBeat(cards('S6', 'H5'), pairOfSeven, level)).toBe(false); // 对 6
    expect(canCardsBeat(cards('H5', 'H5'), pairOfSeven, level)).toBe(true); // 级牌对子
    expect(canCardsBeat(cards('S8'), pairOfSeven, level)).toBe(false); // 牌型不同
    expect(canCardsBeat(cards('S2', 'C2', 'D2', 'S2'), pairOfSeven, level)).toBe(true); // 4 张 2 炸弹

    const straight34567 = evaluate(cards('S3', 'H4', 'C5', 'D6', 'S7'), level)!;
    expect(canCardsBeat(cards('S4', 'C5', 'D6', 'H7', 'S8'), straight34567, level)).toBe(true);
    expect(canCardsBeat(cards('SA', 'S2', 'S3', 'S4', 'S5'), straight34567, level)).toBe(true); // 同花顺炸弹
    expect(canCardsBeat(cards('S5', 'C5'), straight34567, level)).toBe(false); // 对子压不了顺子
  });

  it('canCardsBeat：3 3 3 + 两张红桃 5 只能按 5 张 3 炸弹跟牌', () => {
    // 上一手：三带二 444 带 KK（点数 4）
    const previous = evaluate(cards('S4', 'C4', 'D4', 'SK', 'CK'), level)!;
    expect(previous.kind).toBe('fullHouse');
    expect(previous.value).toBe(4);

    // 3 3 3 + 两张红桃 5：最强解释是 5 张 3 炸弹，禁止降级成三带二 33355
    const candidate = cards('S3', 'C3', 'D3', 'H5', 'H5');
    expect(canCardsBeat(candidate, previous, level)).toBe(true);
    expect(evaluateAs(candidate, level, 'fullHouse')).toBeNull();
    const asBomb = evaluateAs(candidate, level, 'bomb')!;
    expect(canBeat(asBomb, previous)).toBe(true);
  });

  it('上一手为顺子时，只能用更大的顺子或炸弹压', () => {
    const straight34567 = evaluate(cards('S3', 'H4', 'C5', 'D6', 'S7'), level)!;
    expect(canCardsBeat(cards('S4', 'C5', 'D6', 'H7', 'S8'), straight34567, level)).toBe(true);
    expect(canCardsBeat(cards('SA', 'H2', 'C3', 'D4', 'S5'), straight34567, level)).toBe(false); // A2345 更小
    expect(canCardsBeat(cards('LJ'), straight34567, level)).toBe(false); // 单张大王压不了顺子
    expect(canCardsBeat(cards('S8', 'C8', 'D8', 'H8'), straight34567, level)).toBe(true); // 炸弹
  });
});

describe('辅助 API', () => {
  it('effectiveRankValue：级牌 15、小王 16、大王 17，其余取自然点数', () => {
    expect(effectiveRankValue('2', '5')).toBe(2);
    expect(effectiveRankValue('10', '5')).toBe(10);
    expect(effectiveRankValue('A', '5')).toBe(14);
    expect(effectiveRankValue('5', '5')).toBe(LEVEL_CARD_VALUE);
    expect(effectiveRankValue('smallJoker', '5')).toBe(SMALL_JOKER_VALUE);
    expect(effectiveRankValue('bigJoker', '5')).toBe(BIG_JOKER_VALUE);
  });

  it('evaluateAll 按牌力从强到弱排序，且同花顺炸弹解释优先于普通顺子', () => {
    const all = evaluateAll(cards('S6', 'S7', 'S8', 'S9', 'H5'), '5');
    expect(all.map((h) => [h.kind, h.value])).toEqual([
      ['straightFlush', 10],
      ['straightFlush', 9],
    ]);
  });

  it('evaluateAs 可按指定牌型取解释，不存在 / 被禁止的降级解释返回 null', () => {
    expect(evaluateAs(cards('S7', 'C7'), '5', 'pair')!.value).toBe(7);
    expect(evaluateAs(cards('S7', 'C7'), '5', 'triple')).toBeNull();
    expect(evaluateAs(cards('S6', 'S7', 'S8', 'S9', 'H5'), '5', 'straightFlush')!.mainRank).toBe('10');
    // 同花顺不能被指定为普通顺子
    expect(evaluateAs(cards('S6', 'S7', 'S8', 'S9', 'H5'), '5', 'straight')).toBeNull();
    // 非同花的普通顺子仍可按顺子解释
    expect(evaluateAs(cards('S6', 'H7', 'C8', 'D9', 'H5'), '5', 'straight')!.mainRank).toBe('10');
  });

  it('EvaluatedHand 保留原始牌引用与张数', () => {
    const input = cards('S3', 'H4', 'C5', 'D6', 'S7');
    const hand = evaluate(input, '5')!;
    expect(hand.length).toBe(5);
    expect(hand.cards).toHaveLength(5);
    hand.cards.forEach((card, i) => expect(card).toBe(input[i]));
    expect(hand.bombTier).toBe(BOMB_TIER.NONE);
    expect(hand.wildAssignments).toEqual([]);
  });
});
