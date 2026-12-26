import { describe, expect, it } from 'vitest';
import type { Card, Level } from '../types';
import { effectiveRankValue } from '../CardEvaluator';
import { SEATS, dealCards, formatCard, mulberry32, nextSeat, teamOf } from '../Deck';
import { determineFirstLead, selectTributeCard } from '../GameRound';
import type { RoundResult } from '../GameRound';
import {
  beginTribute,
  canResistTribute,
  completeTribute,
  defaultChoosePriorityCard,
  defaultChooseReturnCard,
  isReturnableCard,
  settleTribute,
} from '../TributeManager';
import { cards, parseCard } from './helpers';

/** 构造上一局结算结果（单贡：lastPlace 长度 1；双贡：长度 2） */
function makePrevious(
  overrides: Partial<RoundResult> & Pick<RoundResult, 'first' | 'second' | 'lastPlace'>,
): RoundResult {
  const isDouble = overrides.lastPlace.length === 2;
  const winningTeam = overrides.winningTeam ?? teamOf(overrides.first);
  return {
    roundNumber: 1,
    levelPlayed: '2',
    third: isDouble ? null : 'south',
    fourth: isDouble ? null : overrides.lastPlace[0],
    finishingOrder: isDouble
      ? [overrides.first, overrides.second]
      : [overrides.first, overrides.second, 'south'],
    winningTeam,
    upgrade: isDouble ? 3 : 2,
    isDoubleDown: isDouble,
    winnerLevelBefore: '2',
    nextLevel: '5',
    teamLevelsAfter: {
      northSouth: winningTeam === 'northSouth' ? '5' : '2',
      eastWest: winningTeam === 'eastWest' ? '5' : '2',
    },
    passedA: false,
    tributeModeForNextRound: isDouble ? 'double' : 'single',
    ...overrides,
  };
}

/** 单贡示例：头游北、二游东、三游南、末游西 */
function singlePrevious(): RoundResult {
  return makePrevious({ first: 'north', second: 'east', lastPlace: ['west'] });
}

/** 双贡示例（双下）：头游北、二游南，败方东、西 */
function doublePrevious(): RoundResult {
  return makePrevious({ first: 'north', second: 'south', lastPlace: ['east', 'west'] });
}

function handIds(hand: readonly Card[]): string[] {
  return hand.map((card) => card.id);
}

function labels(hand: readonly Card[]): string[] {
  return hand.map(formatCard);
}

describe('抗贡判定', () => {
  it('败方合计 2 张大王即可抗贡（同一人双大王或两人各一张）', () => {
    const prev = singlePrevious();
    expect(
      canResistTribute(prev, {
        north: cards('SA'),
        east: cards('SK'),
        south: cards('SQ'),
        west: cards('BJ', 'BJ', 'S3'),
      }),
    ).toBe(true);
    expect(
      canResistTribute(prev, {
        north: cards('SA'),
        east: cards('SK'),
        south: cards('SQ'),
        west: cards('BJ', 'S3'),
      }),
    ).toBe(false);

    const prevDouble = doublePrevious();
    expect(
      canResistTribute(prevDouble, {
        north: cards('SA'),
        south: cards('SK'),
        east: cards('BJ', 'S3'),
        west: cards('BJ', 'S4'),
      }),
    ).toBe(true);
    // 大王在胜方手里不算
    expect(
      canResistTribute(prevDouble, {
        north: cards('BJ', 'BJ'),
        south: cards('SK'),
        east: cards('LJ', 'S3'),
        west: cards('SA', 'S4'),
      }),
    ).toBe(false);
  });

  it('抗贡成功：免除进贡、手牌不变、上一局头游先出', () => {
    const level: Level = '5';
    const previous = singlePrevious();
    const inputHands = {
      north: cards('SA', 'S7', 'S3'),
      east: cards('SK', 'S8'),
      south: cards('SQ', 'S9'),
      west: cards('BJ', 'BJ', 'S4'),
    };
    const before = Object.fromEntries(SEATS.map((seat) => [seat, handIds(inputHands[seat])]));

    const settlement = settleTribute({ previousResult: previous, hands: inputHands, level });
    expect(settlement.resisted).toBe(true);
    expect(settlement.mode).toBe('single');
    expect(settlement.firstLead).toBe('north');
    expect(settlement.exchanges).toEqual([]);
    expect(settlement.tributeInfo).toEqual({ resisted: true, mode: 'single', offerings: [] });
    expect(settlement.summary).toContain('抗贡成功');
    for (const seat of SEATS) expect(handIds(settlement.hands[seat])).toEqual(before[seat]);
  });
});

describe('还贡牌规则与默认策略', () => {
  it('isReturnableCard：≤10 的非级牌非王牌可还贡，级牌（含逢人配）与王牌不可', () => {
    expect(isReturnableCard(parseCard('S3'), '5')).toBe(true);
    expect(isReturnableCard(parseCard('S10'), '5')).toBe(true);
    expect(isReturnableCard(parseCard('S5'), '5')).toBe(false); // 级牌各花色均不可还
    expect(isReturnableCard(parseCard('H5'), '5')).toBe(false); // 逢人配
    expect(isReturnableCard(parseCard('SJ'), '5')).toBe(false);
    expect(isReturnableCard(parseCard('SA'), '5')).toBe(false);
    expect(isReturnableCard(parseCard('LJ'), '5')).toBe(false);
    expect(isReturnableCard(parseCard('BJ'), '5')).toBe(false);
  });

  it('defaultChooseReturnCard：在 ≤10 的牌中选最弱的；没有时兜底选非逢人配最小的牌', () => {
    expect(formatCard(defaultChooseReturnCard(cards('SA', 'S9', 'H5', 'S3', 'S10'), '5')!)).toBe('♠3');
    // 没有 ≤10 的牌：在非逢人配中选最小（J）
    expect(formatCard(defaultChooseReturnCard(cards('SA', 'SK', 'SQ', 'SJ'), '5')!)).toBe('♠J');
    // 绝不还逢人配
    const fromWild = defaultChooseReturnCard(cards('H5', 'SA'), '5')!;
    expect(fromWild.rank).toBe('A');
    expect(defaultChooseReturnCard([], '5')).toBeNull();
  });

  it('defaultChoosePriorityCard：在两张还贡牌中选有效点数更大的（级牌优先于 A）', () => {
    expect(formatCard(defaultChoosePriorityCard(cards('S3', 'S9'), '5'))).toBe('♠9');
    expect(formatCard(defaultChoosePriorityCard(cards('SA', 'S5'), '5'))).toBe('♠5');
  });
});

describe('单贡流程', () => {
  const level: Level = '5';

  it('末游进贡最大单张、头游还贡 ≤10、进贡者先出，手牌张数守恒', () => {
    const previous = singlePrevious();
    const north = cards('SA', 'S7', 'S3', 'H5'); // 可还牌：S7、S3（H5 逢人配、SA>10 不可还）
    const east = cards('S2', 'S9');
    const south = cards('S4', 'S10');
    const west = cards('BJ', 'H5', 'D8', 'C6'); // 除逢人配外最大：BJ

    const settlement = settleTribute({
      previousResult: previous,
      hands: { north, east, south, west },
      level,
    });

    expect(settlement.resisted).toBe(false);
    expect(settlement.mode).toBe('single');
    expect(settlement.firstLead).toBe('west');

    // 进贡：西 → 北 大王；还贡：北 → 西 ♠3（最弱的 ≤10 牌）
    expect(settlement.exchanges).toHaveLength(2);
    expect(settlement.exchanges[0]).toMatchObject({ kind: 'tribute', from: 'west', to: 'north' });
    expect(formatCard(settlement.exchanges[0].card)).toBe('大王');
    expect(settlement.exchanges[1]).toMatchObject({ kind: 'return', from: 'north', to: 'west' });
    expect(formatCard(settlement.exchanges[1].card)).toBe('♠3');

    // 手牌变化
    expect(settlement.hands.west).toHaveLength(4);
    expect(labels(settlement.hands.west)).toEqual(expect.arrayContaining(['♥5', '♦8', '♣6', '♠3']));
    expect(labels(settlement.hands.west)).not.toContain('大王');
    expect(settlement.hands.north).toHaveLength(4);
    expect(labels(settlement.hands.north)).toEqual(expect.arrayContaining(['♠A', '♠7', '♥5', '大王']));
    expect(labels(settlement.hands.north)).not.toContain('♠3');
    // 未参与的座位手牌不变
    expect(labels(settlement.hands.east)).toEqual(['♠2', '♠9']);
    expect(labels(settlement.hands.south)).toEqual(['♠4', '♠10']);

    expect(settlement.tributeInfo).toMatchObject({
      resisted: false,
      mode: 'single',
      offerings: [{ from: 'west', card: { rank: 'bigJoker' } }],
    });
    expect(settlement.summary).toContain('单贡');
    expect(settlement.summary).toContain('大王');
    expect(settlement.summary).toContain('出牌权');
  });

  it('进贡除红桃级牌外最大牌：非红桃级牌可以进贡，红桃级牌不行', () => {
    const previous = singlePrevious();
    const settlement = settleTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S6'),
        east: cards('S2'),
        south: cards('S3'),
        west: cards('S5', 'H5', 'SA'), // 打 5：S5 值 15 > SA 14，H5 逢人配不进贡
      },
      level: '5',
    });
    expect(formatCard(settlement.exchanges[0].card)).toBe('♠5');

    const wildOnly = settleTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S6'),
        east: cards('S2'),
        south: cards('S3'),
        west: cards('H5', 'H5', 'SA'), // 红桃 5 不能进贡 → 进贡 A
      },
      level: '5',
    });
    expect(formatCard(wildOnly.exchanges[0].card)).toBe('♠A');
  });

  it('可注入还贡策略（例如指定还贡 ♠A）', () => {
    const previous = singlePrevious();
    const settlement = settleTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S7', 'S3'),
        east: cards('S2'),
        south: cards('S4'),
        west: cards('BJ', 'C6'),
      },
      level,
      strategy: {
        chooseReturnCard: (hand) => hand.find((card) => card.rank === 'A') ?? null,
      },
    });
    expect(formatCard(settlement.exchanges[1].card)).toBe('♠A');
    expect(labels(settlement.hands.west)).toEqual(expect.arrayContaining(['♣6', '♠A']));
    expect(labels(settlement.hands.north)).toEqual(expect.arrayContaining(['♠7', '♠3', '大王']));
  });

  it('进贡者手中只有逢人配 + 小牌：只进贡小牌，绝不进贡逢人配', () => {
    const previous = singlePrevious();
    const settlement = settleTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'SK', 'SQ', 'SJ'),
        east: cards('S2'),
        south: cards('S4'),
        west: cards('H5', 'S3'),
      },
      level,
    });
    expect(formatCard(settlement.exchanges[0].card)).toBe('♠3');
    // 头游手中仅有刚收到的 ♠3 符合 ≤10 → 还回 ♠3（仍不会还逢人配）
    expect(formatCard(settlement.exchanges[1].card)).toBe('♠3');
    expect(labels(settlement.hands.north)).toEqual(['♠A', '♠K', '♠Q', '♠J']);
    expect(labels(settlement.hands.west)).toEqual(['♥5', '♠3']);
  });
});

describe('双贡流程（正统规矩）', () => {
  const level: Level = '5';

  it('标准规则：大牌进头游、小牌进二游；头游还牌→大贡者、二游还牌→小贡者，大贡者先出', () => {
    const previous = doublePrevious(); // 头游北、二游南，败方东、西
    const east = cards('BJ', 'S3'); // 进贡 大王（17）
    const west = cards('LJ', 'S4'); // 进贡 小王（16）
    const north = cards('SA', 'S7', 'S3'); // 收大王后可还：S7、S3
    const south = cards('SK', 'S9', 'S4'); // 收小王后可还：S9、S4

    const settlement = settleTribute({
      previousResult: previous,
      hands: { north, east, south, west },
      level,
    });

    expect(settlement.resisted).toBe(false);
    expect(settlement.mode).toBe('double');
    expect(settlement.firstLead).toBe('east'); // 进贡大牌者先出

    // 进贡：东→北 大王；西→南 小王
    expect(settlement.exchanges).toHaveLength(4);
    expect(settlement.exchanges[0]).toMatchObject({ kind: 'tribute', from: 'east', to: 'north' });
    expect(formatCard(settlement.exchanges[0].card)).toBe('大王');
    expect(settlement.exchanges[1]).toMatchObject({ kind: 'tribute', from: 'west', to: 'south' });
    expect(formatCard(settlement.exchanges[1].card)).toBe('小王');

    // 标准规则：头游北还 ♠3 → 大贡者东；二游南还 ♠4 → 小贡者西（不可挑牌）
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'north', to: 'east' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♠3');
    expect(settlement.exchanges[3]).toMatchObject({ kind: 'return', from: 'south', to: 'west' });
    expect(formatCard(settlement.exchanges[3].card)).toBe('♠4');

    // 手牌张数守恒且内容正确：东收北的 ♠3（与自留 ♠3 同点），西收南的 ♠4
    expect(labels(settlement.hands.east).sort()).toEqual(['♠3', '♠3'].sort());
    expect(labels(settlement.hands.west).sort()).toEqual(['♠4', '♠4'].sort());
    expect(labels(settlement.hands.north).sort()).toEqual(['♠A', '♠7', '大王'].sort());
    expect(labels(settlement.hands.south).sort()).toEqual(['♠K', '♠9', '小王'].sort());

    expect(settlement.tributeInfo).toMatchObject({
      resisted: false,
      mode: 'double',
      offerings: [
        { from: 'east', card: { rank: 'bigJoker' } },
        { from: 'west', card: { rank: 'smallJoker' } },
      ],
    });
    expect(settlement.summary).toContain('双贡');
    expect(settlement.summary).not.toContain('优先选择权');
    expect(settlement.summary).toContain('进贡大牌者');
  });

  it('两张进贡牌点数相同：头游下家进给头游，且头游下家先出', () => {
    const previous = doublePrevious(); // 头游北 → 下家东
    const east = cards('SA', 'S3');
    const west = cards('CA', 'S4'); // 与东同为 A 点
    const north = cards('SK', 'S6');
    const south = cards('SQ', 'S7');

    const settlement = settleTribute({
      previousResult: previous,
      hands: { north, east, south, west },
      level,
    });

    expect(settlement.firstLead).toBe('east'); // 头游（北）的下家
    expect(settlement.exchanges[0]).toMatchObject({ kind: 'tribute', from: 'east', to: 'north' });
    expect(settlement.exchanges[1]).toMatchObject({ kind: 'tribute', from: 'west', to: 'south' });
    // 标准规则：北（头游）还 ♠6 → 东（大贡者），南（二游）还 ♠7 → 西（小贡者）
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'north', to: 'east' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♠6');
    expect(settlement.exchanges[3]).toMatchObject({ kind: 'return', from: 'south', to: 'west' });
    expect(formatCard(settlement.exchanges[3].card)).toBe('♠7');
    expect(labels(settlement.hands.east).sort()).toEqual(['♠3', '♠6'].sort());
    expect(labels(settlement.hands.west).sort()).toEqual(['♠4', '♠7'].sort());

    // 与 determineFirstLead 的平点规则一致
    expect(
      determineFirstLead({
        roundNumber: 2,
        level,
        previousResult: previous,
        tribute: settlement.tributeInfo,
      }),
    ).toBe('east');
    expect(nextSeat('north')).toBe('east');
  });

  it('头游为东时，平点情况下由东的下家（南）先出并进给头游', () => {
    const previous = makePrevious({ first: 'east', second: 'west', lastPlace: ['north', 'south'] });
    const north = cards('SA', 'S6');
    const south = cards('CA', 'S7');
    const east = cards('SK', 'S8');
    const west = cards('SQ', 'S9');

    const settlement = settleTribute({
      previousResult: previous,
      hands: { north, east, south, west },
      level,
    });
    expect(nextSeat('east')).toBe('south');
    expect(settlement.firstLead).toBe('south');
    expect(settlement.exchanges[0]).toMatchObject({ kind: 'tribute', from: 'south', to: 'east' });
    expect(settlement.exchanges[1]).toMatchObject({ kind: 'tribute', from: 'north', to: 'west' });
    // 标准规则：东（头游）还 ♠8 → 南（大贡者），西（二游）还 ♠9 → 北（小贡者）
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'east', to: 'south' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♠8');
    expect(settlement.exchanges[3]).toMatchObject({ kind: 'return', from: 'west', to: 'north' });
    expect(formatCard(settlement.exchanges[3].card)).toBe('♠9');
  });

  it('标准规则下忽略 choosePriorityCard（进贡方不能挑牌），并拒绝未开开关的 priorityCard', () => {
    const previous = doublePrevious();
    const hands = {
      north: cards('SA', 'S7', 'S3'),
      east: cards('BJ', 'S3'),
      south: cards('SK', 'S9', 'S4'),
      west: cards('LJ', 'S4'),
    };
    const context = beginTribute({ previousResult: previous, hands, level });
    const settlement = completeTribute(context, {}, {
      // 即便注入“选较小牌”的挑牌策略，标准规则也不会调用它
      choosePriorityCard: (options, lv) =>
        [...options].sort(
          (a, b) => effectiveRankValue(a.rank, lv) - effectiveRankValue(b.rank, lv),
        )[0],
    });
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'north', to: 'east' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♠3');
    expect(settlement.exchanges[3]).toMatchObject({ kind: 'return', from: 'south', to: 'west' });
    expect(formatCard(settlement.exchanges[3].card)).toBe('♠4');
    expect(settlement.summary).not.toContain('优先选择权');

    // 显式传 priorityCard 但未开 priorityPick 开关 → 视为误用，直接报错
    expect(() =>
      completeTribute(context, {
        priorityCard: context.hands.north.find((card) => card.rank === '3') ?? null,
      }),
    ).toThrow(/标准规则下双贡不允许优先挑选/);
  });

  it('地方变体（priorityPick=true）：可注入优先挑选策略，大贡者也可选择较小的还贡牌', () => {
    const previous = doublePrevious();
    const context = beginTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S7', 'S3'),
        east: cards('BJ', 'S3'),
        south: cards('SK', 'S9', 'S4'),
        west: cards('LJ', 'S4'),
      },
      level,
    });
    const settlement = completeTribute(context, { priorityPick: true }, {
      choosePriorityCard: (options, lv) =>
        [...options].sort(
          (a, b) => effectiveRankValue(a.rank, lv) - effectiveRankValue(b.rank, lv),
        )[0],
    });
    // 东选择较小的 ♠3（来自北），西拿 ♠4（来自南）
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'north', to: 'east' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♠3');
    expect(settlement.exchanges[3]).toMatchObject({ kind: 'return', from: 'south', to: 'west' });
    expect(formatCard(settlement.exchanges[3].card)).toBe('♠4');
    expect(settlement.summary).toContain('优先选择权');
  });

  it('地方变体（priorityPick=true）：优先挑选策略可读取进贡大牌者当前手牌（供试算整手估值）', () => {
    const previous = doublePrevious();
    const context = beginTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S7', 'S3'),
        east: cards('BJ', 'S3'),
        south: cards('SK', 'S9', 'S4'),
        west: cards('LJ', 'S4'),
      },
      level,
    });
    let seenHand: readonly Card[] | undefined;
    const settlement = completeTribute(context, { priorityPick: true }, {
      choosePriorityCard: (options, _lv, hand) => {
        // 复制一份快照：结算结束会给进贡大牌者补上还贡牌
        seenHand = hand ? [...hand] : undefined;
        return options[0];
      },
    });
    // 东进贡大王后手牌只剩 ♠3（还贡牌尚未收入），试算时传入的正是这份手牌
    expect(seenHand?.map(formatCard)).toEqual(['♠3']);
    // 选择了 options[0]（北还出的 ♠3）
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'north', to: 'east' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♠3');
  });

  it('双贡抗贡：败方两人各持一张大王也可免除进贡，头游先出', () => {
    const previous = doublePrevious();
    const settlement = settleTribute({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S7'),
        south: cards('SK', 'S9'),
        east: cards('BJ', 'S3'),
        west: cards('BJ', 'S4'),
      },
      level,
    });
    expect(settlement.resisted).toBe(true);
    expect(settlement.mode).toBe('double');
    expect(settlement.firstLead).toBe('north');
    expect(settlement.exchanges).toEqual([]);
  });
});

describe('真实发牌集成（108 张）与领出人一致性', () => {
  const levels: Level[] = ['2', '5', '7', 'Q', 'A'];

  it('单贡：进贡还贡后四家仍各 27 张、牌不重不漏，领出人与 determineFirstLead 一致', () => {
    const previous = singlePrevious();
    let resistedCount = 0;
    for (let seed = 1; seed <= 20; seed += 1) {
      const level = levels[seed % levels.length];
      const deal = dealCards(level, mulberry32(seed * 131));
      const settlement = settleTribute({ previousResult: previous, hands: deal.hands, level });

      for (const seat of SEATS) expect(settlement.hands[seat]).toHaveLength(27);
      const all = SEATS.flatMap((seat) => settlement.hands[seat]);
      expect(new Set(all.map((card) => card.id)).size).toBe(108);

      if (settlement.resisted) {
        resistedCount += 1;
        expect(settlement.firstLead).toBe('north');
        continue;
      }
      expect(settlement.firstLead).toBe('west');
      expect(
        determineFirstLead({
          roundNumber: 2,
          level,
          previousResult: previous,
          tribute: settlement.tributeInfo,
        }),
      ).toBe('west');
      // 进贡牌 = 末游原手牌中除逢人配外最大的一张
      const offering = settlement.tributeInfo.offerings[0];
      expect(offering.from).toBe('west');
      expect(offering.card.id).toBe(selectTributeCard(deal.hands.west, level)!.id);
      // 还贡牌 ≤10 且不是逢人配
      expect(isReturnableCard(settlement.exchanges[1].card, level)).toBe(true);
    }
    expect(resistedCount).toBeLessThan(20);
  });

  it('双贡：结算后牌张守恒，进贡牌来自败方两人且领出人符合规则', () => {
    const previous = doublePrevious();
    let resistedCount = 0;
    for (let seed = 1; seed <= 25; seed += 1) {
      const level = levels[seed % levels.length];
      const deal = dealCards(level, mulberry32(seed * 977));
      const settlement = settleTribute({ previousResult: previous, hands: deal.hands, level });

      for (const seat of SEATS) expect(settlement.hands[seat]).toHaveLength(27);
      const all = SEATS.flatMap((seat) => settlement.hands[seat]);
      expect(new Set(all.map((card) => card.id)).size).toBe(108);

      if (settlement.resisted) {
        resistedCount += 1;
        expect(settlement.firstLead).toBe('north');
        expect(settlement.exchanges).toEqual([]);
        continue;
      }
      const [big, small] = settlement.tributeInfo.offerings;
      // 两位进贡者分别来自败方东、西
      expect([big.from, small.from].sort()).toEqual(['east', 'west']);
      // 大牌进给头游、小牌进给二游
      expect(settlement.exchanges[0].to).toBe('north');
      expect(settlement.exchanges[1].to).toBe('south');
      expect(
        effectiveRankValue(big.card.rank, level),
      ).toBeGreaterThanOrEqual(effectiveRankValue(small.card.rank, level));
      // 领出人与 determineFirstLead 完全一致（含平点情况）
      expect(
        determineFirstLead({
          roundNumber: 2,
          level,
          previousResult: previous,
          tribute: settlement.tributeInfo,
        }),
      ).toBe(settlement.firstLead);
    }
    expect(resistedCount).toBeLessThan(25);
  });
});
