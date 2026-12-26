import { describe, expect, it } from 'vitest';
import type { Card, Level } from '../types';
import { formatCard, teamOf } from '../Deck';
import type { RoundResult } from '../GameRound';
import {
  beginTribute,
  completeTribute,
  previewReturnCards,
  returnableCards,
} from '../TributeManager';
import {
  confirmTributeFlow,
  createTributeFlow,
  describeExchanges,
  incomingTributeOf,
  selectTributeFlowCard,
} from '../TributeFlow';
import { cards } from './helpers';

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

function labels(hand: readonly Card[]): string[] {
  return hand.map(formatCard);
}

describe('returnableCards：合法还贡牌池', () => {
  it('正常情况只返回 ≤10 的非逢人配牌', () => {
    const hand = cards('SA', 'S9', 'H5', 'S3', 'S10');
    expect(labels(returnableCards(hand, '5'))).toEqual(['♠9', '♠3', '♠10']);
  });

  it('极端情况（全手均 > 10 / 级牌）：放开除逢人配外的全部牌可选（与 rlcard 一致）', () => {
    const hand = cards('SA', 'SK', 'SQ', 'SJ', 'H5');
    expect(labels(returnableCards(hand, '5'))).toEqual(['♠A', '♠K', '♠Q', '♠J']);
  });

  it('全是逢人配时返回其中最小的牌（不会返回空）', () => {
    const hand = cards('H5', 'H5');
    expect(returnableCards(hand, '5')).toHaveLength(2);
  });
});

describe('分步进贡：beginTribute / completeTribute', () => {
  const level: Level = '5';

  it('beginTribute 只完成进贡转移、不修改入参；completeTribute 接受人类指定的还贡牌', () => {
    const previous = makePrevious({
      first: 'south',
      second: 'north',
      third: 'east',
      fourth: 'west',
      lastPlace: ['west'],
    });
    const south = cards('SA', 'S9', 'H5', 'S3');
    const west = cards('BJ', 'C6');
    const north = cards('S2');
    const east = cards('S4');
    const inputHands = { north, south, east, west };

    const context = beginTribute({ previousResult: previous, hands: inputHands, level });
    expect(context.resisted).toBe(false);
    expect(context.returnSeats).toEqual(['south']);
    expect(context.firstLead).toBe('west');
    // 进贡：西 → 南 大王（此时尚未还贡）
    expect(context.tributeExchanges).toHaveLength(1);
    expect(formatCard(context.tributeExchanges[0].card)).toBe('大王');
    expect(labels(context.hands.south)).toEqual(expect.arrayContaining(['大王', '♠A']));
    expect(labels(context.hands.west)).toEqual(['♣6']);
    // 入参不被修改
    expect(labels(south)).toEqual(['♠A', '♠9', '♥5', '♠3']);
    expect(labels(west)).toEqual(['大王', '♣6']);

    const chosen = context.hands.south.find((card) => card.rank === '9')!;
    const settlement = completeTribute(context, { returnCards: { south: chosen } });
    expect(settlement.exchanges).toHaveLength(2);
    expect(settlement.exchanges[1]).toMatchObject({ kind: 'return', from: 'south', to: 'west' });
    expect(formatCard(settlement.exchanges[1].card)).toBe('♠9');
    expect(labels(settlement.hands.west)).toEqual(expect.arrayContaining(['♣6', '♠9']));
    expect(labels(settlement.hands.south)).not.toContain('♠9');
    expect(settlement.summary).toContain('单贡');
  });

  it('显式指定不符合规则的还贡牌（>10 或逢人配或不在手中）会抛错', () => {
    const previous = makePrevious({
      first: 'south',
      second: 'north',
      third: 'east',
      fourth: 'west',
      lastPlace: ['west'],
    });
    const context = beginTribute({
      previousResult: previous,
      hands: {
        south: cards('SA', 'S9', 'H5', 'S3'),
        west: cards('BJ', 'C6'),
        north: cards('S2'),
        east: cards('S4'),
      },
      level,
    });
    const illegalAce = context.hands.south.find((card) => card.rank === 'A')!;
    const wild = context.hands.south.find((card) => card.suit === 'hearts')!;
    const notOwned = cards('CK')[0];
    expect(() => completeTribute(context, { returnCards: { south: illegalAce } })).toThrow(
      /不符合还贡规则/,
    );
    expect(() => completeTribute(context, { returnCards: { south: wild } })).toThrow(
      /不符合还贡规则/,
    );
    expect(() => completeTribute(context, { returnCards: { south: notOwned } })).toThrow(
      /手中没有/,
    );
  });

  it('previewReturnCards 预览两位赢家的还贡牌，与默认结算一致', () => {
    const previous = makePrevious({ first: 'east', second: 'west', lastPlace: ['north', 'south'] });
    const context = beginTribute({
      previousResult: previous,
      hands: {
        south: cards('BJ', 'S3'),
        north: cards('LJ', 'S4'),
        east: cards('SA', 'S8', 'D4'),
        west: cards('SK', 'S7', 'C5'),
      },
      level,
    });
    expect(context.bigGiver).toBe('south');
    expect(context.smallGiver).toBe('north');
    const preview = previewReturnCards(context);
    expect(formatCard(preview.east!)).toBe('♦4');
    expect(formatCard(preview.west!)).toBe('♠7');

    // 标准规则：头游东的还牌 ♦4 → 大贡者南；二游西的还牌 ♠7 → 小贡者北（不可挑牌）
    const settlement = completeTribute(context, { returnCards: preview });
    expect(settlement.exchanges[2]).toMatchObject({ kind: 'return', from: 'east', to: 'south' });
    expect(formatCard(settlement.exchanges[2].card)).toBe('♦4');
    expect(settlement.exchanges[3]).toMatchObject({ kind: 'return', from: 'west', to: 'north' });
    expect(formatCard(settlement.exchanges[3].card)).toBe('♠7');
    expect(labels(settlement.hands.south)).toEqual(expect.arrayContaining(['♠3', '♦4']));
    expect(labels(settlement.hands.north)).toEqual(expect.arrayContaining(['♠4', '♠7']));

    // 标准规则不接受未开 priorityPick 开关的 priorityCard
    expect(() =>
      completeTribute(context, { returnCards: preview, priorityCard: preview.west! }),
    ).toThrow(/标准规则下双贡不允许优先挑选/);
  });
});

describe('TributeFlow：人类交互状态机', () => {
  const level: Level = '5';

  it('人类是收贡方（单贡头游）：进入 return 阶段，选择后结算并进入 summary', () => {
    const previous = makePrevious({
      first: 'south',
      second: 'north',
      third: 'east',
      fourth: 'west',
      lastPlace: ['west'],
    });
    const flow = createTributeFlow({
      previousResult: previous,
      hands: {
        south: cards('SA', 'S9', 'H5', 'S3'),
        west: cards('BJ', 'C6'),
        north: cards('S2'),
        east: cards('S4'),
      },
      level,
      roundNumber: 2,
      humanSeat: 'south',
    });
    expect(flow.stage).toBe('return');
    expect(labels(flow.options).sort()).toEqual(['♠3', '♠9'].sort());
    expect(flow.settlement).toBeNull();
    const incoming = incomingTributeOf(flow);
    expect(incoming?.from).toBe('west');
    expect(formatCard(incoming!.card)).toBe('大王');

    // 点选不合法牌无效
    const illegal = flow.context.hands.south.find((card) => card.rank === 'A')!;
    expect(selectTributeFlowCard(flow, illegal.id).selectedId).toBeNull();
    // 未选择时确认无效
    expect(confirmTributeFlow(flow)).toBe(flow);

    const chosen = flow.options.find((card) => card.rank === '9')!;
    const selected = selectTributeFlowCard(flow, chosen.id);
    expect(selected.selectedId).toBe(chosen.id);
    const done = confirmTributeFlow(selected);
    expect(done.stage).toBe('summary');
    expect(done.options).toEqual([]);
    expect(done.settlement?.exchanges[1]).toMatchObject({
      kind: 'return',
      from: 'south',
      to: 'west',
    });
    expect(formatCard(done.settlement!.exchanges[1].card)).toBe('♠9');
    expect(done.settlement?.firstLead).toBe('west');
  });

  it('人类是双贡进贡大牌者：标准规则直接进入 summary（不挑牌，头游还牌归大贡者）', () => {
    const previous = makePrevious({ first: 'east', second: 'west', lastPlace: ['north', 'south'] });
    const flow = createTributeFlow({
      previousResult: previous,
      hands: {
        south: cards('BJ', 'S3'),
        north: cards('LJ', 'S4'),
        east: cards('SA', 'S8', 'D4'),
        west: cards('SK', 'S7', 'C5'),
      },
      level,
      roundNumber: 2,
      humanSeat: 'south',
    });
    // 标准规则：人类作为大贡者没有可决策项 → 直接结算
    expect(flow.stage).toBe('summary');
    expect(flow.options).toEqual([]);
    expect(flow.settlement).not.toBeNull();

    const exchanges = flow.settlement!.exchanges;
    expect(exchanges).toHaveLength(4);
    // 东（头游）还 ♦4 → 南（大贡者）；西（二游）还 ♠7 → 北（小贡者）
    expect(exchanges[2]).toMatchObject({ kind: 'return', from: 'east', to: 'south' });
    expect(formatCard(exchanges[2].card)).toBe('♦4');
    expect(exchanges[3]).toMatchObject({ kind: 'return', from: 'west', to: 'north' });
    expect(formatCard(exchanges[3].card)).toBe('♠7');
    expect(flow.settlement!.firstLead).toBe('south');
  });

  it('人类还贡确认时沿用创建流程注入的 AI 策略（另一位赢家还贡 + 标准映射，忽略 choosePriorityCard）', () => {
    const previous = makePrevious({
      first: 'south',
      second: 'north',
      lastPlace: ['east', 'west'],
    });
    const flow = createTributeFlow({
      previousResult: previous,
      hands: {
        south: cards('SK', 'S9', 'S4'),
        north: cards('SA', 'S7', 'S3'),
        east: cards('BJ', 'S3'),
        west: cards('LJ', 'S4'),
      },
      level,
      roundNumber: 2,
      humanSeat: 'south',
      strategy: {
        // AI 二游（北）固定还 ♠7（默认策略会还最小的 ♠3）
        chooseReturnCard: (hand) => hand.find((card) => card.rank === '7') ?? null,
        // 标准规则下该回调不会被调用（若误用会挑走 ♠7，这里用它反证标准映射生效）
        choosePriorityCard: (options) =>
          options.find((card) => card.rank === '7') ?? options[0],
      },
    });
    expect(flow.stage).toBe('return');
    // 南（人类）还 ♠4
    const chosen = flow.options.find((card) => card.rank === '4')!;
    const done = confirmTributeFlow(selectTributeFlowCard(flow, chosen.id));
    expect(done.stage).toBe('summary');
    const exchanges = done.settlement!.exchanges;
    expect(exchanges.find((item) => item.kind === 'return' && item.from === 'south')?.card.rank).toBe(
      '4',
    );
    // 北（AI）按注入策略还 ♠7
    expect(exchanges.find((item) => item.kind === 'return' && item.from === 'north')?.card.rank).toBe(
      '7',
    );
    // 南是头游：南的还牌 ♠4 按标准映射归大贡者东（而非被 AI 挑牌策略改动）
    expect(exchanges.find((item) => item.kind === 'return' && item.to === 'east')?.card.rank).toBe(
      '4',
    );
    // 北是二游：北的还牌 ♠7 归小贡者西
    expect(exchanges.find((item) => item.kind === 'return' && item.to === 'west')?.card.rank).toBe(
      '7',
    );
  });

  it('全 AI 进还贡：直接进入 summary 并给出可读明细', () => {
    const previous = makePrevious({
      first: 'north',
      second: 'east',
      third: 'south',
      lastPlace: ['west'],
    });
    const flow = createTributeFlow({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S7', 'S3'),
        east: cards('S2'),
        south: cards('S4', 'S10'),
        west: cards('BJ', 'H5', 'D8', 'C6'),
      },
      level,
      roundNumber: 2,
      humanSeat: 'south',
    });
    expect(flow.stage).toBe('summary');
    expect(flow.options).toEqual([]);
    expect(flow.settlement?.resisted).toBe(false);
    expect(flow.settlement?.firstLead).toBe('west');
    const lines = describeExchanges(flow.settlement!);
    expect(lines).toHaveLength(2);
    expect(lines[0]).toContain('进贡');
    expect(lines[0]).toContain('大王');
    expect(lines[1]).toContain('还贡');
    expect(lines[1]).toContain('♠3');
  });

  it('抗贡：直接进入 summary，明细为空', () => {
    const previous = makePrevious({
      first: 'north',
      second: 'east',
      third: 'south',
      lastPlace: ['west'],
    });
    const flow = createTributeFlow({
      previousResult: previous,
      hands: {
        north: cards('SA', 'S7', 'S3'),
        east: cards('S2'),
        south: cards('S4', 'S10'),
        west: cards('BJ', 'BJ', 'C6'),
      },
      level,
      roundNumber: 2,
      humanSeat: 'south',
    });
    expect(flow.stage).toBe('summary');
    expect(flow.settlement?.resisted).toBe(true);
    expect(flow.settlement?.exchanges).toEqual([]);
    expect(describeExchanges(flow.settlement!)).toEqual([]);
  });
});
