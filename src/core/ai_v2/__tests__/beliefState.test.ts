import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { dealCards, mulberry32 } from '../../Deck';
import { GameRound } from '../../GameRound';
import { comboFromHand, legalActions, observeRound } from '../adapter';
import { HeuristicAgent } from '../decision';
import { Belief, OTHER_SEATS } from '../belief';
import type { OtherSeat } from '../belief';
import type { Card, Observation, PlayRecord, TributeExchangeRecord } from '../types';

/** 用 ai_v2 HeuristicAgent 推进一回合（只经 adapter 只读 Observation 决策） */
function takeAiTurn(round: GameRound): void {
  const seat = round.currentTurn;
  const observation = observeRound(round, seat);
  const legal = legalActions(observation);
  const agent = new HeuristicAgent();
  const action = agent.chooseAction(observation, legal.combos, legal.canPass);
  if (action === 'pass') round.pass(seat);
  else round.play(seat, action.cards);
}

/** 用 ai_v2 推进若干步后，返回 (belief, game round, 最后一次 observation) */
function playSomeTurns(
  seed: number,
  level: '2' | '5' | '7' | '9',
  turns: number,
): { belief: Belief; round: GameRound; observation: Observation } {
  const deal = dealCards(level, mulberry32(seed));
  const round = new GameRound({
    level,
    roundNumber: 1,
    hands: deal.hands,
    firstLead: deal.markedCardOwner,
  });
  const belief = new Belief();
  for (let i = 0; i < turns && !round.isFinished; i += 1) {
    belief.update(observeRound(round, 'north'));
    takeAiTurn(round);
  }
  const observation = observeRound(round, 'north');
  belief.update(observation);
  return { belief, round, observation };
}

describe('Belief.update 增量记牌', () => {
  it('开局：unseen = 108 − 27 = 81，等于其他三家张数之和', () => {
    const deal = dealCards('2', mulberry32(1001));
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const observation = observeRound(round, 'north');
    const belief = new Belief().update(observation);

    expect(belief.unseenSize).toBe(108 - 27);
    expect(belief.unseenSize).toBe(81);
    expect(observation.handCounts[1] + observation.handCounts[2] + observation.handCounts[3]).toBe(
      81,
    );
    expect(belief.unseenSize).toBe(
      observation.handCounts[1] + observation.handCounts[2] + observation.handCounts[3],
    );

    for (const seat of [1, 2, 3] as const) {
      expect(belief.countOf(seat)).toBe(27);
      expect(belief.knownOf(seat)).toHaveLength(0);
    }
    // unseen 里不含自己的手牌
    const myIds = new Set(observation.hand.map((card) => card.id));
    expect(belief.unseenCards().some((card) => myIds.has(card.id))).toBe(false);
  });

  it('update 原地更新并返回自身；每回合满足 unseen = 108 − 手牌 − 已打出 − 已知贡牌', () => {
    const deal = dealCards('5', mulberry32(2025));
    const round = new GameRound({
      level: '5',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const belief = new Belief();
    let steps = 0;

    while (!round.isFinished && steps < 400) {
      const observation = observeRound(round, 'north');
      expect(belief.update(observation)).toBe(belief); // 原地修改并返回 this

      const playedIds = new Set<string>();
      let playedCount = 0;
      for (const record of observation.playHistory) {
        if (!record.combo) continue;
        playedCount += record.combo.size;
        for (const card of record.combo.cards) playedIds.add(card.id);
      }
      const knownCount =
        belief.knownOf(1).length + belief.knownOf(2).length + belief.knownOf(3).length;

      expect(belief.unseenSize).toBe(108 - observation.hand.length - playedCount - knownCount);
      expect(belief.unseenSize + knownCount).toBe(
        observation.handCounts[1] + observation.handCounts[2] + observation.handCounts[3],
      );
      const myIds = new Set(observation.hand.map((card) => card.id));
      const leaked = belief
        .unseenCards()
        .find((card) => myIds.has(card.id) || playedIds.has(card.id));
      expect(leaked).toBeUndefined();

      takeAiTurn(round);
      steps += 1;
    }
    expect(steps).toBeGreaterThan(10);
    expect(round.isFinished).toBe(true);
  });

  it('中途新建的 Belief 与增量维护的 Belief 状态完全一致', () => {
    const { belief: incremental, observation } = playSomeTurns(303, '9', 30);
    const fresh = new Belief().update(observation);

    expect(fresh.unseenSize).toBe(incremental.unseenSize);
    expect(fresh.unseenCards().map((card) => card.id).sort()).toEqual(
      incremental.unseenCards().map((card) => card.id).sort(),
    );
    for (const seat of [1, 2, 3] as const) {
      expect(fresh.countOf(seat)).toBe(incremental.countOf(seat));
      expect(fresh.knownOf(seat).map((card) => card.id).sort()).toEqual(
        incremental.knownOf(seat).map((card) => card.id).sort(),
      );
    }
  });
});

describe('Belief 处理进还贡（known 记录）', () => {
  it('贡牌牌面公开：移出 unseen 并记入接收者 known；被打出后从 known 移除且不重复扣 unseen', () => {
    const deal = dealCards('2', mulberry32(77));
    const tributeCard = deal.hands.east[0]; // 东家(相对 1)进给南家(相对 2)
    const returnCard = deal.hands.south[0]; // 南家(相对 2)还给东家(相对 1)
    const exchanges: TributeExchangeRecord[] = [
      { kind: 'tribute', from: 1, to: 2, card: tributeCard },
      { kind: 'return', from: 2, to: 1, card: returnCard },
    ];
    const observation: Observation = {
      hand: deal.hands.north,
      handCounts: { 0: 27, 1: 26, 2: 28, 3: 27 },
      playHistory: [],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level: '2',
      tribute: { mode: 'single', resisted: false, firstLead: 1, exchanges },
    };
    const belief = new Belief().update(observation);

    // 108 − 27(自己手牌) − 2(两张已知贡牌) = 79
    expect(belief.unseenSize).toBe(79);
    expect(belief.knownOf(2).map((card) => card.id)).toEqual([tributeCard.id]);
    expect(belief.knownOf(1).map((card) => card.id)).toEqual([returnCard.id]);
    expect(belief.unseenSize + 2).toBe(
      observation.handCounts[1] + observation.handCounts[2] + observation.handCounts[3],
    );

    // 座位 2 打出那张贡牌：从 known 移除；unseen 仍为 79（它此前已从 unseen 扣除）
    const playedCombo = comboFromHand(evaluate([tributeCard], '2')!, '2');
    const history: PlayRecord[] = [
      { seat: 2, combo: playedCombo, remaining: 27, leading: true },
    ];
    belief.update({
      ...observation,
      playHistory: history,
      handCounts: { 0: 27, 1: 26, 2: 27, 3: 27 },
    });
    expect(belief.knownOf(2)).toHaveLength(0);
    expect(belief.unseenSize).toBe(79);
    expect(belief.unseenSize + belief.knownOf(1).length).toBe(26 + 27 + 27);
  });

  it('自己收到的贡牌已在手牌里：不计入 known，unseen 不含它', () => {
    const deal = dealCards('2', mulberry32(78));
    const received = deal.hands.east[0];
    const handAfterTribute = [...deal.hands.north, received];
    const observation: Observation = {
      hand: handAfterTribute,
      handCounts: { 0: 28, 1: 26, 2: 27, 3: 27 },
      playHistory: [],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level: '2',
      tribute: {
        mode: 'single',
        resisted: false,
        firstLead: 1,
        exchanges: [{ kind: 'tribute', from: 1, to: 0, card: received }],
      },
    };
    const belief = new Belief().update(observation);
    expect(belief.knownOf(0)).toHaveLength(0);
    expect(belief.unseenSize).toBe(108 - 28);
    expect(belief.unseenCards().some((card) => card.id === received.id)).toBe(false);
    expect(belief.unseenSize).toBe(26 + 27 + 27);
  });
});

describe('Belief 处理 pass（软信息）', () => {
  it('对手对易压小牌 pass → 持有“最小压牌”的权重 ×0.6；对家 pass 与高牌 pass 不计', () => {
    const level = '2' as const;
    const faced4 = comboFromHand(evaluate(cards('S4'), level)!, level);
    const facedK = comboFromHand(evaluate(cards('SK'), level)!, level);
    // 合成手牌（id 不在牌库内）→ 初始化后 unseen 为完整 108 张牌库
    const base: Observation = {
      hand: cards('S3'),
      handCounts: { 0: 1, 1: 27, 2: 27, 3: 27 },
      playHistory: [
        { seat: 3, combo: faced4, remaining: 26, leading: true },
        { seat: 0, combo: null, remaining: 1, leading: false },
        { seat: 1, combo: null, remaining: 27, leading: false },
        { seat: 2, combo: null, remaining: 27, leading: false },
      ],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level,
      tribute: null,
    };
    const belief = new Belief().update(base);

    // 桌面单张 4（点数 4 ≤ softPassMaxPoint 10）；unseen 是整副牌 → 最小压牌是单张 5
    expect(belief.softWeightOf(1, '5')).toBeCloseTo(0.6, 12);
    expect(belief.softWeightOf(1, '6')).toBe(1);
    // 对家（座位 2）pass 不算对手软信息
    expect(belief.softWeightOf(2, '5')).toBe(1);
    // 出牌者（座位 3）没有 pass
    expect(belief.softWeightOf(3, '5')).toBe(1);

    // 同一位对手再次对单张 4 pass → 权重再乘 0.6 = 0.36
    belief.update({
      ...base,
      playHistory: [
        ...base.playHistory,
        { seat: 3, combo: faced4, remaining: 25, leading: true },
        { seat: 0, combo: null, remaining: 1, leading: false },
        { seat: 1, combo: null, remaining: 27, leading: false },
      ],
    });
    expect(belief.softWeightOf(1, '5')).toBeCloseTo(0.36, 12);

    // 桌面单张 K（点数 13 > 10）：对手 pass 不产生软权重
    const highBelief = new Belief().update({
      ...base,
      playHistory: [
        { seat: 3, combo: facedK, remaining: 26, leading: true },
        { seat: 1, combo: null, remaining: 27, leading: false },
      ],
    });
    expect(highBelief.softWeightOf(1, 'A')).toBe(1);
    expect(highBelief.softWeightOf(1, 'K')).toBe(1);
  });
});

interface SampleExpectation {
  readonly counts: Readonly<Record<OtherSeat, number>>;
  /** 绝不能出现在任何采样手牌里的牌（我的手牌 + 已打出的牌） */
  readonly forbidden: ReadonlySet<string>;
  /** 采样手牌允许出现的全部牌（unseen ∪ known） */
  readonly allowed: ReadonlySet<string>;
  /** 必须出现在指定玩家手里的 known 牌 */
  readonly required: Readonly<Record<OtherSeat, readonly Card[]>>;
}

/** 检查一次采样结果，返回违规描述（null 表示全部满足） */
function checkSample(
  hands: Readonly<Record<OtherSeat, readonly Card[]>>,
  expectation: SampleExpectation,
): string | null {
  const seen = new Set<string>();
  for (const seat of OTHER_SEATS) {
    if (hands[seat].length !== expectation.counts[seat]) {
      return `座位 ${seat} 张数 ${hands[seat].length} ≠ ${expectation.counts[seat]}`;
    }
    for (const card of hands[seat]) {
      if (expectation.forbidden.has(card.id)) return `分配了不该出现的牌 ${card.id}`;
      if (!expectation.allowed.has(card.id)) return `分配了 unseen/known 之外的牌 ${card.id}`;
      if (seen.has(card.id)) return `重复分配 ${card.id}`;
      seen.add(card.id);
    }
    for (const requiredCard of expectation.required[seat]) {
      if (!hands[seat].some((card) => card.id === requiredCard.id)) {
        return `known 牌 ${requiredCard.id} 不在座位 ${seat} 手里`;
      }
    }
  }
  if (seen.size !== expectation.allowed.size) {
    return `未分配完：${seen.size} ≠ ${expectation.allowed.size}`;
  }
  return null;
}

describe('Belief.sampleHiddenHands', () => {
  it('连续采样 1000 次（对局中）：三家张数正确、从不分配我手里的牌或已打出的牌', () => {
    const { belief, observation } = playSomeTurns(4040, '7', 30);
    const forbidden = new Set<string>([
      ...observation.hand.map((card) => card.id),
      ...observation.playHistory.flatMap((record) =>
        record.combo ? record.combo.cards.map((card) => card.id) : [],
      ),
    ]);
    const allowed = new Set(belief.unseenCards().map((card) => card.id));
    expect(allowed.size).toBeGreaterThan(0);

    const expectation: SampleExpectation = {
      counts: {
        1: observation.handCounts[1],
        2: observation.handCounts[2],
        3: observation.handCounts[3],
      },
      forbidden,
      allowed,
      required: { 1: [], 2: [], 3: [] },
    };

    for (let i = 0; i < 1000; i += 1) {
      const hands = belief.sampleHiddenHands(mulberry32(100000 + i));
      expect(checkSample(hands, expectation)).toBeNull();
    }
  });

  it('连续采样 1000 次（含进还贡 known）：known 里的牌总在对应玩家手里', () => {
    const deal = dealCards('2', mulberry32(6060));
    const tributeCard = deal.hands.east[0]; // 座位 2 收到
    const returnCard = deal.hands.south[0]; // 座位 1 收到
    const observation: Observation = {
      hand: deal.hands.north,
      handCounts: { 0: 27, 1: 26, 2: 28, 3: 27 },
      playHistory: [],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level: '2',
      tribute: {
        mode: 'single',
        resisted: false,
        firstLead: 1,
        exchanges: [
          { kind: 'tribute', from: 1, to: 2, card: tributeCard },
          { kind: 'return', from: 2, to: 1, card: returnCard },
        ],
      },
    };
    const belief = new Belief().update(observation);

    const forbidden = new Set(observation.hand.map((card) => card.id));
    const allowed = new Set([
      ...belief.unseenCards().map((card) => card.id),
      ...OTHER_SEATS.flatMap((seat) => belief.knownOf(seat).map((card) => card.id)),
    ]);
    expect(allowed.size).toBe(81);
    expect(belief.unseenSize).toBe(79);

    const expectation: SampleExpectation = {
      counts: { 1: 26, 2: 28, 3: 27 },
      forbidden,
      allowed,
      required: { 1: [returnCard], 2: [tributeCard], 3: [] },
    };

    for (let i = 0; i < 1000; i += 1) {
      const hands = belief.sampleHiddenHands(mulberry32(200000 + i));
      expect(checkSample(hands, expectation)).toBeNull();
    }
  });

  it('固定种子采样可复现；不同种子结果不同', () => {
    const { belief } = playSomeTurns(707, '5', 20);
    const first = belief.sampleHiddenHands(mulberry32(123));
    const repeat = belief.sampleHiddenHands(mulberry32(123));
    for (const seat of OTHER_SEATS) {
      expect(first[seat].map((card) => card.id)).toEqual(repeat[seat].map((card) => card.id));
    }
    const other = belief.sampleHiddenHands(mulberry32(124));
    const differs = OTHER_SEATS.some(
      (seat) =>
        first[seat].map((card) => card.id).join(',') !==
        other[seat].map((card) => card.id).join(','),
    );
    expect(differs).toBe(true);
  });

  it('软信息只调整采样权重：对手的“最小压牌”点数在其手牌里明显更少', () => {
    const deal = dealCards('2', mulberry32(808));
    const faced4 = comboFromHand(evaluate(cards('S4'), '2')!, '2');
    const observation: Observation = {
      hand: deal.hands.north,
      handCounts: { 0: 27, 1: 27, 2: 27, 3: 27 },
      playHistory: [
        { seat: 3, combo: faced4, remaining: 26, leading: true },
        { seat: 0, combo: null, remaining: 27, leading: false },
        { seat: 1, combo: null, remaining: 27, leading: false },
        { seat: 2, combo: null, remaining: 27, leading: false },
      ],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level: '2',
      tribute: null,
    };
    const belief = new Belief().update(observation);
    expect(belief.softWeightOf(1, '5')).toBeCloseTo(0.6, 12);

    const samples = 2000;
    let fivesSeat1 = 0;
    let fivesSeat3 = 0;
    for (let i = 0; i < samples; i += 1) {
      const hands = belief.sampleHiddenHands(mulberry32(300000 + i));
      fivesSeat1 += hands[1].filter((card) => card.rank === '5').length;
      fivesSeat3 += hands[3].filter((card) => card.rank === '5').length;
    }
    expect(fivesSeat3).toBeGreaterThan(0);
    // 座位 1 对 5 的权重 0.6、座位 3 为 1 → 座位 1 拿到的 5 应明显少于座位 3
    expect(fivesSeat1).toBeLessThan(fivesSeat3 * 0.85);
  });

  it('unseen 张数与待分配槽位不一致时抛错', () => {
    const belief = Belief.fromSnapshot({
      level: '2',
      unseen: cards('S3', 'S4'),
      count: { 0: 0, 1: 1, 2: 1, 3: 1 },
    });
    expect(() => belief.sampleHiddenHands(mulberry32(1))).toThrowError(/unseen/);
  });
});

describe('Belief.fromSnapshot 与只读视图', () => {
  it('unseen 计数按花色+点数（王按点数），known / count / level 可预置', () => {
    const knownCard = cards('S9')[0];
    const belief = Belief.fromSnapshot({
      level: '5',
      unseen: cards('S7', 'S7', 'C7', 'H5', 'LJ'),
      count: { 0: 0, 1: 2, 2: 2, 3: 2 },
      known: { 0: [], 1: [knownCard], 2: [], 3: [] },
    });
    expect(belief.level).toBe('5');
    expect(belief.unseenSize).toBe(5);
    expect(belief.unseenCount(cards('S7')[0])).toBe(2);
    expect(belief.unseenCount(cards('C7')[0])).toBe(1);
    expect(belief.unseenCount(cards('D7')[0])).toBe(0);
    expect(belief.unseenCount(cards('H5')[0])).toBe(1);
    expect(belief.unseenCount(cards('LJ')[0])).toBe(1);
    expect(belief.unseenCount(cards('BJ')[0])).toBe(0);
    expect(belief.knownOf(1).map((card) => card.id)).toEqual([knownCard.id]);
    expect(belief.countOf(1)).toBe(2);
  });
});
