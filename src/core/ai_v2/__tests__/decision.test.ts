import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { mulberry32 } from '../../Deck';
import { comboFromHand, comboPointOf, isBombClass, legalActions } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import {
  HeuristicAgent,
  allowBomb,
  buildContext,
  createRuleInput,
  decideAction,
  evaluateFollow,
  filterH2,
  filterH3,
  filterH4,
  filterH5,
  filterH6,
  filterH7,
  findWholeHandFinish,
  leadScore,
  passRisk,
  passScore,
  preselectFollowCandidates,
} from '../decision';
import type { RuleInput } from '../decision';
import { playDealtRound } from '../harness';
import type { Agent, Card, Combo, Level, Observation, Seat } from '../types';

// ---------------------------------------------------------------------------
// 测试辅助
// ---------------------------------------------------------------------------

function beliefWithUnseen(level: Level, unseenSpecs: string[]): Belief {
  return Belief.fromSnapshot({
    level,
    unseen: cards(...unseenSpecs),
    count: { 0: 27, 1: 27, 2: 27, 3: 27 },
  });
}

/** 用引擎判定一组牌并转成 Combo */
function comboOf(specs: string[], level: Level = '2'): Combo {
  const evaluated = evaluate(cards(...specs), level);
  if (!evaluated) throw new Error(`测试牌组不合法：${specs.join(' ')}`);
  return comboFromHand(evaluated, level);
}

/** 用给定的牌张（同一批 Card 实例，牌 id 与手牌一致）转成 Combo */
function comboFromCards(list: readonly Card[], level: Level = '2'): Combo {
  const evaluated = evaluate(list, level);
  if (!evaluated) throw new Error('测试牌组不合法');
  return comboFromHand(evaluated, level);
}

function makeObservation(params: {
  hand: Card[];
  level?: Level;
  lastPlay?: Combo | null;
  lastPlaySeat?: Seat | null;
  handCounts?: Partial<Record<Seat, number>>;
  finishedOrder?: Seat[];
}): Observation {
  const level = params.level ?? '2';
  const handCounts: Record<Seat, number> = {
    0: params.hand.length,
    1: 10,
    2: 10,
    3: 10,
    ...params.handCounts,
  };
  return {
    hand: params.hand,
    handCounts,
    playHistory: [],
    lastPlay: params.lastPlay ?? null,
    lastPlaySeat: params.lastPlaySeat ?? null,
    finishedOrder: params.finishedOrder ?? [],
    level,
    tribute: null,
  };
}

function inputFor(observation: Observation, belief: Belief): RuleInput {
  return createRuleInput(observation, belief);
}

/** 取手牌的合法动作（通过适配层，等价于 harness 传入的 legal） */
function legalOf(observation: Observation): Combo[] {
  return [...legalActions(observation).combos];
}

describe('buildContext（规格 4.1）', () => {
  const ctxBelief = beliefWithUnseen('2', []);
  it('threat 只对对手座位按阈值分级：≤1→3、≤3→2、≤6→1、其余 0；出完为 0', () => {
    const first = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 1, 2: 2, 3: 3 } }), ctxBelief,
    );
    expect(first.threat[1]).toBe(3); // 1 张
    expect(first.threat[3]).toBe(2); // 3 张（≤ 3）
    expect(first.threat[0]).toBe(0);
    expect(first.threat[2]).toBe(0);

    const mid = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 6, 2: 10, 3: 7 } }), ctxBelief,
    );
    expect(mid.threat[1]).toBe(1); // 6 → 1
    expect(mid.threat[3]).toBe(0); // 7 → 0

    const finished = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 0, 2: 10, 3: 3 } }), ctxBelief,
    );
    expect(finished.threat[1]).toBe(0);
    expect(finished.threat[3]).toBe(2);
  });

  it('partnerLow / endgame / mode', () => {
    const partnerLow = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 10, 2: 3, 3: 10 } }), ctxBelief,
    );
    expect(partnerLow.partnerLow).toBe(true);
    expect(partnerLow.mode).toBe('Normal');
    expect(partnerLow.role).toBeNull();

    const partnerNotLow = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 10, 2: 4, 3: 10 } }), ctxBelief,
    );
    expect(partnerNotLow.partnerLow).toBe(false);

    // 各家剩余张数之和 = 28 → endgame
    const totalEndgame = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 0: 10, 1: 6, 2: 6, 3: 6 } }), ctxBelief,
    );
    expect(totalEndgame.endgame).toBe(true);
    // 总和 29 且最小 6 → 非残局
    const notEndgame = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 0: 10, 1: 6, 2: 6, 3: 7 } }), ctxBelief,
    );
    expect(notEndgame.endgame).toBe(false);
    // 任一家 ≤ 4 → endgame
    const seatEndgame = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 0: 20, 1: 9, 2: 9, 3: 4 } }), ctxBelief,
    );
    expect(seatEndgame.endgame).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 规格第 9 节用例 1 ~ 4
// ---------------------------------------------------------------------------

describe('规格第 9 节验收用例（1 ~ 4）', () => {
  it('用例1：能一手出完，且那手压的是对家 → 出（H1，即使是对家也出炸弹）', () => {
    const level: Level = '2';
    const hand = cards('S10', 'C10', 'D10', 'H10'); // 4 张 10 炸弹：一手出完
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S9'], level),
      lastPlaySeat: 2, // 对家出的单张 9
      handCounts: { 1: 10, 2: 10, 3: 10 },
    });
    const belief = beliefWithUnseen(level, ['S3', 'C4']);
    const legal = legalOf(obs);
    expect(legal.length).toBeGreaterThan(1); // 既有单张 10 也有炸弹

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.type).toBe('bomb');
    expect(action.size).toBe(4);
    expect(decision.reason).toContain('H1');
  });

  it('用例2：对家出单张 9，下家、上家都 pass，我有单张 10 → pass', () => {
    const level: Level = '2';
    const hand = cards('S10', 'S3', 'C4'); // 只有单张 10 能压 9
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S9'], level),
      lastPlaySeat: 2, // 对家
      handCounts: { 1: 10, 2: 10, 3: 10 },
    });
    const belief = beliefWithUnseen(level, ['S5', 'C6', 'D7']);
    const legal = legalOf(obs);
    expect(legal.length).toBeGreaterThan(0);

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).toBe('pass');
    expect(decision.reason).toContain('H4');
  });

  it('用例3：对手只剩 1 张，我领出，手里有单 3 和对 5 → 不领单 3，领对 5', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C5', 'D5');
    const obs = makeObservation({
      hand,
      level,
      handCounts: { 1: 1, 2: 10, 3: 10 }, // 下家只剩 1 张
    });
    // unseen 有 4/5/6/7：单张 3 会被压（非 master）→ H2 禁止领出
    const belief = beliefWithUnseen(level, ['S4', 'C5', 'D6', 'S7']);
    const legal = legalOf(obs);

    const decision = decideAction(obs, legal, false, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.type).toBe('pair');
    expect(action.cards.map((card) => card.rank)).toEqual(['5', '5']);
    expect(decision.reason).toContain('lead');
  });

  it('用例4：对手出单张 5，我有炸弹但其余只是几张小牌、对手剩 10 张 → 不炸', () => {
    const level: Level = '2';
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3', 'C4', 'D6', 'S7', 'C8');
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S5'], level),
      lastPlaySeat: 1, // 下家（对手）
      handCounts: { 1: 10, 2: 10, 3: 10 },
    });
    const belief = beliefWithUnseen(level, ['S10', 'CJ', 'DQ', 'SK', 'SA', 'S5']);
    const legal = legalOf(obs);
    const bomb = legal.find((combo) => isBombClass(combo));
    expect(bomb).toBeDefined();

    const input = inputFor(obs, belief);
    expect(allowBomb(bomb!, input)).toBe(false);

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(isBombClass(action)).toBe(false);
    expect(action.type).toBe('single');
  });

  it('用例7：对家头游、我的手数很少、对手只剩 2 张，我在跟牌：允许炸并压住', () => {
    const level: Level = '2';
    // 4 张 9 炸弹 + 两张小牌：炸后只剩 2 手（手数很少）
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3', 'C4');
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S4'], level),
      lastPlaySeat: 1, // 下家（对手）出了单张 4
      handCounts: { 1: 2, 2: 0, 3: 10 }, // 对手只剩 2 张；对家已出完（头游）
      finishedOrder: [2], // 对家头游 → PartnerFirst
    });
    const belief = beliefWithUnseen(level, ['S5', 'C6', 'D7', 'S8']);
    const input = inputFor(obs, belief);
    expect(input.context.mode).toBe('PartnerFirst');

    const legal = legalOf(obs);
    const bomb = legal.find((combo) => isBombClass(combo));
    expect(bomb).toBeDefined();
    expect(allowBomb(bomb!, input)).toBe(true);

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(isBombClass(action)).toBe(true);
    expect(action.size).toBe(4);
    expect(decision.reason).toContain('follow');
  });
});

// ---------------------------------------------------------------------------
// 验收补充回归用例 (a) (b)
// ---------------------------------------------------------------------------

describe('验收补充回归用例', () => {
  it('回归 (a)：手里有 8 张炸弹和若干小牌，领出的不是炸弹（H7）', () => {
    const level: Level = '2';
    const hand = cards(
      'S9', 'C9', 'D9', 'H9', 'S9', 'C9', 'D9', 'H9', // 8 张 9 炸弹
      'S3', 'C4', 'D5', 'S6',
    );
    const obs = makeObservation({ hand, level, handCounts: { 1: 20, 2: 20, 3: 20 } });
    const belief = beliefWithUnseen(level, ['S7', 'C8', 'D10', 'SJ', 'CQ', 'SK']);
    const legal = legalOf(obs);

    const decision = decideAction(obs, legal, false, belief);
    const action = decision.action as Combo;
    expect(isBombClass(action)).toBe(false);
    expect(action.type).toBe('single');
    expect(comboPointOf(action)).toBe(3); // 先出最小的单张 3
    expect(decision.reason).toContain('lead');
  });

  it('回归 (b)：对手出单张 5，我有炸弹但手牌健康（S 不多于 M 加 B）→ 不炸', () => {
    const level: Level = '2';
    const hand = cards('S7', 'C7', 'D7', 'H7', 'SA', 'CK', 'DQ');
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S5'], level),
      lastPlaySeat: 1,
      handCounts: { 1: 10, 2: 10, 3: 10 },
    });
    const belief = beliefWithUnseen(level, ['S3', 'C4']); // A / K / Q 都是 master
    const input = inputFor(obs, belief);
    expect(input.profile.S).toBeLessThanOrEqual(input.profile.M + input.profile.B);

    const legal = legalOf(obs);
    const bomb = legal.find((combo) => isBombClass(combo));
    expect(bomb).toBeDefined();
    expect(allowBomb(bomb!, input)).toBe(false);

    const decision = decideAction(obs, legal, true, belief);
    // 不炸：要么 pass，要么出非炸弹牌
    if (decision.action !== 'pass') {
      expect(isBombClass(decision.action)).toBe(false);
      expect(decision.action.type).toBe('single');
    }
  });
});

// ---------------------------------------------------------------------------
// 硬规则 H1 ~ H7（每条一个独立函数）
// ---------------------------------------------------------------------------

describe('硬规则 H1 ~ H7', () => {
  it('H1：findWholeHandFinish 找到 size === 手牌张数的组合', () => {
    const hand = cards('S5', 'C5');
    const pair = comboOf(['S5', 'C5']);
    const single = comboOf(['S5']);
    expect(findWholeHandFinish([single, pair], hand)).toBe(pair);
    expect(findWholeHandFinish([single], hand)).toBeNull();
    expect(findWholeHandFinish([], [])).toBeNull();
  });

  it('H2：对手剩 1 张时禁止领出非 master 单张；多张牌型与 master 单张保留；跟牌不生效', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C5', 'D5', 'BJ');
    const belief = beliefWithUnseen(level, ['S4', 'C5', 'D6', 'S7']); // 单 3 非 master；BJ 恒 master
    const single3 = comboOf(['S3'], level);
    const pair5 = comboOf(['C5', 'D5'], level);
    const bigJoker = comboOf(['BJ'], level);

    const obs = makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 1 } });
    const kept = filterH2([single3, pair5, bigJoker], inputFor(obs, belief));
    expect(kept).not.toContain(single3);
    expect(kept).toContain(pair5);
    expect(kept).toContain(bigJoker);

    const safe = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      belief,
    );
    expect(filterH2([single3, pair5], safe)).toHaveLength(2);

    const follow = inputFor(
      makeObservation({
        hand,
        level,
        lastPlay: comboOf(['S9'], level),
        lastPlaySeat: 1,
        handCounts: { 1: 10, 2: 10, 3: 1 },
      }),
      belief,
    );
    expect(filterH2([single3], follow)).toHaveLength(1);
  });

  it('H3：对手剩 2 张时不领非 master 对子；master 对子与单张保留', () => {
    const level: Level = '2';
    const hand = cards('S5', 'C5', 'SA', 'CA', 'S3');
    const belief = beliefWithUnseen(level, ['S6', 'C6', 'S7', 'C7', 'S8', 'C8']);
    const pair5 = comboOf(['S5', 'C5'], level);
    const pairA = comboOf(['SA', 'CA'], level);
    const single3 = comboOf(['S3'], level);

    const obs = makeObservation({ hand, level, handCounts: { 1: 2, 2: 10, 3: 10 } });
    const kept = filterH3([pair5, pairA, single3], inputFor(obs, belief));
    expect(kept).not.toContain(pair5);
    expect(kept).toContain(pairA);
    expect(kept).toContain(single3);

    const safe = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      belief,
    );
    expect(filterH3([pair5], safe)).toHaveLength(1);
  });

  it('H4：对家出牌默认只能 pass；下家剩 ≤2 张时只保留 master 候选；对手出牌不过滤', () => {
    const level: Level = '2';
    const hand = cards('S10', 'S3', 'BJ');
    const belief = beliefWithUnseen(level, ['S4', 'C5', 'D6', 'S7']); // 单 10 master，单 3 非 master
    const single10 = comboOf(['S10'], level);
    const single3 = comboOf(['S3'], level);
    const lastPlay = comboOf(['S9'], level);

    const blocked = inputFor(
      makeObservation({ hand, level, lastPlay, lastPlaySeat: 2, handCounts: { 1: 5, 2: 10, 3: 10 } }),
      belief,
    );
    expect(filterH4([single10, single3], blocked)).toHaveLength(0);

    const exception = inputFor(
      makeObservation({ hand, level, lastPlay, lastPlaySeat: 2, handCounts: { 1: 2, 2: 10, 3: 10 } }),
      belief,
    );
    const kept = filterH4([single10, single3], exception);
    expect(kept).toContain(single10);
    expect(kept).not.toContain(single3);

    const opponentTable = inputFor(
      makeObservation({ hand, level, lastPlay, lastPlaySeat: 1, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      belief,
    );
    expect(filterH4([single10, single3], opponentTable)).toHaveLength(2);
  });

  it('H5：不得拆炸弹当普通牌用；整炸放行', () => {
    const level: Level = '2';
    const hand = cards('S7', 'C7', 'D7', 'H7', 'S3', 'C4');
    const belief = beliefWithUnseen(level, ['S5', 'C6', 'D8', 'S9']);
    const obs = makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 10 } });
    const input = inputFor(obs, belief);
    expect(input.profile.B).toBe(1); // 最优拆法含 7 炸弹

    const single7 = comboFromCards([hand[0]], level);
    const pair7 = comboFromCards([hand[0], hand[1]], level);
    const bomb7 = comboFromCards(hand.slice(0, 4), level);
    const single3 = comboFromCards([hand[4]], level);
    const kept = filterH5([single7, pair7, bomb7, single3], input);
    expect(kept).toContain(bomb7);
    expect(kept).toContain(single3);
    expect(kept).not.toContain(single7);
    expect(kept).not.toContain(pair7);

    // 没有炸弹时原样返回
    const noBombInput = inputFor(
      makeObservation({ hand: cards('S3', 'C4'), level, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      belief,
    );
    expect(filterH5([single3, comboFromCards([hand[5]], level)], noBombInput)).toHaveLength(2);
  });

  it('H6：不得向对家的牌打炸弹；对手出牌时炸弹保留', () => {
    const belief = beliefWithUnseen('2', ['S3']);
    const bomb = comboOf(['S7', 'C7', 'D7', 'H7']);
    const single = comboOf(['S9']);
    const partnerTable = inputFor(
      makeObservation({
        hand: cards('S9'),
        lastPlay: comboOf(['S8']),
        lastPlaySeat: 2,
      }),
      belief,
    );
    const kept = filterH6([bomb, single], partnerTable);
    expect(kept).toContain(single);
    expect(kept).not.toContain(bomb);

    const opponentTable = inputFor(
      makeObservation({
        hand: cards('S9'),
        lastPlay: comboOf(['S8']),
        lastPlaySeat: 1,
      }),
      belief,
    );
    expect(filterH6([bomb, single], opponentTable)).toHaveLength(2);
  });

  it('H7：领出时 R_left > 2 严格剔除炸弹类（手里仍有非炸牌型时不放开）；R_left ≤ 2 不剔除', () => {
    const level: Level = '2';
    const belief = beliefWithUnseen(level, ['S3', 'C4']);
    const bigHand = cards('S7', 'C7', 'D7', 'H7', 'S3', 'C4');
    const bigInput = inputFor(makeObservation({ hand: bigHand, level }), belief);
    expect(bigInput.profile.hands).toBeGreaterThan(2);
    expect(bigInput.profile.S + bigInput.profile.M).toBeGreaterThan(0);

    const bomb7 = comboOf(['S7', 'C7', 'D7', 'H7'], level);
    const bomb9 = comboOf(['S9', 'C9', 'D9', 'H9'], level);
    const single3 = comboOf(['S3'], level);

    const kept = filterH7([bomb7, single3], bigInput);
    expect(kept).toContain(single3);
    expect(kept).not.toContain(bomb7);

    // 严格禁炸：即使候选集只剩炸弹，只要手里还有非炸牌型（S + M > 0）也绝不放开炸弹
    expect(filterH7([bomb9, bomb7], bigInput)).toHaveLength(0);

    // 整手牌全是炸弹类（无任何常规牌型可领先）时才兜底取最小的炸弹类（4 炸 7 < 4 炸 9）
    const allBombsHand = cards(
      'S7', 'C7', 'D7', 'H7',
      'S9', 'C9', 'D9', 'H9',
      'S3', 'C3', 'D3', 'H3',
    );
    const allBombsInput = inputFor(makeObservation({ hand: allBombsHand, level }), belief);
    expect(allBombsInput.profile.S + allBombsInput.profile.M).toBe(0);
    expect(allBombsInput.profile.hands).toBeGreaterThan(2);
    const fallback = filterH7([bomb9, bomb7], allBombsInput);
    expect(fallback).toHaveLength(1);
    expect(fallback[0].key).toBe(bomb7.key);

    // R_left ≤ 2 时不剔除
    const smallHand = cards('S7', 'C7', 'D7', 'H7', 'S3');
    const smallInput = inputFor(makeObservation({ hand: smallHand, level }), belief);
    expect(smallInput.profile.hands).toBeLessThanOrEqual(2);
    expect(filterH7([bomb7, single3], smallInput)).toHaveLength(2);
  });
});

describe('allowBomb（规格 4.5 条件 a ~ d）', () => {
  it('条件 a：炸后 R_after ≤ 2 → 允许；非炸弹恒允许', () => {
    const level: Level = '2';
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3', 'C4');
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S5'], level),
      lastPlaySeat: 1,
      handCounts: { 1: 10, 2: 10, 3: 10 },
    });
    const belief = beliefWithUnseen(level, ['S6', 'C7', 'D8', 'SJ']);
    const input = inputFor(obs, belief);
    const bomb = comboFromCards(hand.slice(0, 4), level); // 与手牌同一批牌实例
    // 炸后剩 [3, 4] → 2 手 ≤ bombAllowAfterHands(2)
    expect(allowBomb(bomb, input)).toBe(true);
    // 非炸弹恒允许
    expect(allowBomb(comboFromCards([hand[4]], level), input)).toBe(true);
  });

  it('条件 b：对手剩 ≤3 张且炸后 S_after ≤ M_after + B_after + 1 → 允许；对手剩 10 张 → 不允许', () => {
    const level: Level = '2';
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3', 'C4', 'SA');
    // unseen 4/5/6/7：单 3、单 4 非 master；单 A master
    const belief = beliefWithUnseen(level, ['S4', 'C5', 'D6', 'S7']);
    const bomb = comboFromCards(hand.slice(0, 4), level);

    // 炸后 [3,4,A] → S=2, M=1, B=0 → 3 手（a 不满足）；S=2 ≤ M+B+1=2 ✓
    const nearInput = inputFor(
      makeObservation({
        hand,
        level,
        lastPlay: comboOf(['S5'], level),
        lastPlaySeat: 1,
        handCounts: { 1: 3, 2: 10, 3: 10 },
      }),
      belief,
    );
    expect(nearInput.profile.hands).toBeGreaterThan(2);
    expect(allowBomb(bomb, nearInput)).toBe(true);

    const farInput = inputFor(
      makeObservation({
        hand,
        level,
        lastPlay: comboOf(['S5'], level),
        lastPlaySeat: 1,
        handCounts: { 1: 10, 2: 10, 3: 10 },
      }),
      belief,
    );
    expect(allowBomb(bomb, farInput)).toBe(false);
  });

  it('条件 c：对手出 ≥5 张大牌型且我 S≥4、B≥2 → 允许；S 不足 4 → 不允许', () => {
    const level: Level = '2';
    const hand = cards(
      'S9', 'C9', 'D9', 'H9', 'S8', 'C8', 'D8', 'H8', 'S3', 'C4', 'D5', 'S6',
    );
    // unseen 6/7/10/J/Q/K：单 3、4、5、6 都非 master → S=4；两炸 → B=2（无顺子可组）
    const belief = beliefWithUnseen(level, ['S6', 'C7', 'D10', 'SJ', 'CQ', 'DK']);
    const bigCombo = comboOf(['S3', 'C4', 'D5', 'S6', 'C7'], level); // 顺子（5 张）
    expect(bigCombo.size).toBe(5);
    const bomb9 = comboFromCards(hand.slice(0, 4), level);

    const input = inputFor(
      makeObservation({
        hand,
        level,
        lastPlay: bigCombo,
        lastPlaySeat: 1,
        handCounts: { 1: 10, 2: 10, 3: 10 },
      }),
      belief,
    );
    expect(input.profile.S).toBeGreaterThanOrEqual(4);
    expect(input.profile.B).toBeGreaterThanOrEqual(2);
    expect(allowBomb(bomb9, input)).toBe(true);

    // 只有 3 张小单张 → S=3 < 4 → 条件 c 不满足，其余条件也不满足 → 不允许
    const weakerHand = cards(
      'S9', 'C9', 'D9', 'H9', 'S8', 'C8', 'D8', 'H8', 'S3', 'C4', 'D5',
    );
    const weakerInput = inputFor(
      makeObservation({
        hand: weakerHand,
        level,
        lastPlay: bigCombo,
        lastPlaySeat: 1,
        handCounts: { 1: 10, 2: 10, 3: 10 },
      }),
      belief,
    );
    expect(weakerInput.profile.S).toBeLessThan(4);
    expect(allowBomb(comboFromCards(weakerHand.slice(0, 4), level), weakerInput)).toBe(false);
  });

  it('条件 d：对家已出完且炸能降低 R → 允许；对家未出完 → 不允许', () => {
    const level: Level = '2';
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3', 'C4', 'D5', 'S6', 'C8');
    const belief = beliefWithUnseen(level, ['S4', 'C6', 'D7', 'S8', 'C10', 'DJ']);
    const bomb = comboFromCards(hand.slice(0, 4), level);
    const lastPlay = comboOf(['S5'], level);

    const partnerDone = inputFor(
      makeObservation({
        hand,
        level,
        lastPlay,
        lastPlaySeat: 1,
        handCounts: { 1: 10, 2: 0, 3: 10 },
      }),
      belief,
    );
    expect(allowBomb(bomb, partnerDone)).toBe(true);

    const partnerPlaying = inputFor(
      makeObservation({
        hand,
        level,
        lastPlay,
        lastPlaySeat: 1,
        handCounts: { 1: 10, 2: 10, 3: 10 },
      }),
      belief,
    );
    expect(allowBomb(bomb, partnerPlaying)).toBe(false);
  });
});

describe('leadScore / followScore / passScore（规格 4.3 / 4.4）', () => {
  it('leadScore：数值与规格公式一致（对子 vs 单张、defense、support、只剩大牌反向）', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C5', 'D5');
    // unseen 三对 6/7/8：对 5 非 master（nBeat=3）；单 3 非 master（nBeat=3）
    const belief = beliefWithUnseen(level, ['S6', 'C6', 'S7', 'C7', 'S8', 'C8']);
    const pair5 = comboOf(['C5', 'D5'], level);
    const single3 = comboOf(['S3'], level);

    const base = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      belief,
    );
    // 对 5：size 2*1.0 - 0.35*5 + 对子 0.2 = 0.45；单 3：1.0 - 0.35*3 = -0.05
    expect(leadScore(pair5, base)).toBeCloseTo(0.45, 10);
    expect(leadScore(single3, base)).toBeCloseTo(-0.05, 10);

    // defense：对手剩 ≤3 张时多张牌型 +3
    const defense = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 3, 2: 10, 3: 10 } }),
      belief,
    );
    expect(leadScore(pair5, defense)).toBeCloseTo(0.45 + 3, 10);
    expect(leadScore(single3, defense)).toBeCloseTo(-0.05, 10);

    // support：对家只剩 1 张时低单张 +4
    const support1 = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 1, 3: 10 } }),
      belief,
    );
    expect(leadScore(single3, support1)).toBeCloseTo(-0.05 + 4, 10);
    expect(leadScore(pair5, support1)).toBeCloseTo(0.45, 10);

    // support：对家只剩 2 张时低对子 / 低单张 +2
    const support2 = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 2, 3: 10 } }),
      belief,
    );
    expect(leadScore(single3, support2)).toBeCloseTo(-0.05 + 2, 10);
    expect(leadScore(pair5, support2)).toBeCloseTo(0.45 + 2, 10);

    // S_left = 0（只剩大牌/炸弹）：从最大牌先出，且没有「先出大牌」惩罚
    const masterHand = cards('SA', 'SK');
    const masterBelief = beliefWithUnseen(level, []); // unseen 空 → 单张 A / K 都是 master
    const masterInput = inputFor(
      makeObservation({ hand: masterHand, level, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      masterBelief,
    );
    expect(masterInput.profile.S).toBe(0);
    const singleA = comboOf(['SA'], level);
    const singleK = comboOf(['SK'], level);
    // 单 A：1.0 + 0.35*14 = 5.9；单 K：1.0 + 0.35*13 = 5.55
    expect(leadScore(singleA, masterInput)).toBeCloseTo(1 + 0.35 * 14, 10);
    expect(leadScore(singleK, masterInput)).toBeCloseTo(1 + 0.35 * 13, 10);
    expect(leadScore(singleA, masterInput)).toBeGreaterThan(leadScore(singleK, masterInput));
  });

  it('followScore / passScore：数值与规格公式一致（含 τ、ε、spendPenalty）', () => {
    const level: Level = '2';
    const hand = cards('S6', 'C7', 'D8');
    // unseen 7/8/9/10：单 6 非 master（nBeat=4）、单 7 非 master（3）、单 8 master（2）
    const belief = beliefWithUnseen(level, ['S7', 'C8', 'D9', 'S10']);
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S5'], level),
      lastPlaySeat: 3, // 上家（对手）
      handCounts: { 1: 10, 2: 10, 3: 10 },
    });
    const input = inputFor(obs, belief);
    const legal = legalOf(obs);
    const single6 = legal.find((c) => c.type === 'single' && comboPointOf(c) === 6)!;
    const single8 = legal.find((c) => c.type === 'single' && comboPointOf(c) === 8)!;
    expect(single6).toBeDefined();
    expect(single8).toBeDefined();

    // pass：HandScore([6][7][8]) - risk
    //   S=2(6,7) M=1(8)：-(2*1.0+0.7) - 0.8*max(0,2-1-0) - 0.2*3(孤立 6,7,8)
    //   = -2.7 - 0.8 - 0.6 = -4.1；risk=0（对手 10 张、牌型 1 张）
    expect(passScore(input)).toBeCloseTo(-4.1, 10);

    // 出单 6：剩 [7][8] → S=1 M=1 → -(1.0+0.7) - 0 - 0.2*2 = -2.1
    //   + τ*pWin*min(1,S_after=1) = 0.8 * 0.75^4 * 1 = 0.253125
    //   - ε*(6-6)=0；拆组合=0；不是对家；对手不危险；wildSpend=0；spendPenalty=0（非 master 单张）
    const detail6 = evaluateFollow(single6, input, 6);
    expect(detail6.afterS).toBe(1);
    expect(detail6.afterM).toBe(1);
    expect(detail6.brokenCombos).toBe(0);
    expect(detail6.overshoot).toBe(0);
    expect(detail6.spendPenalty).toBe(0);
    expect(detail6.pWin).toBeCloseTo(Math.pow(0.75, 4), 10);
    expect(detail6.score).toBeCloseTo(-2.1 + 0.8 * Math.pow(0.75, 4), 10);

    // 出单 8（master）：剩 [6][7] → S=2 M=0 → -2.0 - 1.6 - 0.4 = -4.0
    //   + 0.8*0.75^2*1 = 0.45；- ε*(8-6)=0.3；- spendPenalty(wM=0.7) → -4.55
    const detail8 = evaluateFollow(single8, input, 6);
    expect(detail8.overshoot).toBe(2);
    expect(detail8.spendPenalty).toBeCloseTo(0.7, 10);
    expect(detail8.score).toBeCloseTo(-4.0 + 0.45 - 0.3 - 0.7, 10);

    // 决策：出最小的 6（−1.847）优于 7（−1.9125）、8（−4.55）与 pass（−4.1）
    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    expect(comboPointOf(decision.action as Combo)).toBe(6);
  });

  it('passRisk：对手剩 ≤2 张 → 3；对手出 ≥5 张牌 → 0.5；对家出牌 → 0；高控牌型额外加分；取较大值', () => {
    const level: Level = '2';
    // unseen 含 7/8/9/10 对子：单 5 非 master、点数 < 级牌 → 普通小牌，pass 风险为 0
    const belief = beliefWithUnseen(level, [
      'S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10',
    ]);
    const hand = cards('S4', 'S5');
    const riskOf = (params: {
      handCounts?: Partial<Record<Seat, number>>;
      lastPlay: Combo | null;
      lastPlaySeat: Seat | null;
    }): number => passRisk(inputFor(makeObservation({ hand, level, ...params }), belief));

    const single5 = comboOf(['S5'], level);
    const straight = comboOf(['S3', 'C4', 'D5', 'S6', 'C7'], level);
    expect(straight.size).toBe(5);

    expect(riskOf({ lastPlay: single5, lastPlaySeat: 1, handCounts: { 1: 2 } })).toBe(3);
    // 对手出普通小牌（单 5，非 master 且非级牌）仍维持 0
    expect(riskOf({ lastPlay: single5, lastPlaySeat: 1, handCounts: { 1: 10 } })).toBe(0);
    expect(riskOf({ lastPlay: straight, lastPlaySeat: 3, handCounts: { 3: 10 } })).toBeCloseTo(
      0.5,
      10,
    );
    // 两个条件同时满足取较大值 3
    expect(riskOf({ lastPlay: straight, lastPlaySeat: 3, handCounts: { 3: 2 } })).toBe(3);
    // 对家出牌 → 0
    expect(riskOf({ lastPlay: straight, lastPlaySeat: 2, handCounts: { 2: 2 } })).toBe(0);
    // 未跟牌 → 0
    expect(riskOf({ lastPlay: null, lastPlaySeat: null })).toBe(0);

    // 高控制力牌型（单/对/三 达到 isMaster 或 ≥ 级牌）：递增的失权风险加分（基础 0.7 + master 额外 0.3）
    const levelCardBelief = beliefWithUnseen(level, ['S3', 'C4']);
    const riskWith = (lastPlay: Combo, lastPlaySeat: Seat, seatCount: number): number =>
      passRisk(
        inputFor(
          makeObservation({ hand, level, lastPlay, lastPlaySeat, handCounts: { [lastPlaySeat]: seatCount } }),
          levelCardBelief,
        ),
      );
    // 单张 2（级牌，点数 15；unseen 有 3/4 无法压过 → isMaster）→ 0.7 + 0.3 = 1.0
    const single2 = comboOf(['S2'], level);
    expect(riskWith(single2, 1, 10)).toBeCloseTo(1.0, 10);
    // 对 2（级牌对）→ 1.0
    const pair2 = comboOf(['S2', 'C2'], level);
    expect(riskWith(pair2, 1, 10)).toBeCloseTo(1.0, 10);
    // 三张 2（级牌三张）→ 1.0
    const triple2 = comboOf(['S2', 'C2', 'D2'], level);
    expect(riskWith(triple2, 1, 10)).toBeCloseTo(1.0, 10);
    // 大对子（超过 unseen 中所有对子 → isMaster）→ 1.0
    const highPair = comboOf(['SA', 'CA'], level);
    expect(riskWith(highPair, 1, 10)).toBeCloseTo(1.0, 10);
    // 非 master 但点数 ≥ 级牌（如打 5 时的单 5，unseen 有大小王可压 → pWin=0.75^2 < 0.6）：
    // 只给基础 0.7（无 master 额外分）
    const strictConfig = { ...DEFAULT_AI_CONFIG, masterThreshold: 0.6 };
    const level5Belief = Belief.fromSnapshot(
      {
        level: '5',
        unseen: cards('LJ', 'BJ', 'S3', 'C3', 'S4', 'C4', 'S6', 'C6'),
        count: { 0: 2, 1: 10, 2: 10, 3: 10 },
      },
      strictConfig,
    );
    const level5Risk = (combo: Combo): number =>
      passRisk(
        createRuleInput(
          makeObservation({
            hand: cards('S6', 'C7'),
            level: '5',
            lastPlay: combo,
            lastPlaySeat: 1,
            handCounts: { 1: 10 },
          }),
          level5Belief,
          strictConfig,
        ),
      );
    expect(level5Risk(comboOf(['S5'], '5'))).toBeCloseTo(0.7, 10);
  });

  it('候选预筛：最多返回 followCandidateLimit 个且全部来自 legal', () => {
    const level: Level = '2';
    const hand = cards(
      'S3', 'C4', 'D5', 'S6', 'C7', 'D8', 'S9', 'C10', 'DJ', 'SQ', 'CK', 'SA',
      'S3', 'C4', 'D5', 'S6', 'H7',
    );
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S4'], level),
      lastPlaySeat: 1,
    });
    const belief = beliefWithUnseen(level, ['S7', 'C8', 'D9', 'S10', 'CJ', 'DQ', 'SK']);
    const input = inputFor(obs, belief);
    const legal = legalOf(obs);
    expect(legal.length).toBeGreaterThan(12);
    const preselected = preselectFollowCandidates(legal, input);
    expect(preselected).toHaveLength(12);
    for (const combo of preselected) expect(legal).toContain(combo);
  });
});

describe('HeuristicAgent / 流水线防御', () => {
  it('decide 返回 reason，chooseAction 返回 legal 内的动作；belief 随 obs 更新', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C5', 'D5');
    const obs = makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 10 } });
    const legal = legalOf(obs);
    const agent = new HeuristicAgent();

    const decision = agent.decide(obs, legal, false);
    expect(decision.reason.length).toBeGreaterThan(0);
    expect(decision.action).not.toBe('pass');
    expect(legal).toContain(decision.action);
    expect(agent.currentBelief.unseenSize).toBeGreaterThan(0);

    const action = agent.chooseAction(obs, legal, false);
    expect(action).not.toBe('pass');
    expect(legal).toContain(action as Combo);
  });

  it('legal 为空时不抛异常：可 pass 则 pass，否则回退适配层首个合法动作', () => {
    const level: Level = '2';
    const belief = beliefWithUnseen(level, ['S5']);

    const leadingObs = makeObservation({ hand: cards('S3', 'C4'), level });
    const leading = decideAction(leadingObs, [], false, belief);
    expect(leading.action).not.toBe('pass');
    expect((leading.action as Combo).cards).toHaveLength(1); // 回退到适配层的单张

    const followingObs = makeObservation({
      hand: cards('S3'),
      level,
      lastPlay: comboOf(['SK'], level),
      lastPlaySeat: 1,
    });
    const following = decideAction(followingObs, [], true, belief);
    expect(following.action).toBe('pass');
  });

  it('自对弈 smoke：4 个 HeuristicAgent 打完整局无异常、无非法动作', () => {
    for (let seed = 1; seed <= 4; seed += 1) {
      const agents: Record<Seat, Agent> = {
        0: new HeuristicAgent(),
        1: new HeuristicAgent(),
        2: new HeuristicAgent(),
        3: new HeuristicAgent(),
      };
      const outcome = playDealtRound({
        agents,
        level: seed % 2 === 0 ? '5' : '2',
        rng: mulberry32(seed * 101),
      });
      expect(outcome.result.roundNumber).toBe(1);
      expect(outcome.ranking.first).not.toBe(outcome.ranking.second);
      expect(outcome.actions).toBeGreaterThan(0);
    }
  }, 120_000);
});
