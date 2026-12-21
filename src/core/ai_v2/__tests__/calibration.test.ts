import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { createDeck } from '../../Deck';
import { comboFromHand, comboPointOf, isBombClass, legalActions } from '../adapter';
import { Belief } from '../belief';
import {
  canBridgePartnerPlay,
  countBrokenCombos,
  createRuleInput,
  decideAction,
  evaluateFollow,
  filterH4,
  filterH7,
  filterH8,
  findWholeHandFinish,
  fullHouseWingOf,
  isProtectedWingFullHouse,
  minimalBeatingPoint,
  passRisk,
  passScore,
} from '../decision';
import { decompose, estimateHands } from '../decompose';
import type { Card, Combo, Level, Observation, Seat } from '../types';

// ---------------------------------------------------------------------------
// 测试辅助
// ---------------------------------------------------------------------------

/** 以「整副牌 − 手牌」作为 unseen 的 belief（真实对局中盘视角） */
function beliefForHand(hand: readonly Card[], level: Level): Belief {
  const ids = new Set(hand.map((card) => card.id));
  const unseen = createDeck().filter((card) => !ids.has(card.id));
  return Belief.fromSnapshot({
    level,
    unseen,
    count: { 0: hand.length, 1: 27, 2: 27, 3: 27 },
  });
}

/** 残局视角：unseen 只有给定的低牌（用来构造 isMaster 大对 / 高控牌） */
function endgameBelief(level: Level, unseenSpecs: string[], handCount: number): Belief {
  return Belief.fromSnapshot({
    level,
    unseen: cards(...unseenSpecs),
    count: { 0: handCount, 1: 10, 2: 10, 3: 10 },
  });
}

function comboOf(specs: string[], level: Level = '2'): Combo {
  const evaluated = evaluate(cards(...specs), level);
  if (!evaluated) throw new Error(`测试牌组不合法：${specs.join(' ')}`);
  return comboFromHand(evaluated, level);
}

function makeObservation(params: {
  hand: Card[];
  level?: Level;
  lastPlay?: Combo | null;
  lastPlaySeat?: Seat | null;
  handCounts?: Partial<Record<Seat, number>>;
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
    finishedOrder: [],
    level,
    tribute: null,
  };
}

const FOLLOWING_OPPONENT: Pick<Parameters<typeof makeObservation>[0], 'lastPlaySeat'> = {
  lastPlaySeat: 3,
};

// ---------------------------------------------------------------------------
// (a) 三带二不得拿对王 / 级牌对 / isMaster 大对当翅膀
// ---------------------------------------------------------------------------

describe('(a) 三带二保护翅膀：999 + 对大王 对 222带77（非 H1）绝不打出 999 带 对大王', () => {
  it('跟牌：候选被剔除，绝不打出 999 带 对大王（改为 pass）', () => {
    const level: Level = 'K';
    const hand = cards('S9', 'C9', 'D9', 'BJ', 'BJ', 'S3', 'C4');
    const lastPlay = comboOf(['S2', 'C2', 'D2', 'S7', 'C7'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const bad = legal.find(
      (combo) => combo.type === 'fullHouse' && combo.cards.some((card) => card.rank === 'bigJoker'),
    );
    expect(bad).toBeDefined(); // 引擎确实能凑出 999 带 对大王

    const belief = beliefForHand(hand, level);
    const input = createRuleInput(obs, belief);
    // 翅膀还原为对大王 → 受保护
    const wing = fullHouseWingOf(bad!, level);
    expect(wing?.rank).toBe('bigJoker');
    expect(isProtectedWingFullHouse(bad!, input)).toBe(true);
    // H8 候选过滤直接剔除
    expect(
      filterH8(legal, input).some((combo) => combo.cards.some((c) => c.rank === 'bigJoker')),
    ).toBe(false);

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).toBe('pass');
  });

  it('H1 例外：手牌恰好 999 + 对大王 时允许一手走完', () => {
    const level: Level = 'K';
    const hand = cards('S9', 'C9', 'D9', 'BJ', 'BJ');
    const lastPlay = comboOf(['S2', 'C2', 'D2', 'S7', 'C7'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const bad = legal.find((combo) => combo.type === 'fullHouse');
    expect(bad).toBeDefined();
    expect(findWholeHandFinish(legal, hand)).toBe(bad);

    const belief = beliefForHand(hand, level);
    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    expect(comboPointOf(decision.action as Combo)).toBe(9);
  });

  it('领出：不会把 999 + 对大王 作为三带二领出', () => {
    const level: Level = 'K';
    const hand = cards('S9', 'C9', 'D9', 'BJ', 'BJ', 'S3', 'C4');
    const obs = makeObservation({ hand, level });
    const legal = legalActions(obs).combos;
    const belief = beliefForHand(hand, level);
    const decision = decideAction(obs, legal, false, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.cards.some((card) => card.rank === 'bigJoker')).toBe(false);
  });

  it('级牌对 / isMaster 大对 同样受保护；普通小对子仍可作翅膀', () => {
    const level: Level = '2';
    // 打 2：444 带 22（级牌对）→ 受保护
    const levelWingHand = cards('S4', 'C4', 'D4', 'S2', 'C2', 'S9');
    const levelWingObs = makeObservation({ hand: levelWingHand, level });
    const levelWingBelief = beliefForHand(levelWingHand, level);
    const levelWingInput = createRuleInput(levelWingObs, levelWingBelief);
    const levelWingCombo = comboOf(['S4', 'C4', 'D4', 'S2', 'C2'], level);
    expect(fullHouseWingOf(levelWingCombo, level)?.point).toBe(15);
    expect(isProtectedWingFullHouse(levelWingCombo, levelWingInput)).toBe(true);

    // 残局：对 9 是 master 大对 → 444 带 99 受保护
    const masterWingHand = cards('S4', 'C4', 'D4', 'S9', 'C9', 'S3');
    const masterWingBelief = endgameBelief(level, ['S6', 'C6', 'S7', 'C7', 'S8', 'C8'], 6);
    const masterWingObs = makeObservation({ hand: masterWingHand, level });
    const masterWingInput = createRuleInput(masterWingObs, masterWingBelief);
    const masterWingCombo = comboOf(['S4', 'C4', 'D4', 'S9', 'C9'], level);
    expect(fullHouseWingOf(masterWingCombo, level)?.rank).toBe('9');
    expect(isProtectedWingFullHouse(masterWingCombo, masterWingInput)).toBe(true);

    // 普通小对子（对 6，非 master、非级牌、非王对）仍允许作翅膀
    const smallWingHand = cards('S4', 'C4', 'D4', 'S6', 'C6', 'S3');
    const smallWingBelief = endgameBelief(
      level,
      ['S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10'],
      6,
    );
    const smallWingObs = makeObservation({ hand: smallWingHand, level });
    const smallWingInput = createRuleInput(smallWingObs, smallWingBelief);
    const smallWingCombo = comboOf(['S4', 'C4', 'D4', 'S6', 'C6'], level);
    expect(fullHouseWingOf(smallWingCombo, level)?.rank).toBe('6');
    expect(isProtectedWingFullHouse(smallWingCombo, smallWingInput)).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// (b) 拆牌跟牌校准：对大王拆单王压级牌单 2；普通单 6 不拆对大王
// ---------------------------------------------------------------------------

describe('(b) 打 2：对手单张 2 拆单大王压制；普通单 6 不拆对大王', () => {
  it('对手出单 2（级牌高控）→ 拆对大王出一张单大王（半边控制牌拆牌惩罚减半）', () => {
    const level: Level = '2';
    const hand = cards('BJ', 'BJ', 'SA', 'CA', 'S2');
    const belief = beliefForHand(hand, level);
    const lastPlay = comboOf(['S2'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    // 拆牌惩罚已下调（κ=0.25）且剩余单大王仍为 isMaster → 减半（×0.5 = 0.125）
    const singleJoker = legal.find(
      (combo) => combo.type === 'single' && comboPointOf(combo) === 17,
    )!;
    const detail = evaluateFollow(singleJoker, input, minimalBeatingPoint(legal));
    expect(detail.brokenCombos).toBe(1);
    expect(detail.brokenProtectedHalves).toBe(1);
    expect(detail.breakPenalty).toBeCloseTo(0.25 * 0.5, 10);
    expect(detail.brokenBombs).toBe(0);

    // 单 2 是高控牌 → passRisk = 0.7 + 0.3 = 1.0，pass 失权风险显著
    expect(passRisk(input)).toBeCloseTo(1.0, 10);
    expect(detail.score).toBeGreaterThan(passScore(input));

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.type).toBe('single');
    expect(comboPointOf(action)).toBe(17);
  });

  it('对手出普通单 6 → 不拆对大王（不打出任何大王单张）', () => {
    const level: Level = '2';
    const hand = cards('BJ', 'BJ', 'SA', 'CA', 'S2');
    const belief = beliefForHand(hand, level);
    const lastPlay = comboOf(['S6'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    // 小牌 pass 风险为 0
    expect(passRisk(input)).toBe(0);
    const singleJoker = legal.find(
      (combo) => combo.type === 'single' && comboPointOf(combo) === 17,
    )!;
    expect(evaluateFollow(singleJoker, input, minimalBeatingPoint(legal)).score).toBeLessThan(
      passScore(input),
    );

    const decision = decideAction(obs, legal, true, belief);
    if (decision.action !== 'pass') {
      const action = decision.action as Combo;
      expect(action.cards.some((card) => card.rank === 'bigJoker')).toBe(false);
    }
  });
});

// ---------------------------------------------------------------------------
// (c) 对手出大对子时，持 AAA / 级牌三张 拆对子抢控
// ---------------------------------------------------------------------------

describe('(c) 对手出对 A / 对 K 时，级牌三张 / AAA 能合理评估拆对子抢控', () => {
  it('打 2：对手出 对 A，我方持 222（级牌三张）→ 拆 对 2 抢控（拆牌惩罚减半、pass 有失权风险）', () => {
    const level: Level = '2';
    const hand = cards('S2', 'C2', 'D2', 'S3');
    const belief = endgameBelief(
      level,
      ['S6', 'C6', 'S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10'],
      4,
    );
    const lastPlay = comboOf(['SA', 'CA'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    const pairLevel = legal.find((combo) => combo.type === 'pair');
    expect(pairLevel).toBeDefined();
    expect(comboPointOf(pairLevel!)).toBe(15);

    const detail = evaluateFollow(pairLevel!, input, minimalBeatingPoint(legal));
    expect(detail.brokenCombos).toBe(1);
    expect(detail.brokenProtectedHalves).toBe(1);
    expect(detail.breakPenalty).toBeCloseTo(0.25 * 0.5, 10);
    expect(passRisk(input)).toBeCloseTo(1.0, 10);
    expect(detail.score).toBeGreaterThan(passScore(input));

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.type).toBe('pair');
    expect(comboPointOf(action)).toBe(15);
  });

  it('残局：对手出 对 K，我方持 AAA → 拆 对 A 抢控', () => {
    const level: Level = '2';
    const hand = cards('SA', 'CA', 'DA', 'S3');
    const belief = endgameBelief(
      level,
      ['S6', 'C6', 'S7', 'C7', 'S8', 'C8', 'S9', 'C9', 'S10', 'C10'],
      4,
    );
    const lastPlay = comboOf(['SK', 'CK'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    const pairA = legal.find((combo) => combo.type === 'pair');
    expect(pairA).toBeDefined();
    expect(comboPointOf(pairA!)).toBe(14);

    const detail = evaluateFollow(pairA!, input, minimalBeatingPoint(legal));
    expect(detail.brokenCombos).toBe(1);
    expect(detail.brokenProtectedHalves).toBe(1);
    expect(detail.breakPenalty).toBeCloseTo(0.25 * 0.5, 10);
    expect(passRisk(input)).toBeCloseTo(1.0, 10);
    expect(detail.score).toBeGreaterThan(passScore(input));

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.type).toBe('pair');
    expect(comboPointOf(action)).toBe(14);
  });
});


// ---------------------------------------------------------------------------
// (d) 经典重组：钢板 + 三连对 打出 88 后重组为 2 手三带二；κ 只统计原拆法被触碰的组
// ---------------------------------------------------------------------------

describe('(d) 拆牌后全局重组与 DFS 剪枝保护', () => {
  it('打出 88 后 decompose(hand - 88) 搜出 333带66 + 444带77（2 手）', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C3', 'D3', 'S4', 'C4', 'D4', 'S6', 'C6', 'S7', 'C7');
    const belief = beliefForHand(hand, level);
    const result = decompose(hand, level, belief);
    expect(result.length).toBeGreaterThan(0);

    const best = result[0];
    expect(best).toHaveLength(2);
    expect(estimateHands(best, belief)).toBe(2);
    const fullHouses = best.filter((combo) => combo.type === 'fullHouse');
    expect(fullHouses).toHaveLength(2);
    expect(fullHouses.map((combo) => comboPointOf(combo)).sort((a, b) => a - b)).toEqual([3, 4]);
    const wingRanks = fullHouses.map((combo) => fullHouseWingOf(combo, level)?.rank).sort();
    expect(wingRanks).toEqual(['6', '7']);
  });

  it('跟牌公式 κ 只统计原拆法中直接被动作触碰的组（不把剩余牌重组算成破坏）', () => {
    const level: Level = '2';
    const hand = cards(
      'S3', 'C3', 'D3', 'S4', 'C4', 'D4',
      'S6', 'C6', 'S7', 'C7', 'S8', 'C8',
    );
    const belief = beliefForHand(hand, level);
    const lastPlay = comboOf(['S5', 'C5'], level);
    const obs = makeObservation({ hand, level, lastPlay, ...FOLLOWING_OPPONENT });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    // 原拆法：钢板(333444) + 三连对(667788)
    const originalTypes = input.profile.decomposition.map((combo) => combo.type).sort();
    expect(originalTypes).toEqual(['consecutivePairs', 'steelPlate']);

    const pair8 = legal.find((combo) => combo.type === 'pair' && comboPointOf(combo) === 8);
    expect(pair8).toBeDefined();
    // κ 原始计数：只触碰三连对 1 组（不把钢板随后重组也计成破坏）
    expect(countBrokenCombos(pair8!, input.profile.decomposition)).toEqual({ combos: 1, bombs: 0 });

    const detail = evaluateFollow(pair8!, input, minimalBeatingPoint(legal));
    expect(detail.brokenCombos).toBe(1);
    expect(detail.brokenBombs).toBe(0);
    // 剩余牌重组为 333带66 + 444带77（2 手）
    expect(detail.afterHands).toBe(2);
    expect(detail.afterS + detail.afterM + detail.afterB).toBe(2);
    expect(isBombClass(pair8!)).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// H7 严格禁炸：15 张牌场景（同花顺 + 2 手非炸牌，R_left = 3）
// ---------------------------------------------------------------------------

describe('H7 严格禁炸：♣34567 + 888QQ + 66633（R_left = 3）严禁第一手领出同花顺/炸弹', () => {
  it('领出必须先出常规牌型（三带二），保留同花顺抢回出牌权', () => {
    const level: Level = '2';
    const hand = cards(
      'C3', 'C4', 'C5', 'C6', 'C7',
      'S8', 'C8', 'D8', 'SQ', 'HQ',
      'S6', 'H6', 'D6', 'S3', 'H3',
    );
    const belief = beliefForHand(hand, level);
    const obs = makeObservation({ hand, level });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    // 手牌总手数 R_left = 3（2 手非炸牌 + 1 手同花顺），同花顺属于炸弹类
    expect(input.profile.hands).toBe(3);
    expect(input.profile.hands).toBeGreaterThan(2);
    expect(input.profile.S + input.profile.M).toBe(2);
    expect(input.profile.B).toBe(1);

    // 引擎确实可领出同花顺 / 炸弹
    const bombCandidates = legal.filter((combo) => isBombClass(combo));
    expect(bombCandidates.some((combo) => combo.type === 'straightFlush')).toBe(true);

    // H7 严格：R_left > 2 且手里仍有非炸牌型 → 即使候选集只剩炸弹/同花顺也全部剔除
    expect(filterH7(bombCandidates, input)).toHaveLength(0);

    const decision = decideAction(obs, legal, false, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(isBombClass(action)).toBe(false);
    expect(action.type).toBe('fullHouse');
    expect(action.size).toBe(5);
    expect(decision.reason).toContain('lead');
  });
});

// ---------------------------------------------------------------------------
// H4 适度松绑：对家牌多且出小牌时可顺手过桥
// ---------------------------------------------------------------------------

describe('H4 适度松绑：对家牌多且出小牌时可顺手出非控制小牌过桥', () => {
  /** 东家 7 张：J♦、2♠、小王、AAAA（东家的对家 = 西家） */
  const eastHand = (): Card[] => cards('DJ', 'S2', 'LJ', 'SA', 'CA', 'DA', 'HA');

  it('西家 26 张领出单 6，东家 7 张（J♦、2♠、小王、AAAA）能顺手出 J♦ 过桥', () => {
    const level: Level = '2';
    const hand = eastHand();
    const belief = beliefForHand(hand, level);
    const lastPlay = comboOf(['S6'], level);
    // 东家视角：0=我、1=下家（南）、2=对家（西）、3=上家（北）
    const obs = makeObservation({
      hand,
      level,
      lastPlay,
      lastPlaySeat: 2,
      handCounts: { 1: 26, 2: 26, 3: 26 },
    });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    const singleJ = legal.find(
      (combo) => combo.type === 'single' && comboPointOf(combo) === 11,
    )!;
    expect(singleJ).toBeDefined();
    expect(singleJ.cards[0].rank).toBe('J');
    const singleLevel2 = legal.find(
      (combo) => combo.type === 'single' && comboPointOf(combo) === 15,
    )!;
    const singleJoker = legal.find(
      (combo) => combo.type === 'single' && comboPointOf(combo) === 16,
    )!;
    const bomb = legal.find((combo) => combo.type === 'bomb')!;

    // 过桥判定：非炸弹、非 master 的 J 允许；master 单 2 / 小王 / 炸弹均不允许
    expect(canBridgePartnerPlay(singleJ, input)).toBe(true);
    expect(canBridgePartnerPlay(singleLevel2, input)).toBe(false);
    expect(canBridgePartnerPlay(singleJoker, input)).toBe(false);
    expect(canBridgePartnerPlay(bomb, input)).toBe(false);

    const kept = filterH4(legal, input);
    expect(kept).toContain(singleJ);
    expect(kept).not.toContain(singleLevel2);
    expect(kept).not.toContain(singleJoker);
    expect(kept).not.toContain(bomb);

    // 过桥候选参与评分后：出 J♦ 的评分优于 pass（不再被 H4 一刀切死）
    const detail = evaluateFollow(singleJ, input, minimalBeatingPoint(legal));
    expect(detail.score).toBeGreaterThan(passScore(input));

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(action.type).toBe('single');
    expect(comboPointOf(action)).toBe(11);
    expect(action.cards[0].rank).toBe('J');
  });

  it('对家剩 ≤ 8 张时仍严格执行 H4（只能 pass）', () => {
    const level: Level = '2';
    const hand = eastHand();
    const belief = beliefForHand(hand, level);
    const lastPlay = comboOf(['S6'], level);
    const obs = makeObservation({
      hand,
      level,
      lastPlay,
      lastPlaySeat: 2,
      handCounts: { 1: 26, 2: 8, 3: 26 },
    });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    expect(filterH4(legal, input)).toHaveLength(0);
    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).toBe('pass');
    expect(decision.reason).toContain('H4');
  });

  it('对家出的是 isMaster 大牌时仍严格执行 H4（不压）', () => {
    const level: Level = '2';
    const hand = eastHand();
    // 残局视角：unseen 只有低牌 → 单 A 为 master 大牌
    const belief = endgameBelief(level, ['S6', 'C6', 'S7', 'C7', 'S8', 'C8'], 7);
    const lastPlay = comboOf(['SA'], level);
    expect(belief.isMaster(lastPlay)).toBe(true);
    const obs = makeObservation({
      hand,
      level,
      lastPlay,
      lastPlaySeat: 2,
      handCounts: { 1: 26, 2: 26, 3: 26 },
    });
    const legal = legalActions(obs).combos;
    const input = createRuleInput(obs, belief);

    expect(canBridgePartnerPlay(legal[0], input)).toBe(false);
    expect(filterH4(legal, input)).toHaveLength(0);
    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).toBe('pass');
    expect(decision.reason).toContain('H4');
  });
});

