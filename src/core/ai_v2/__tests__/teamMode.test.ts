import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { comboFromHand, comboPointOf, isBombClass, legalActions } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import {
  allowBomb,
  buildContext,
  createRuleInput,
  decideAction,
  evaluateFollow,
  leadScore,
  passScore,
} from '../decision';
import type { RuleInput } from '../decision';
import type { Card, Combo, Level, Observation, Seat } from '../types';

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

function comboOf(specs: string[], level: Level = '2'): Combo {
  const evaluated = evaluate(cards(...specs), level);
  if (!evaluated) throw new Error(`测试牌组不合法：${specs.join(' ')}`);
  return comboFromHand(evaluated, level);
}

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

function inputFor(observation: Observation, belief: Belief, config = DEFAULT_AI_CONFIG): RuleInput {
  return createRuleInput(observation, belief, config);
}

function legalOf(observation: Observation): Combo[] {
  return [...legalActions(observation).combos];
}

const BASELINE_CONFIG = { ...DEFAULT_AI_CONFIG, teamCooperation: false } as const;

// ---------------------------------------------------------------------------
// 4.6 上下文：mode / role / partnerProtect
// ---------------------------------------------------------------------------

describe('buildContext 团队模式（规格 4.6）', () => {
  const belief = beliefWithUnseen('2', []);

  it('无人出完 → Normal，对家 ≤5 张进入保护模式', () => {
    const protect = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 10, 2: 3, 3: 10 } }),
      belief,
    );
    expect(protect.mode).toBe('Normal');
    expect(protect.role).toBeNull();
    expect(protect.partnerProtect).toBe(true);
    expect(protect.partnerHands).toBe(2); // ceil(3 / 2.2)

    const noProtect = buildContext(
      makeObservation({ hand: cards('S3'), handCounts: { 1: 10, 2: 6, 3: 10 } }),
      belief,
    );
    expect(noProtect.mode).toBe('Normal');
    expect(noProtect.partnerProtect).toBe(false);
  });

  it('对家是头游 → PartnerFirst（无 role，无保护模式）', () => {
    const ctx = buildContext(
      makeObservation({
        hand: cards('S3'),
        handCounts: { 1: 10, 2: 0, 3: 10 },
        finishedOrder: [2],
      }),
      belief,
    );
    expect(ctx.mode).toBe('PartnerFirst');
    expect(ctx.role).toBeNull();
    expect(ctx.partnerProtect).toBe(false);
    expect(ctx.partnerHands).toBe(0);
  });

  it('某对手是头游 → OppFirst，估计手数较少者为 runner，另一人为 supporter', () => {
    // 对家 12 张 → 估计 ceil(12/2.2)=6 手；我 2 张（master 单张 → 2 手）→ runner
    const runnerCtx = buildContext(
      makeObservation({
        hand: cards('SA', 'SK'),
        handCounts: { 1: 0, 2: 12, 3: 10 },
        finishedOrder: [1],
      }),
      belief,
    );
    expect(runnerCtx.mode).toBe('OppFirst');
    expect(runnerCtx.partnerHands).toBe(6);
    expect(runnerCtx.role).toBe('runner');

    // 对家 2 张 → 估计 1 手；我 3 张 → 3 手 > 1 → supporter
    const supporterCtx = buildContext(
      makeObservation({
        hand: cards('S3', 'C4', 'D5'),
        handCounts: { 1: 0, 2: 2, 3: 10 },
        finishedOrder: [1],
      }),
      belief,
    );
    expect(supporterCtx.mode).toBe('OppFirst');
    expect(supporterCtx.partnerHands).toBe(1);
    expect(supporterCtx.role).toBe('supporter');
  });

  it('teamCooperation=false 退化为 M3 的 Normal 行为（复盘对局基线）', () => {
    const obs = makeObservation({
      hand: cards('S3'),
      handCounts: { 1: 0, 2: 2, 3: 10 },
      finishedOrder: [1],
    });
    const ctx = buildContext(obs, belief, BASELINE_CONFIG);
    expect(ctx.mode).toBe('Normal');
    expect(ctx.role).toBeNull();
    expect(ctx.partnerProtect).toBe(false);

    const partnerFirst = buildContext(
      makeObservation({
        hand: cards('S3'),
        handCounts: { 1: 10, 2: 0, 3: 10 },
        finishedOrder: [2],
      }),
      belief,
      BASELINE_CONFIG,
    );
    expect(partnerFirst.mode).toBe('Normal');
  });
});

// ---------------------------------------------------------------------------
// 4.6 团队行为：用例 (a) (b) 与 Normal 保护模式
// ---------------------------------------------------------------------------

describe('M4 团队配合用例', () => {
  it('(a) 对手头游、我是 supporter 时，倾向 pass 对家的牌（π ×2 + pass 加分）', () => {
    const level: Level = '2';
    const hand = cards('S10', 'SJ', 'S3', 'C4', 'D5');
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S9'], level),
      lastPlaySeat: 2, // 对家出牌
      handCounts: { 1: 0, 2: 6, 3: 10 }, // 座位 1 已出完（头游）；对家 6 张 → 3 手
      finishedOrder: [1],
    });
    const belief = beliefWithUnseen(level, ['S8', 'C9', 'D10']);
    const input = inputFor(obs, belief);
    expect(input.context.mode).toBe('OppFirst');
    expect(input.context.role).toBe('supporter'); // 我 5 手 > 对家 3 手

    const legal = legalOf(obs);
    const single10 = legal.find((c) => c.type === 'single' && comboPointOf(c) === 10)!;
    expect(single10).toBeDefined();

    // supporter：π = 2 × 2 = 4；pass 评分含 supporter pass 加分 +0.5
    const supporterDetail = evaluateFollow(single10, input, comboPointOf(single10));
    expect(supporterDetail.partnerPenalty).toBeCloseTo(4, 10);
    expect(passScore(input)).toBeCloseTo(-5.3, 10); // handScore -5.8 + 0.5

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).toBe('pass');
    expect(decision.reason).toContain('pass');

    // 同为 OppFirst、但我较快（runner）：π 不加倍，也没有 pass 加分
    const runnerObs = { ...obs, handCounts: { ...obs.handCounts, 2: 12 } };
    const runnerInput = inputFor(runnerObs, belief);
    expect(runnerInput.context.role).toBe('runner');
    expect(
      evaluateFollow(single10, runnerInput, comboPointOf(single10)).partnerPenalty,
    ).toBeCloseTo(2, 10);
    expect(passScore(runnerInput)).toBeCloseTo(-5.8, 10);
  });

  it('(b) 对家头游、我手数很少时，更积极地用炸弹拦截（防守权重 ×1.5、炸弹惩罚 ×0.5）', () => {
    const level: Level = '2';
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3'); // 炸弹 + 单张：2 手（很少）
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S4'], level),
      lastPlaySeat: 1, // 下家（对手）出单 4，且只剩 1 张
      handCounts: { 1: 1, 2: 0, 3: 10 },
      finishedOrder: [2], // 对家头游 → PartnerFirst
    });
    const belief = beliefWithUnseen(level, ['S6', 'C7', 'D8', 'S10']);
    const input = inputFor(obs, belief);
    expect(input.context.mode).toBe('PartnerFirst');
    expect(input.profile.hands).toBe(2);

    const legal = legalOf(obs);
    const bomb = comboFromCards(hand.slice(0, 4), level);
    expect(allowBomb(bomb, input)).toBe(true);

    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    const action = decision.action as Combo;
    expect(isBombClass(action)).toBe(true);
    expect(action.size).toBe(4);
    expect(decision.reason).toContain('follow');

    // PartnerFirst 的打分调整：threatBonus ×1.5（4 → 6）、炸弹惩罚 ×0.5（0.4 → 0.2）
    const partnerDetail = evaluateFollow(bomb, input, comboPointOf(bomb));
    expect(partnerDetail.threatBonus).toBeCloseTo(6, 10);
    expect(partnerDetail.spendPenalty).toBeCloseTo(0.2, 10);

    // 基线（M3 语义，Normal）：同样局面下两项都更保守
    const baselineInput = inputFor(obs, belief, BASELINE_CONFIG);
    expect(baselineInput.context.mode).toBe('Normal');
    const baselineDetail = evaluateFollow(bomb, baselineInput, comboPointOf(bomb));
    expect(baselineDetail.threatBonus).toBeCloseTo(4, 10);
    expect(baselineDetail.spendPenalty).toBeCloseTo(0.4, 10);
  });

  it('Normal 保护模式（对家 3..5 张）：领出配合加分 + 压对家 π ×1.5', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C5', 'D5');
    // unseen 三对 6/7/8：对 5、单 3 都是非 master
    const belief = beliefWithUnseen(level, ['S6', 'C6', 'S7', 'C7', 'S8', 'C8']);
    const pair5 = comboFromCards([hand[1], hand[2]], level);
    const single3 = comboFromCards([hand[0]], level);

    // 对家 3 张（保护模式）vs 对家 10 张（普通）
    const protectInput = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 3, 3: 10 } }),
      belief,
    );
    const normalInput = inputFor(
      makeObservation({ hand, level, handCounts: { 1: 10, 2: 10, 3: 10 } }),
      belief,
    );
    expect(protectInput.context.partnerProtect).toBe(true);
    expect(normalInput.context.partnerProtect).toBe(false);

    // 低对子 / 低单张各 + partnerProtectSupportBonus(1.5)
    expect(leadScore(pair5, protectInput) - leadScore(pair5, normalInput)).toBeCloseTo(1.5, 10);
    expect(leadScore(single3, protectInput) - leadScore(single3, normalInput)).toBeCloseTo(1.5, 10);

    // 对家出牌（H4 例外允许 master 候选）时 π ×1.5：2 → 3
    const hand2 = cards('S10', 'S3', 'C4');
    const belief2 = beliefWithUnseen(level, ['S4', 'C5', 'D6', 'S7']); // 单 10 master
    const protectTable = inputFor(
      makeObservation({
        hand: hand2,
        level,
        lastPlay: comboOf(['S9'], level),
        lastPlaySeat: 2,
        handCounts: { 1: 2, 2: 3, 3: 10 }, // 下家剩 2 张 → H4 例外；对家 3 张 → 保护模式
      }),
      belief2,
    );
    const normalTable = inputFor(
      makeObservation({
        hand: hand2,
        level,
        lastPlay: comboOf(['S9'], level),
        lastPlaySeat: 2,
        handCounts: { 1: 2, 2: 10, 3: 10 },
      }),
      belief2,
    );
    const single10 = comboFromCards([hand2[0]], level);
    expect(protectTable.context.mode).toBe('Normal');
    expect(protectTable.context.partnerProtect).toBe(true);
    expect(evaluateFollow(single10, protectTable, 10).partnerPenalty).toBeCloseTo(3, 10);
    expect(evaluateFollow(single10, normalTable, 10).partnerPenalty).toBeCloseTo(2, 10);
  });
});

// ---------------------------------------------------------------------------
// 4.6 补充语义：runner 尽快减手数 / PartnerFirst 防守项覆盖 passRisk / 保护模式抢领出权
// ---------------------------------------------------------------------------

describe('M4 团队模式补充语义', () => {
  it('OppFirst 的 runner「尽快减少手数」：领出按张数加分；supporter 视角无此加分', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C3', 'S4', 'C4');
    const belief = beliefWithUnseen(level, ['S6', 'C7', 'D8']);
    // 对家 12 张 → 估计 6 手；我 2 手 → runner
    const runnerObs = makeObservation({
      hand,
      level,
      handCounts: { 1: 0, 2: 12, 3: 10 },
      finishedOrder: [1],
    });
    const runnerInput = inputFor(runnerObs, belief);
    expect(runnerInput.context.mode).toBe('OppFirst');
    expect(runnerInput.context.role).toBe('runner');

    const baselineInput = inputFor(runnerObs, belief, BASELINE_CONFIG);
    const pair3 = comboFromCards([hand[0], hand[1]], level);

    // 领出：runner 每张牌 +oppFirstRunnerShedBonus(0.3)，两张 → 0.6
    expect(leadScore(pair3, runnerInput) - leadScore(pair3, baselineInput)).toBeCloseTo(0.6, 10);

    // 同样手牌改为 supporter 视角（对家只剩 2 张 → 估计 1 手 < 我 2 手）：无减手数加分
    const supporterObs = { ...runnerObs, handCounts: { ...runnerObs.handCounts, 2: 2 } };
    const supporterInput = inputFor(supporterObs, belief);
    expect(supporterInput.context.role).toBe('supporter');
    expect(leadScore(pair3, supporterInput)).toBeCloseTo(leadScore(pair3, baselineInput), 10);
  });

  it('runner 跟牌减手数加分写入 FollowScoreDetail；protect 抢领出权价值按 pWin 计', () => {
    const level: Level = '2';
    const hand = cards('S6', 'C7', 'D8');
    const belief = beliefWithUnseen(level, ['S7', 'C8', 'D9', 'S10']); // 单 6/7 非 master，单 8 master
    const runnerObs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S5'], level),
      lastPlaySeat: 3,
      handCounts: { 1: 10, 2: 12, 3: 10 }, // 对家 12 张 → 6 手 ≥ 我 3 手 → runner
      finishedOrder: [1],
    });
    const runnerInput = inputFor(runnerObs, belief);
    expect(runnerInput.context.role).toBe('runner');
    const legal = legalOf(runnerObs);
    const single6 = legal.find((c) => c.type === 'single' && comboPointOf(c) === 6)!;
    const detail = evaluateFollow(single6, runnerInput, 6);
    expect(detail.runnerShedBonus).toBeCloseTo(0.3, 10); // 1 张 × 0.3
    expect(detail.protectLeadValue).toBe(0);

    // Normal 保护模式：抢回领出权价值 = 0.5 × pWin
    const protectObs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S5'], level),
      lastPlaySeat: 3,
      handCounts: { 1: 10, 2: 3, 3: 10 }, // 对家 3 张 → 保护模式
    });
    const protectInput = inputFor(protectObs, belief);
    expect(protectInput.context.mode).toBe('Normal');
    expect(protectInput.context.partnerProtect).toBe(true);
    const protectDetail = evaluateFollow(single6, protectInput, 6);
    expect(protectDetail.protectLeadValue).toBeCloseTo(0.5 * protectDetail.pWin, 10);
    expect(protectDetail.runnerShedBonus).toBe(0);
  });

  it('PartnerFirst「防守项权重 ×1.5」同样作用于 passRisk（更积极拦住威胁对手）', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C4');
    const belief = beliefWithUnseen(level, ['S7', 'C8']);
    const lastPlay = comboOf(['S5'], level);
    const partnerFirstObs = makeObservation({
      hand,
      level,
      lastPlay,
      lastPlaySeat: 1,
      handCounts: { 1: 2, 2: 0, 3: 10 }, // 对家头游；下家只剩 2 张
      finishedOrder: [2],
    });
    const partnerFirstInput = inputFor(partnerFirstObs, belief);
    expect(partnerFirstInput.context.mode).toBe('PartnerFirst');
    const baselineInput = inputFor(partnerFirstObs, belief, BASELINE_CONFIG);

    // passRisk = 3：PartnerFirst 下 ×1.5 → 4.5；基线仍为 3 → pass 分差 1.5
    expect(passScore(baselineInput) - passScore(partnerFirstInput)).toBeCloseTo(1.5, 10);
  });

  it('修复：OppFirst 的 supporter 面对唯一剩余对手出牌时不给 pass 加分，反而鼓励拦截', () => {
    const level: Level = '2';
    const hand = cards('S10', 'SJ', 'S3', 'C4', 'D5');
    const obs = makeObservation({
      hand,
      level,
      lastPlay: comboOf(['S9'], level),
      lastPlaySeat: 3, // 唯一剩余对手（座位 1 已头游）出牌
      handCounts: { 1: 0, 2: 2, 3: 10 }, // 对家 2 张 → 估计 1 手；我 5 手 → supporter
      finishedOrder: [1],
    });
    const belief = beliefWithUnseen(level, ['S8', 'C9', 'D10']);
    const input = inputFor(obs, belief);
    expect(input.context.mode).toBe('OppFirst');
    expect(input.context.role).toBe('supporter');

    // 面对对手：pass 不加 supporter pass 加分；桌面单 9 为高控牌（isMaster）→ passRisk = 1.0
    // → passScore = handScore(-5.8) - 1.0
    expect(passScore(input)).toBeCloseTo(-6.8, 10);

    const legal = legalOf(obs);
    const single10 = legal.find((c) => c.type === 'single' && comboPointOf(c) === 10)!;
    const detail = evaluateFollow(single10, input, comboPointOf(single10));
    expect(detail.supporterInterceptValue).toBeCloseTo(0.8, 10); // 0.8 × pWin(10)=1
    expect(detail.score).toBeCloseTo(-5.9 + 0.8 - 0.7 + 0.8, 10); // > passScore(-5.8)

    // 决策：由 pass 翻转为拦截（单张 10）
    const decision = decideAction(obs, legal, true, belief);
    expect(decision.action).not.toBe('pass');
    expect(comboPointOf(decision.action as Combo)).toBe(10);
    expect(decision.reason).toContain('follow');
  });
});
