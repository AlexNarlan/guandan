import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import type { Seat as EngineSeat } from '../../src/core/Deck';
import { beginTribute, completeTribute } from '../../src/core/TributeManager';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { returnCardOptions } from '../../src/core/ai_v2/adapter';
import { playRound } from '../../src/core/ai_v2/harness';
import { relativeSeatOf } from '../../src/core/ai_v2/seats';
import type { AIConfig } from '../../src/core/ai_v2/config';
import type { Agent, Card, Level, Observation, Seat } from '../../src/core/ai_v2/types';

const START_LEVEL: Level = '2';

/** M3 基线：teamCooperation = false 时决策与进还贡都退化为 M3 行为（含 options[0] 默认还贡） */
const M3_BASELINE_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, teamCooperation: false };

function agentFor(m4Seats: readonly Seat[], rel: Seat): Agent {
  return m4Seats.includes(rel)
    ? new HeuristicAgent()
    : new HeuristicAgent({ config: M3_BASELINE_CONFIG });
}

function buildAgents(m4Seats: readonly Seat[]): Record<Seat, Agent> {
  return {
    0: agentFor(m4Seats, 0),
    1: agentFor(m4Seats, 1),
    2: agentFor(m4Seats, 2),
    3: agentFor(m4Seats, 3),
  };
}

/** 还贡决策用的最小 Observation（hand = 完成进贡后的手牌；belief.update 会据此初始化 unseen） */
function returnObservation(
  hand: readonly Card[],
  level: Level,
  handCounts: Record<EngineSeat, number>,
): Observation {
  return {
    hand,
    handCounts: {
      0: handCounts.north,
      1: handCounts.east,
      2: handCounts.south,
      3: handCounts.west,
    },
    playHistory: [],
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: [],
    level,
    tribute: null,
  };
}

interface DualOutcome {
  m4Won1: boolean;
  upgrade1: number;
  m4Won2: boolean;
  upgrade2: number;
  net: number;
  resisted: boolean;
  doubleTribute: boolean;
  returnBackDiff: { diffs: number; total: number } | null;
}

function playDualRound(
  dealIdx: number,
  m4Seats: readonly Seat[],
  countReturnDiffs: boolean,
): DualOutcome {
  // ---- 第 1 局：首局发牌（无进贡），明牌持有者先出 ----
  const deal1 = dealCards(START_LEVEL, mulberry32(20260401 + dealIdx * 6151));
  const out1 = playRound(
    {
      level: START_LEVEL,
      roundNumber: 1,
      hands: deal1.hands,
      firstLead: deal1.markedCardOwner,
    },
    buildAgents(m4Seats),
  );
  const result1 = out1.result;
  const m4Won1 = m4Seats.includes(out1.ranking.first);

  // ---- 第 2 局：按上一局结果确定级数、真实执行进贡 / 还贡（TributeManager） ----
  const level2 = result1.nextLevel;
  const deal2 = dealCards(level2, mulberry32(20260501 + dealIdx * 7919));
  const context = beginTribute({
    previousResult: result1,
    hands: deal2.hands,
    level: level2,
  });

  const returnCards: Partial<Record<EngineSeat, Card>> = {};
  const returnDiffSample = countReturnDiffs ? { diffs: 0, total: 0 } : null;
  const layout: Record<EngineSeat, number> = {
    north: context.hands.north.length,
    east: context.hands.east.length,
    south: context.hands.south.length,
    west: context.hands.west.length,
  };

  for (const absSeat of context.returnSeats) {
    const rel = relativeSeatOf(absSeat);
    const hand = context.hands[absSeat];
    const options = returnCardOptions(hand, level2);
    const observation = returnObservation(hand, level2, layout);
    returnCards[absSeat] = agentFor(m4Seats, rel).chooseReturn(observation, options);

    // 抽样统计：同一手牌上模块 E 与 M3 默认（options[0]）的还贡选择是否不同
    if (returnDiffSample) {
      const m4Choice = new HeuristicAgent().chooseReturn(observation, options);
      const m3Choice = new HeuristicAgent({ config: M3_BASELINE_CONFIG }).chooseReturn(
        observation,
        options,
      );
      returnDiffSample.total += 1;
      if (m4Choice.id !== m3Choice.id) returnDiffSample.diffs += 1;
    }
  }

  const settlement = completeTribute(context, { returnCards }, {});

  // ---- 第 2 局开打（fresh agents） ----
  const out2 = playRound(
    {
      level: level2,
      roundNumber: 2,
      hands: settlement.hands,
      firstLead: settlement.firstLead,
    },
    buildAgents(m4Seats),
  );
  const m4Won2 = m4Seats.includes(out2.ranking.first);
  const upgrade1 = out1.ranking.upgrade;
  const upgrade2 = out2.ranking.upgrade;

  return {
    m4Won1,
    upgrade1,
    m4Won2,
    upgrade2,
    net: (m4Won1 ? upgrade1 : -upgrade1) + (m4Won2 ? upgrade2 : -upgrade2),
    resisted: context.resisted,
    doubleTribute: context.mode === 'double',
    returnBackDiff: returnDiffSample,
  };
}

function ratioCi(successes: number, total: number): { rate: number; low: number; high: number } {
  const rate = successes / total;
  const se = Math.sqrt((rate * (1 - rate)) / total);
  return { rate, low: Math.max(0, rate - 1.96 * se), high: Math.min(1, rate + 1.96 * se) };
}

function meanCi(values: readonly number[]): { mean: number; low: number; high: number } {
  const n = values.length;
  const mean = values.reduce((sum, value) => sum + value, 0) / n;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1);
  const se = Math.sqrt(variance / n);
  return { mean, low: mean - 1.96 * se, high: mean + 1.96 * se };
}

describe('M4 双局连打复盘赛（含真实进贡/还贡，独立基准，不随 npm test 运行）', () => {
  it('400 副牌 × 2 = 800 个双局：第 2 局（含模块 E 进还贡）应显著正收益', () => {
    const deals = 400;
    let duals = 0;
    let wins1 = 0;
    let wins2 = 0;
    const netValues: number[] = [];
    const net2Values: number[] = [];
    let resisted = 0;
    let doubles = 0;
    let diffDiffs = 0;
    let diffTotal = 0;
    const start = performance.now();

    for (let dealIdx = 0; dealIdx < deals; dealIdx += 1) {
      for (const m4Seats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
        const outcome = playDualRound(dealIdx, m4Seats, dealIdx < 80);
        duals += 1;
        if (outcome.m4Won1) wins1 += 1;
        if (outcome.m4Won2) wins2 += 1;
        netValues.push(outcome.net);
        net2Values.push(outcome.m4Won2 ? outcome.upgrade2 : -outcome.upgrade2);
        if (outcome.resisted) resisted += 1;
        if (outcome.doubleTribute) doubles += 1;
        if (outcome.returnBackDiff) {
          diffDiffs += outcome.returnBackDiff.diffs;
          diffTotal += outcome.returnBackDiff.total;
        }
      }
    }

    const elapsed = (performance.now() - start) / 1000;
    const r1 = ratioCi(wins1, duals);
    const r2 = ratioCi(wins2, duals);
    const netAll = meanCi(netValues);
    const net2 = meanCi(net2Values);
    const fmtPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
    const fmt = (x: number): string => `${x >= 0 ? '+' : ''}${x.toFixed(3)}`;
    console.log(
      `【M4 双局连打复盘赛】${deals} 副牌 × 2（对调座位）= ${duals} 个双局；耗时 ${elapsed.toFixed(0)}s\n` +
        `  第1局（无进贡，对照）M4 胜率 ${fmtPct(r1.rate)}，95% CI [${fmtPct(r1.low)}, ${fmtPct(r1.high)}]\n` +
        `  第2局（含真实进贡/还贡）M4 胜率 ${fmtPct(r2.rate)}，95% CI [${fmtPct(r2.low)}, ${fmtPct(r2.high)}]\n` +
        `  两局总升级净胜：平均 ${fmt(netAll.mean)}，95% CI [${fmt(netAll.low)}, ${fmt(netAll.high)}]\n` +
        `  第2局升级净胜：平均 ${fmt(net2.mean)}，95% CI [${fmt(net2.low)}, ${fmt(net2.high)}]\n` +
        `  进贡情况：抗贡 ${resisted} / 双贡 ${doubles} / 其余单贡；模块 E 与 M3 默认还贡选择不同 ${diffDiffs}/${diffTotal} 次（前 80 副牌抽样）`,
    );

    // 验收：包含模块 E 的连打复盘赛中应表现出显著正收益
    // （第 2 局胜率 95% CI 下界 > 50%，或两局总升级净胜 95% CI 下界 > 0）
    expect(r2.low > 0.5 || netAll.low > 0).toBe(true);
  }, 1_800_000);
});

