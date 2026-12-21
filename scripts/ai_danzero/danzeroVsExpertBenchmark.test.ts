/// <reference types="node" />
/**
 * DanZero（大师）vs 困难级 Expert 复式对抗赛（独立基准，不随 npm test 运行）
 *
 * 规模：50 副牌 × 2（同一副牌对调座位各打一局） = 100 局
 * - 第一轮：南/北（相对座位 0/2）为大师 DanZero 队 vs 东/西（1/3）为困难级 Expert 队
 * - 第二轮：南/北为困难级 Expert 队 vs 东/西为大师 DanZero 队
 *
 * 对手「困难级 Expert」= ai_v2 困难档（调优参数 + 残局 PIMC 搜索 100 采样）。
 * DanZero 侧使用与困难档相同的进还贡配置；单局基准（首局发牌、无进贡）。
 *
 * 统计输出：双方胜场 / 胜率（95% CI）、平均每局净升级分、单步决策平均耗时对比。
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import { playRound } from '../../src/core/ai_v2/harness';
import type {
  Agent,
  AgentAction,
  Card,
  Combo,
  Observation,
  Seat,
} from '../../src/core/ai_v2/types';
import { makeDeals } from '../ai-v2/m6Tuner';

const DEAL_COUNT = 50;
const DEAL_SEED_BASE = 20261221;
const TUNED_JSON_PATH = resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json');
const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');

/** 相对座位 0/2 = 南/北队，1/3 = 东/西队（playRound 默认 base='north'） */
const ROUND_MATCHUPS: readonly { readonly label: string; readonly danzeroSeats: readonly Seat[] }[] = [
  { label: '第一轮：南/北=DanZero vs 东/西=Expert', danzeroSeats: [0, 2] },
  { label: '第二轮：南/北=Expert vs 东/西=DanZero', danzeroSeats: [1, 3] },
];

interface SideTotals {
  wins: number;
  netSum: number;
  decisionCalls: number;
  decisionMs: number;
}

interface MatchStats {
  games: number;
  danzero: SideTotals;
  expert: SideTotals;
}

function emptySide(): SideTotals {
  return { wins: 0, netSum: 0, decisionCalls: 0, decisionMs: 0 };
}

function emptyStats(): MatchStats {
  return { games: 0, danzero: emptySide(), expert: emptySide() };
}

interface DecisionTimer {
  calls: number;
  ms: number;
}

/** 仅包裹 chooseAction 计时（进还贡不参与本基准，直接委托） */
function timedAgent(agent: Agent, timer: DecisionTimer): Agent {
  return {
    name: agent.name,
    chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
      const startedAt = performance.now();
      const action = agent.chooseAction(observation, legal, canPass);
      timer.ms += performance.now() - startedAt;
      timer.calls += 1;
      return action;
    },
    chooseTribute(observation: Observation, options: readonly Card[]): Card {
      return agent.chooseTribute(observation, options);
    },
    chooseReturn(observation: Observation, options: readonly Card[]): Card {
      return agent.chooseReturn(observation, options);
    },
  };
}

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function signed(value: number, digits = 3): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

function ci95(rate: number, n: number): readonly [number, number] {
  if (n === 0) return [0, 0];
  const se = Math.sqrt((rate * (1 - rate)) / n);
  return [Math.max(0, rate - 1.96 * se), Math.min(1, rate + 1.96 * se)];
}

function avgDecisionMs(side: SideTotals): number {
  return side.decisionCalls === 0 ? 0 : side.decisionMs / side.decisionCalls;
}

function describeStats(label: string, stats: MatchStats): string {
  const n = Math.max(1, stats.games);
  const danzeroRate = stats.danzero.wins / n;
  const expertRate = stats.expert.wins / n;
  const [dLow, dHigh] = ci95(danzeroRate, n);
  const [eLow, eHigh] = ci95(expertRate, n);
  const danzeroMs = avgDecisionMs(stats.danzero);
  const expertMs = avgDecisionMs(stats.expert);
  const speedup = danzeroMs > 0 ? expertMs / danzeroMs : 0;
  return [
    `【${label}】共 ${stats.games} 局`,
    `  大师 DanZero：胜 ${stats.danzero.wins} 局，胜率 ${pct(danzeroRate)}，95% CI [${pct(dLow)}, ${pct(dHigh)}]，平均每局净升级分 ${signed(stats.danzero.netSum / n)}`,
    `  困难级 Expert：胜 ${stats.expert.wins} 局，胜率 ${pct(expertRate)}，95% CI [${pct(eLow)}, ${pct(eHigh)}]，平均每局净升级分 ${signed(stats.expert.netSum / n)}`,
    `  单步决策平均耗时：DanZero ${danzeroMs.toFixed(3)} ms（${stats.danzero.decisionCalls} 步） vs Expert ${expertMs.toFixed(3)} ms（${stats.expert.decisionCalls} 步） → DanZero 快 ${speedup.toFixed(1)}×`,
  ].join('\n');
}

describe('DanZero（大师）vs 困难级 Expert 复式对抗赛（50 副 × 2 对调座位 = 100 局）', () => {
  it('输出双方胜场 / 胜率（95% CI）/ 平均净升级分 / 单步决策耗时对比', () => {
    const tunedBase = loadAIConfig(readFileSync(TUNED_JSON_PATH, 'utf8'));
    const expertConfig = configForDifficulty('hard', tunedBase) as AIConfig;
    const model = new DanZeroModel(readFileSync(WEIGHTS_PATH));
    const deals = makeDeals(DEAL_COUNT, DEAL_SEED_BASE);
    expect(deals).toHaveLength(DEAL_COUNT);

    const perRound = ROUND_MATCHUPS.map(() => emptyStats());
    const total = emptyStats();
    const startedAll = performance.now();

    for (let i = 0; i < deals.length; i += 1) {
      const deal = deals[i];
      for (let roundIndex = 0; roundIndex < ROUND_MATCHUPS.length; roundIndex += 1) {
        const matchup = ROUND_MATCHUPS[roundIndex];
        const danzeroTimer: DecisionTimer = { calls: 0, ms: 0 };
        const expertTimer: DecisionTimer = { calls: 0, ms: 0 };
        const makeAgent = (seat: Seat): Agent => {
          if (matchup.danzeroSeats.includes(seat)) {
            return timedAgent(
              new DanZeroAgent({ model, config: expertConfig, name: `danzero-${seat}` }),
              danzeroTimer,
            );
          }
          return timedAgent(
            new HeuristicAgent({ config: expertConfig, name: `expert-${seat}` }),
            expertTimer,
          );
        };
        const agents: Record<Seat, Agent> = {
          0: makeAgent(0),
          1: makeAgent(1),
          2: makeAgent(2),
          3: makeAgent(3),
        };
        const outcome = playRound(
          { level: deal.level, roundNumber: 1, hands: deal.hands, firstLead: deal.firstLead },
          agents,
        );
        const danzeroWon = matchup.danzeroSeats.includes(outcome.ranking.first);
        const net = danzeroWon ? outcome.ranking.upgrade : -outcome.ranking.upgrade;

        for (const stats of [perRound[roundIndex], total]) {
          stats.games += 1;
          if (danzeroWon) stats.danzero.wins += 1;
          else stats.expert.wins += 1;
          stats.danzero.netSum += net;
          stats.expert.netSum -= net;
          stats.danzero.decisionCalls += danzeroTimer.calls;
          stats.danzero.decisionMs += danzeroTimer.ms;
          stats.expert.decisionCalls += expertTimer.calls;
          stats.expert.decisionMs += expertTimer.ms;
        }
      }
      if ((i + 1) % 10 === 0) {
        const elapsed = ((performance.now() - startedAll) / 1000).toFixed(1);
        console.log(
          `【进度】${i + 1}/${DEAL_COUNT} 副（${total.games} 局）：DanZero 胜 ${total.danzero.wins}，Expert 胜 ${total.expert.wins}，已用 ${elapsed}s`,
        );
      }
    }

    const elapsedSec = ((performance.now() - startedAll) / 1000).toFixed(1);
    console.log(
      [
        '================ DanZero（大师）vs 困难级 Expert 复式对抗赛 ================',
        ...ROUND_MATCHUPS.map((matchup, index) => describeStats(matchup.label, perRound[index])),
        describeStats(`总计（${DEAL_COUNT} 副 × 2 对调座位）`, total),
        `全场耗时：${elapsedSec} s`,
      ].join('\n'),
    );

    expect(total.games).toBe(DEAL_COUNT * 2);
    expect(total.danzero.wins + total.expert.wins).toBe(total.games);
    expect(total.danzero.decisionCalls).toBeGreaterThan(0);
    expect(total.expert.decisionCalls).toBeGreaterThan(0);
  }, 1_800_000);
});

