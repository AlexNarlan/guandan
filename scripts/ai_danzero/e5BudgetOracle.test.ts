/// <reference types="node" />
/**
 * Phase 5 — E5：足预算 D=1 / 明牌（oracle 单世界）对照（确定性，双方哨兵，terminalUpgradeWeight=1）
 *
 * 两组（都 D=1、预算放开：budgetMs=1e9 + 固定 nodeBudget=100000、endgame=false、terminalUpgradeWeight=1）：
 *   组 1（采样）：K=24 采样世界；默认 50 副（100 局）看方向 —— 288 节点/决策，成本高
 *   组 2（oracle）：真实手牌单世界（OracleSearchAgent）；默认 1000 副（2000 局）
 * 对照都是同一个旧大师（哨兵、纯 argmax）；按副聚类给第一臂配对净分 95% CI。
 *
 * 读法（v2 计划）：
 *   - oracle 也赢不了 → 问题在叶子/回传/Q 偏置（不要先动 PIMC）；
 *   - oracle 赢、采样不赢 → 问题在 belief / PIMC；
 *   - 两组都赢 → 主要是预算问题。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/e5BudgetOracle.test.ts
 */
import { describe, expect, it } from 'vitest';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DEAL_SEED_BASE, formatRefereeSummary, summarizeOutcomes } from './duelCore';
import type { DuelConfig, GameOutcome } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const SAMPLED_DEALS = envNumber('E5_SAMPLED_DEALS', 50);
const ORACLE_DEALS = envNumber('E5_ORACLE_DEALS', 1000);
const WORKERS = envNumber('E5_WORKERS', 8);
/** 可选：每局最多裁判的改判点数（0 = 关闭）；用于「oracle 足预算下改判的真实 refDelta」诊断 */
const REFEREE_PER_GAME = envNumber('E5_REFEREE_PER_GAME', 0);
/** 可选：1 = 跳过采样组（只跑 oracle 组，搭配 REFEREE 做快速诊断） */
const SKIP_SAMPLED = envNumber('E5_SKIP_SAMPLED', 0) !== 0;

/** D=1、预算放开、终局权重=1（v2 计划：E5 固定 terminalUpgradeWeight=1） */
const D1_PARAMS = {
  ...searchParametersForTier('balanced'),
  depth: 1,
  endgame: false,
  budgetMs: 1_000_000_000,
  nodeBudget: 100_000,
  terminalUpgradeWeight: 1,
  // 保持 E5 基线可复现：显式关闭 6.5 行预算与 7 rollout 层（只按 nodeBudget + budgetMs 的确定性口径）
  rowBudget: undefined,
  rolloutTotalCards: undefined,
};

function makeConfig(dealCount: number, samples: number, oracle: boolean): DuelConfig {
  return {
    dealCount,
    seedBase: DEAL_SEED_BASE,
    newMasterTier: 'balanced',
    newMasterTrigger: 'tactical',
    newMasterParams: { ...D1_PARAMS, samples },
    newMasterUseMinusOneForPassOnly: true,
    oldMasterUseMinusOneForPassOnly: true,
    collectProbe: true,
    refereeMaxPerGame: REFEREE_PER_GAME,
    oracle,
  };
}

interface MeanCI {
  readonly n: number;
  readonly mean: number;
  readonly ciLow: number;
  readonly ciHigh: number;
}

function clusterMeanCI(
  samples: readonly { readonly dealIndex: number; readonly value: number }[],
): MeanCI {
  const clusters = new Map<number, number[]>();
  let sum = 0;
  for (const sample of samples) {
    const list = clusters.get(sample.dealIndex) ?? [];
    list.push(sample.value);
    clusters.set(sample.dealIndex, list);
    sum += sample.value;
  }
  const n = samples.length;
  if (n === 0) return { n: 0, mean: 0, ciLow: 0, ciHigh: 0 };
  const mean = sum / n;
  let acc = 0;
  for (const list of clusters.values()) {
    const c = list.length;
    const s = list.reduce((a, b) => a + b, 0);
    const diff = s - c * mean;
    acc += diff * diff;
  }
  const g = clusters.size;
  const correction = g > 1 ? g / (g - 1) : 1;
  const variance = (correction * acc) / (n * n);
  const half = 1.96 * Math.sqrt(Math.max(0, variance));
  return { n, mean, ciLow: mean - half, ciHigh: mean + half };
}

function firstArmValues(outcomes: readonly GameOutcome[]): Array<{ dealIndex: number; value: number }> {
  return outcomes.map((outcome) => ({
    dealIndex: outcome.dealIndex,
    value: outcome.newWon ? outcome.upgrade : -outcome.upgrade,
  }));
}

function reportGroup(label: string, outcomes: readonly GameOutcome[]): { lines: string[]; net: MeanCI } {
  const summary = summarizeOutcomes(outcomes);
  const total = summary.total;
  const n = Math.max(1, total.games);
  const net = clusterMeanCI(firstArmValues(outcomes));
  const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
  const probe = summary.probe;
  const lines = [
    `================ ${label} ================`,
    `  ${total.games} 局（${n / 2} 副 × 2）；worker=${WORKERS}；D=1、预算放开、terminalUpgradeWeight=1`,
    `  搜索臂胜率 ${pct(total.newMaster.wins / n)}（${total.newMaster.wins}/${total.games}），每局净升级分 ${net.mean.toFixed(3)}（按副聚类 95% CI [${net.ciLow.toFixed(3)}, ${net.ciHigh.toFixed(3)}]）`,
    `  旧大师胜率 ${pct(total.oldMaster.wins / n)}；搜索臂决策：短路 ${total.modes.shortcut} / 直觉 ${total.modes.quick} / full ${total.modes.full}`,
    `  探针：full ${probe.fullDecisions} 次，改判率 ${pct(probe.overrideRate)}，终局命中决策 ${pct(probe.terminalDecisionRate)}；每决策候选完成世界数(max) mean=${probe.candMax.mean.toFixed(2)}、mean-of-counts mean=${probe.candMean.mean.toFixed(2)}`,
  ];
  if (REFEREE_PER_GAME > 0) lines.push(...formatRefereeSummary(summary.referee).split('\n'));
  return { lines, net };
}

describe('E5 足预算（D=1）/ oracle 明牌对照（双方哨兵，terminalUpgradeWeight=1）', () => {
  it('采样组（K=24）与 oracle 单世界组各跑一局量级对比 + 判读', async () => {
    const sampledOutcomes = SKIP_SAMPLED
      ? []
      : await runDuelParallel(makeConfig(SAMPLED_DEALS, 24, false), WORKERS);
    const oracleOutcomes = await runDuelParallel(makeConfig(ORACLE_DEALS, 1, true), WORKERS);
    if (!SKIP_SAMPLED) expect(sampledOutcomes).toHaveLength(SAMPLED_DEALS * 2);
    expect(oracleOutcomes).toHaveLength(ORACLE_DEALS * 2);

    const sampled = SKIP_SAMPLED
      ? { lines: [] as string[], net: { n: 0, mean: 0, ciLow: 0, ciHigh: 0 } }
      : reportGroup(
          `组 1｜采样 K=24（D=1、预算放开、weight=1） vs 旧大师（哨兵）`,
          sampledOutcomes,
        );
    const oracle = reportGroup(
      `组 2｜oracle 真实手牌单世界（D=1、预算放开、weight=1） vs 旧大师（哨兵）`,
      oracleOutcomes,
    );
    const oracleWins = oracle.net.ciLow > 0;
    const sampledWins = sampled.net.ciLow > 0;
    const reading = oracleWins
      ? sampledWins
        ? '两组都赢 → 主要是预算问题（把预算/深度补上即可）'
        : 'oracle 赢、采样不赢 → 问题在 belief / PIMC（采样世界质量）'
      : 'oracle 也赢不了 → 问题在叶子/回传/Q 偏置（不要先动 PIMC）';

    console.log(
      [
        ...sampled.lines,
        ...oracle.lines,
        `【E5 判读】oracle 组净分 CI 下界=${oracle.net.ciLow.toFixed(3)}（${oracleWins ? '>0 赢' : '≤0 未赢'}）；采样组 CI 下界=${sampled.net.ciLow.toFixed(3)}（${sampledWins ? '>0 赢' : '≤0 未赢'}）`,
        `  → ${reading}`,
      ].join('\n'),
    );
  }, 1_800_000);
});

