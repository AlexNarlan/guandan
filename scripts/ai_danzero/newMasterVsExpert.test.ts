/// <reference types="node" />
/**
 * 新大师（DanZeroSearchAgent balanced/tactical，默认含 rollout 改判层）
 *   vs 困难档 Expert（ai_v2 HeuristicAgent，configForDifficulty('hard', tuned) —— 与 danzeroVsExpertBenchmark 同一对手）
 *
 * 2000 局（1000 副 × 2 对调座位）、双方同副配对、按副聚类 95% CI；
 * 新大师 = DanZeroSearchAgent（层 1 NN argmax + 残局 rollout 层 + H6/H7），哨兵口径；
 * WASM 加速：MASTER_DUEL_WASM=1（rollout 层需要 wasm，JS 后端会自动跳过本层）。
 *
 * 运行：
 *   MASTER_DUEL_WASM=1 NVX_DEALS=1000 NVX_WORKERS=8 \
 *   npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/newMasterVsExpert.test.ts
 * 环境：NVX_DEALS=1000、NVX_WORKERS=8、NVX_REFEREE=0（每局裁判改判点数，可选）。
 */
import { describe, expect, it } from 'vitest';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DEAL_SEED_BASE, formatRefereeSummary, summarizeOutcomes } from './duelCore';
import type { DuelConfig, GameOutcome } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEAL_COUNT = envNumber('NVX_DEALS', 1000);
const WORKERS = envNumber('NVX_WORKERS', 8);
const REFEREE_FORKS = envNumber('NVX_REFEREE', 0);
const PARAMS: DanZeroSearchParameters = { ...searchParametersForTier('balanced') };

interface MeanCI {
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
  if (n === 0) return { mean: 0, ciLow: 0, ciHigh: 0 };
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
  return { mean, ciLow: mean - half, ciHigh: mean + half };
}

function firstArmValues(outcomes: readonly GameOutcome[]): Array<{ dealIndex: number; value: number }> {
  return outcomes.map((outcome) => ({
    dealIndex: outcome.dealIndex,
    value: outcome.newWon ? outcome.upgrade : -outcome.upgrade,
  }));
}

describe('新大师（rollout 层） vs 困难档 Expert', () => {
  it('2000 局配对复式对抗：胜率 / 净升级分 CI / 探针', async () => {
    const config: DuelConfig = {
      dealCount: DEAL_COUNT,
      seedBase: DEAL_SEED_BASE,
      newMasterTier: 'balanced',
      newMasterTrigger: 'tactical',
      newMasterParams: PARAMS,
      newMasterUseMinusOneForPassOnly: true,
      oldMasterUseMinusOneForPassOnly: true,
      oldMasterExpert: true,
      collectProbe: true,
      refereeMaxPerGame: REFEREE_FORKS,
    };
    const outcomes = await runDuelParallel(config, WORKERS);
    expect(outcomes).toHaveLength(DEAL_COUNT * 2);

    const summary = summarizeOutcomes(outcomes);
    const total = summary.total;
    const n = Math.max(1, total.games);
    const net = clusterMeanCI(firstArmValues(outcomes));
    const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
    const rate = total.newMaster.wins / n;
    const se = Math.sqrt((rate * (1 - rate)) / n);
    const probe = summary.probe;
    const lines = [
      '================ 新大师（DanZeroSearchAgent balanced + rollout 层） vs 困难档 Expert ================',
      `规模：${DEAL_COUNT} 副 × 2 = ${total.games} 局；worker=${WORKERS}；新大师哨兵；` +
        `新大师参数：rolloutTotalCards=${PARAMS.rolloutTotalCards}, rolloutWorlds=${PARAMS.rolloutWorlds}, ` +
        `rolloutCandidates=${PARAMS.rolloutCandidates}, rolloutBudgetMs=${PARAMS.rolloutBudgetMs}, rowBudget=${PARAMS.rowBudget}`,
      `  新大师：胜 ${total.newMaster.wins} 局，胜率 ${pct(rate)}（95% 独立 CI [${pct(Math.max(0, rate - 1.96 * se))}, ${pct(Math.min(1, rate + 1.96 * se))}]），` +
        `每局净升级分 ${net.mean.toFixed(3)}（按副聚类 95% CI [${net.ciLow.toFixed(3)}, ${net.ciHigh.toFixed(3)}]）`,
      `  困难档 Expert：胜 ${total.oldMaster.wins} 局，胜率 ${pct(total.oldMaster.wins / n)}，每局净升级分 ${(-net.mean).toFixed(3)}`,
      `  决策分布（新大师）：短路 ${total.modes.shortcut} / 直觉 ${total.modes.quick} / full ${total.modes.full}；` +
        `探针：full ${probe.fullDecisions} 次，改判率 ${pct(probe.overrideRate)}；rollout 层 ${probe.rolloutDecisions} 次，提交改判 ${probe.rolloutCommitted} 次（${pct(probe.rolloutCommitRate)}）`,
      `  平均单步耗时：新大师 ${(total.newMaster.decisionMs / Math.max(1, total.newMaster.decisionCalls)).toFixed(1)} ms（${total.newMaster.decisionCalls} 步） vs 困难档 ${(total.oldMaster.decisionMs / Math.max(1, total.oldMaster.decisionCalls)).toFixed(1)} ms（${total.oldMaster.decisionCalls} 步）`,
      formatRefereeSummary(summary.referee),
    ];
    console.log(lines.join('\n'));
  }, 3_600_000);
});
