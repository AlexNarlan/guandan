/// <reference types="node" />
/**
 * Phase 4 — E4 消融（直接对战，确定性预算、同牌配对 ≥2000 局/场）
 *
 * 两场直接对战（按 v2 计划）：
 *   Match 1（规则代价）：B（旧大师 + H6/H7，搜索关闭 = DanZeroSearchAgent forceQuick）
 *                        vs A（旧大师，纯 argmax = DanZeroAgent）
 *   Match 2（搜索代价）：C（新大师，balanced/tactical + 确定性预算）
 *                        vs B（旧大师 + H6/H7，forceQuick）
 *
 * 两臂均用哨兵口径；按副聚类给第一臂的配对净分 95% CI。
 * 判读：Match1 的净分 CI 下界 < 0 → H6/H7 有规则代价；Match2 的净分 CI 下界 > 0 → 搜索有正收益。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/e4Ablation.test.ts
 */
import { describe, expect, it } from 'vitest';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DEAL_SEED_BASE, summarizeOutcomes } from './duelCore';
import type { DuelConfig, GameOutcome } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEAL_COUNT = envNumber('E4_DEALS', 1000);
const WORKERS = envNumber('E4_WORKERS', 8);
const NODE_BUDGET = envNumber('E4_NODE_BUDGET', 11);
const TERMINAL_WEIGHT = envNumber('E4_TERMINAL_WEIGHT', 100);

const SEARCH_PARAMS = {
  ...searchParametersForTier('balanced'),
  budgetMs: 1_000_000_000,
  nodeBudget: NODE_BUDGET,
  terminalUpgradeWeight: TERMINAL_WEIGHT,
  // 保持 E4 基线可复现：显式关闭 6.5 行预算与 7 rollout 层（只按 nodeBudget + budgetMs 的确定性口径）
  rowBudget: undefined,
  rolloutTotalCards: undefined,
};

function baseConfig(): DuelConfig {
  return {
    dealCount: DEAL_COUNT,
    seedBase: DEAL_SEED_BASE,
    newMasterTier: 'balanced',
    newMasterTrigger: 'tactical',
    newMasterParams: SEARCH_PARAMS,
    newMasterUseMinusOneForPassOnly: true,
    oldMasterUseMinusOneForPassOnly: true,
    collectProbe: false,
    refereeMaxPerGame: 0,
  };
}

interface MeanCI {
  readonly n: number;
  readonly mean: number;
  readonly ciLow: number;
  readonly ciHigh: number;
}

/** 按副聚类的配对均值 95% CI（每副 2 局） */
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

function reportMatch(label: string, first: string, second: string, outcomes: readonly GameOutcome[]): string[] {
  const summary = summarizeOutcomes(outcomes);
  const total = summary.total;
  const n = Math.max(1, total.games);
  const net = clusterMeanCI(firstArmValues(outcomes));
  const ci = (v: number): string => `${(v * 100).toFixed(1)}%`;
  const rate1 = total.newMaster.wins / n;
  const low1 = Math.max(0, rate1 - 1.96 * Math.sqrt((rate1 * (1 - rate1)) / n));
  const high1 = Math.min(1, rate1 + 1.96 * Math.sqrt((rate1 * (1 - rate1)) / n));
  return [
    `================ ${label} ================`,
    `规模：${DEAL_COUNT} 副 × 2 = ${total.games} 局；worker=${WORKERS}；且双方哨兵；C 臂参数：nodeBudget=${NODE_BUDGET}, budgetMs=1e9, terminalUpgradeWeight=${TERMINAL_WEIGHT}`,
    `  ${first}：胜 ${total.newMaster.wins} 局，胜率 ${ci(rate1)}，95% CI [${ci(low1)}, ${ci(high1)}]，平均每局净升级分 ${net.mean.toFixed(3)}（按副聚类 95% CI [${net.ciLow.toFixed(3)}, ${net.ciHigh.toFixed(3)}]）`,
    `  ${second}：胜 ${total.oldMaster.wins} 局，胜率 ${ci(total.oldMaster.wins / n)}，平均每局净升级分 ${(-net.mean).toFixed(3)}`,
    `  H6/H7 行为体检（第一臂 vs 第二臂）：同花顺压队友 ${summary.newViolations.straightFlushOverPartner} vs ${summary.oldViolations.straightFlushOverPartner}；非收尾炸队友 ${summary.newViolations.bombOverPartnerNonFinisher} vs ${summary.oldViolations.bombOverPartnerNonFinisher}`,
  ];
}

describe('E4 消融：规则代价（B vs A）与搜索代价（C vs B）', () => {
  it('两场直接对战（各 ≥2000 局）+ 按副聚类配对净分 CI 判读', async () => {
    // Match 1：B（旧大师 + H6/H7，forceQuick） vs A（旧大师，纯 argmax）
    const match1 = await runDuelParallel(
      { ...baseConfig(), newMasterForceQuick: true, oldMasterForceQuick: false },
      WORKERS,
    );
    // Match 2：C（新大师 balanced/tactical，确定性预算） vs B（旧大师 + H6/H7，forceQuick）
    const match2 = await runDuelParallel(
      { ...baseConfig(), newMasterForceQuick: false, oldMasterForceQuick: true },
      WORKERS,
    );
    expect(match1).toHaveLength(DEAL_COUNT * 2);
    expect(match2).toHaveLength(DEAL_COUNT * 2);

    const net1 = clusterMeanCI(firstArmValues(match1));
    const net2 = clusterMeanCI(firstArmValues(match2));
    const lines = [
      ...reportMatch('Match 1 规则代价：B（旧大师+H6/H7，搜索关） vs A（旧大师，纯 argmax）', 'B 臂', 'A 臂', match1),
      `  【门1】规则代价：B 相对 A 的配对净分 CI 下界 = ${net1.ciLow.toFixed(3)} → ${
        net1.ciLow < 0 && net1.ciHigh < 0 ? '规则显著有代价' : net1.ciLow <= 0 ? '规则无损/轻微代价（CI 跨 0）' : '规则反而更好'
      }`,
      ...reportMatch('Match 2 搜索代价：C（新大师 balanced/tactical） vs B（旧大师+H6/H7）', 'C 臂', 'B 臂', match2),
      `  【门2】搜索代价：C 相对 B 的配对净分 CI = [${net2.ciLow.toFixed(3)}, ${net2.ciHigh.toFixed(3)}] → ${
        net2.ciLow > 0 ? '搜索有正收益' : net2.ciHigh < 0 ? '搜索显著为负' : '搜索无显著收益（CI 跨 0）'
      }`,
    ];
    console.log(lines.join('\n'));
  }, 1_800_000);
});

