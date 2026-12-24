/// <reference types="node" />
/**
 * Phase 7 验收 — rollout 改判层（C7：balanced/tactical + rollout 层） vs B（旧大师 + H6/H7，forceQuick）
 *
 * 配对直接对战（≥2000 局 = 1000 副 × 2），双方哨兵，同副换座配对，按副聚类 95% CI；
 * 可选同局改判裁判（refDelta 真实手牌分叉，CI 复核）。
 * 判定门（v2 Phase 7）：配对净分 CI 下界 > 0（且裁判 CI 不显著为负）。
 *
 * 运行：
 *   MASTER_DUEL_WASM=1 P7_DEALS=1000 P7_WORKERS=8 \
 *   npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/phase7RolloutDuel.test.ts
 * 环境：P7_ROLLOUT_TOTAL=20（窗口）、P7_WORLDS=16、P7_TOPK=3、P7_MARGIN=1.5、
 *       P7_REFEREE_FORKS=2（每局最多裁判的改判点数；0=关闭）、
 *       P7_ROW_BUDGET（可选：覆盖 balanced 默认 64；-1 = 关闭行预算）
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

const DEAL_COUNT = envNumber('P7_DEALS', 1000);
const WORKERS = envNumber('P7_WORKERS', 8);
const ROLLOUT_TOTAL = envNumber('P7_ROLLOUT_TOTAL', 20);
const ROLLOUT_WORLDS = envNumber('P7_WORLDS', 16);
const ROLLOUT_TOPK = envNumber('P7_TOPK', 3);
const ROLLOUT_MARGIN = envNumber('P7_MARGIN', 1.5);
const REFEREE_FORKS = envNumber('P7_REFEREE_FORKS', 2);
const ROW_BUDGET_OVERRIDE = envNumber('P7_ROW_BUDGET', 64);
/** Phase 7 rollout 层单步预算（ms）；缺省 = 档位默认（balanced=250） */
const ROLLOUT_BUDGET_ENV = envNumber('P7_ROLLOUT_BUDGET', 0);
const ROLLOUT_BUDGET = ROLLOUT_BUDGET_ENV > 0 ? ROLLOUT_BUDGET_ENV : undefined;

const SEARCH_PARAMS: DanZeroSearchParameters = {
  ...searchParametersForTier('balanced'),
  rolloutTotalCards: ROLLOUT_TOTAL,
  rolloutWorlds: ROLLOUT_WORLDS,
  rolloutCandidates: ROLLOUT_TOPK,
  rolloutMinWorlds: ROLLOUT_WORLDS,
  rolloutMarginSE: ROLLOUT_MARGIN,
  ...(ROLLOUT_BUDGET !== undefined ? { rolloutBudgetMs: ROLLOUT_BUDGET } : {}),
  rowBudget: ROW_BUDGET_OVERRIDE < 0 ? undefined : ROW_BUDGET_OVERRIDE,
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
    oldMasterForceQuick: true, // B 臂 = 旧大师 + H6/H7（搜索关闭）
    collectProbe: true,
    refereeMaxPerGame: REFEREE_FORKS,
  };
}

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

describe('Phase 7 — rollout 改判层（C7） vs 旧大师+H6/H7（B）', () => {
  it('直接对战 ≥2000 局 + 按副聚类配对净分 CI 判读 + 裁判 CI 复核', async () => {
    const outcomes = await runDuelParallel(baseConfig(), WORKERS);
    expect(outcomes).toHaveLength(DEAL_COUNT * 2);

    const summary = summarizeOutcomes(outcomes);
    const total = summary.total;
    const n = Math.max(1, total.games);
    const net = clusterMeanCI(firstArmValues(outcomes));
    const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
    const probe = summary.probe;
    const rate = total.newMaster.wins / n;
    const seRate = Math.sqrt((rate * (1 - rate)) / n);
    const lines = [
      '================ Phase 7 rollout 改判层（C7） vs B（旧大师 + H6/H7） ================',
      `规模：${DEAL_COUNT} 副 × 2 = ${total.games} 局；worker=${WORKERS}；双方哨兵；` +
        `C7 参数：rolloutTotalCards=${ROLLOUT_TOTAL}, rolloutWorlds=${ROLLOUT_WORLDS}, rolloutCandidates=${ROLLOUT_TOPK}, ` +
        `rolloutMinWorlds=${ROLLOUT_WORLDS}, rolloutMarginSE=${ROLLOUT_MARGIN}, ` +
        `rolloutBudgetMs=${ROLLOUT_BUDGET ?? `${SEARCH_PARAMS.rolloutBudgetMs}(默认)`}, rowBudget=${ROW_BUDGET_OVERRIDE < 0 ? 'off' : ROW_BUDGET_OVERRIDE}`,
      `  C7 臂：胜 ${total.newMaster.wins} 局，胜率 ${pct(rate)}（95% 独立 CI [${pct(Math.max(0, rate - 1.96 * seRate))}, ${pct(Math.min(1, rate + 1.96 * seRate))}]），` +
        `每局净升级分 ${net.mean.toFixed(3)}（按副聚类 95% CI [${net.ciLow.toFixed(3)}, ${net.ciHigh.toFixed(3)}]）`,
      `  B 臂：胜 ${total.oldMaster.wins} 局，胜率 ${pct(total.oldMaster.wins / n)}，每局净升级分 ${(-net.mean).toFixed(3)}`,
      `  决策分布（C7）：短路 ${total.modes.shortcut} / 直觉 ${total.modes.quick} / full ${total.modes.full}；` +
        `探针：full ${probe.fullDecisions} 次，改判率 ${pct(probe.overrideRate)}；rollout 层 ${probe.rolloutDecisions} 次，提交改判 ${probe.rolloutCommitted} 次（${pct(probe.rolloutCommitRate)}）`,
      `  H6/H7 行为体检（C7 vs B）：同花顺压队友 ${summary.newViolations.straightFlushOverPartner} vs ${summary.oldViolations.straightFlushOverPartner}；` +
        `非收尾炸队友 ${summary.newViolations.bombOverPartnerNonFinisher} vs ${summary.oldViolations.bombOverPartnerNonFinisher}`,
      formatRefereeSummary(summary.referee),
      `【门】配对净分 CI 下界 = ${net.ciLow.toFixed(3)} → ${net.ciLow > 0 ? '> 0，通过（C7 显著优于 B/旧大师）' : net.ciHigh < 0 ? '< 0，显著更差（止损）' : '跨 0，无显著收益'}`,
    ];
    console.log(lines.join('\n'));
  }, 3_600_000);
});
