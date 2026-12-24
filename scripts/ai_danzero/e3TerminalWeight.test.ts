/// <reference types="node" />
/**
 * Phase 3 — E3：终局权重 `terminalUpgradeWeight` 100 → 1（确定性预算、同牌配对 ≥2000 局）
 *
 * 背景：E2 探针显示 full 决策里含终局命中的占 5.5%（终局叶子 3322 个 / 37042 决策），
 * 且 Q 的实测范围约 [−4.5, +4.1]（E2c 校准 bias +0.87）——终局 ±100~300 与 Q 量级差 2 个数量级。
 * 本实验：两臂都用 balanced/tactical + 确定性预算（budgetMs 极大、nodeBudget=11 复刻现网量），
 * 仅 `terminalUpgradeWeight` 不同（100 vs 1），同一批牌、双方哨兵、各 2000 局；
 * 用**配对差**（同副换座两局为一对，按副聚类）的 95% CI 判定。
 *
 * 决策门（v2）：weight=1 相对 weight=100 的配对净分（或胜率差）95% CI 下界 > 0 → 改默认为 1；
 *               CI 跨 0 → 记录原因与数据，暂不改默认。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/e3TerminalWeight.test.ts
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

const DEAL_COUNT = envNumber('E3_DEALS', 1000);
const WORKERS = envNumber('E3_WORKERS', 8);
const NODE_BUDGET = envNumber('E3_NODE_BUDGET', 11);

function makeConfig(terminalWeight: number): DuelConfig {
  return {
    dealCount: DEAL_COUNT,
    seedBase: DEAL_SEED_BASE,
    newMasterTier: 'balanced',
    newMasterTrigger: 'tactical',
    newMasterParams: {
      ...searchParametersForTier('balanced'),
      budgetMs: 1_000_000_000,
      nodeBudget: NODE_BUDGET,
      terminalUpgradeWeight: terminalWeight,
      // 保持 E3 基线可复现：显式关闭 6.5 行预算与 7 rollout 层（只按 nodeBudget + budgetMs 的确定性口径）
      rowBudget: undefined,
      rolloutTotalCards: undefined,
    },
    newMasterUseMinusOneForPassOnly: true,
    oldMasterUseMinusOneForPassOnly: true,
    collectProbe: true,
    refereeMaxPerGame: 0,
  };
}

interface PairedStats {
  readonly n: number;
  readonly mean: number;
  readonly ciLow: number;
  readonly ciHigh: number;
}

/** 按副聚类的配对均值 95% CI（cluster-robust；每副 2 局） */
function clusterPaired(
  samples: readonly { readonly dealIndex: number; readonly value: number }[],
): PairedStats {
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

function gameValue(outcome: GameOutcome): number {
  return outcome.newWon ? outcome.upgrade : -outcome.upgrade;
}

function gameKey(outcome: GameOutcome): string {
  return `${outcome.dealIndex}:${outcome.roundIndex}`;
}

describe('E3 终局权重 terminalUpgradeWeight 100 vs 1（确定性预算、同牌配对）', () => {
  it('两臂各 ≥2000 局 + 按副聚类配对 95% CI 判定', async () => {
    const armBase = await runDuelParallel(makeConfig(100), WORKERS); // weight=100（基线）
    const armOne = await runDuelParallel(makeConfig(1), WORKERS); // weight=1

    expect(armBase).toHaveLength(DEAL_COUNT * 2);
    expect(armOne).toHaveLength(DEAL_COUNT * 2);

    const baseSummary = summarizeOutcomes(armBase);
    const oneSummary = summarizeOutcomes(armOne);

    const baseByKey = new Map(armBase.map((o) => [gameKey(o), o] as const));
    const netDiffs: Array<{ dealIndex: number; value: number }> = [];
    const winDiffs: Array<{ dealIndex: number; value: number }> = [];
    let matched = 0;
    for (const one of armOne) {
      const base = baseByKey.get(gameKey(one));
      if (!base) continue;
      matched += 1;
      netDiffs.push({ dealIndex: one.dealIndex, value: gameValue(one) - gameValue(base) });
      winDiffs.push({
        dealIndex: one.dealIndex,
        value: (one.newWon ? 1 : 0) - (base.newWon ? 1 : 0),
      });
    }
    expect(matched).toBe(DEAL_COUNT * 2);
    const netPaired = clusterPaired(netDiffs);
    const winPaired = clusterPaired(winDiffs);

    const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
    const baseN = baseSummary.total;
    const oneN = oneSummary.total;
    console.log(
      [
        '================ E3 终局权重 100 vs 1（确定性预算 = budgetMs 极大 + nodeBudget=' +
          `${NODE_BUDGET}） ================`,
        `规模：${DEAL_COUNT} 副 × 2 = ${DEAL_COUNT * 2} 局 / 臂；worker=${WORKERS}`,
        `【arm A｜terminalUpgradeWeight=100】新大师胜率 ${pct(baseN.newMaster.wins / baseN.games)}（${baseN.newMaster.wins}/${baseN.games}），净升级分 ${(baseN.newMaster.netSum / baseN.games).toFixed(3)}；full ${baseSummary.probe.fullDecisions} 次，改判率 ${pct(baseSummary.probe.overrideRate)}，终局命中决策 ${pct(baseSummary.probe.terminalDecisionRate)}，终局叶子 ${baseSummary.probe.terminalLeaves}`,
        `【arm B｜terminalUpgradeWeight=1】  新大师胜率 ${pct(oneN.newMaster.wins / oneN.games)}（${oneN.newMaster.wins}/${oneN.games}），净升级分 ${(oneN.newMaster.netSum / oneN.games).toFixed(3)}；full ${oneSummary.probe.fullDecisions} 次，改判率 ${pct(oneSummary.probe.overrideRate)}，终局命中决策 ${pct(oneSummary.probe.terminalDecisionRate)}，终局叶子 ${oneSummary.probe.terminalLeaves}`,
        `【配对差（B − A，正=weight=1 更好）】n=${netPaired.n} 局（按副聚类）`,
        `  每局净升级分差：mean=${netPaired.mean.toFixed(3)}，95% CI [${netPaired.ciLow.toFixed(3)}, ${netPaired.ciHigh.toFixed(3)}]`,
        `  胜率差：mean=${(winPaired.mean * 100).toFixed(2)}pp，95% CI [${(winPaired.ciLow * 100).toFixed(2)}pp, ${(winPaired.ciHigh * 100).toFixed(2)}pp]`,
        `【E3 决策门】weight=1 是否明显更好（净分差或胜率差 95% CI 下界 > 0）？ ${
          netPaired.ciLow > 0 || winPaired.ciLow > 0 ? '是 → 建议改默认为 1' : '否 → 暂不改默认，记录数据'
        }`,
      ].join('\n'),
    );
  }, 1_800_000);
});

