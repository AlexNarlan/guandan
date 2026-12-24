/// <reference types="node" />
/**
 * Phase 8 — 模型侧权重对拼（纯 argmax：仅权重不同，其余完全相同；双方哨兵、同副换座配对）
 *
 * 第一臂（南/北）= MASTER_DUEL_WEIGHTS（缺省 = 原版权重）
 * 第二臂（东/西）= MASTER_DUEL_OLD_WEIGHTS（近似权重：低秩/量化重建）
 * 判定（2000 局配对净分 CI，按副聚类）：
 *   CI 下界 > 0 → 原版显著更强（近似掉棋力）；CI 上界 < 0 → 近似反而更强；跨 0 → 在 2000 局分辨率内无显著差异。
 *
 * 运行：MASTER_DUEL_WASM=1 MASTER_DUEL_OLD_WEIGHTS=scripts/ai_danzero/out/danzero_weights_int8pc.bin \
 *       P8_DEALS=1000 P8_WORKERS=8 npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/phase8ModelDuel.test.ts
 */
import { describe, expect, it } from 'vitest';
import { DEAL_SEED_BASE, summarizeOutcomes } from './duelCore';
import type { DuelConfig, GameOutcome } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEAL_COUNT = envNumber('P8_DEALS', 1000);
const WORKERS = envNumber('P8_WORKERS', 8);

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

describe('Phase 8 — 模型权重对拼（纯 argmax，原版 vs 近似权重）', () => {
  it('2000 局配对净分 CI 判定（原版 − 近似权重）', async () => {
    const config: DuelConfig = {
      dealCount: DEAL_COUNT,
      seedBase: DEAL_SEED_BASE,
      newMasterTier: 'balanced',
      newMasterTrigger: 'tactical',
      oldVsOld: { firstUseMinusOneForPassOnly: true, secondUseMinusOneForPassOnly: true },
      collectProbe: false,
      refereeMaxPerGame: 0,
    };
    const outcomes = await runDuelParallel(config, WORKERS);
    expect(outcomes).toHaveLength(DEAL_COUNT * 2);
    const summary = summarizeOutcomes(outcomes);
    const total = summary.total;
    const n = Math.max(1, total.games);
    const net = clusterMeanCI(firstArmValues(outcomes));
    const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
    const verdict =
      net.ciLow > 0
        ? '原版权重显著更强（近似掉棋力）'
        : net.ciHigh < 0
          ? '近似权重反而更强'
          : '跨 0：2000 局分辨率内无显著差异';
    console.log(
      [
        '================ Phase 8 权重对拼（纯 argmax；第一臂=MASTER_DUEL_WEIGHTS，第二臂=MASTER_DUEL_OLD_WEIGHTS） ================',
        `规模：${DEAL_COUNT} 副 × 2 = ${total.games} 局；worker=${WORKERS}；双方哨兵`,
        `  原版(第一臂)：胜 ${total.newMaster.wins}（${pct(total.newMaster.wins / n)}），每局净升级分 ${net.mean.toFixed(3)}（按副聚类 95% CI [${net.ciLow.toFixed(3)}, ${net.ciHigh.toFixed(3)}]）`,
        `  近似(第二臂)：胜 ${total.oldMaster.wins}（${pct(total.oldMaster.wins / n)}），每局净升级分 ${(-net.mean).toFixed(3)}`,
        `【判定】${verdict}`,
      ].join('\n'),
    );
  }, 1_800_000);
});
