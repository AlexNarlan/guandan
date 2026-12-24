/// <reference types="node" />
/**
 * E2c：Q 校准与行动方偏差（独立基准，不随 npm test 运行）
 *
 * 做法：旧大师自对弈（双方哨兵、无搜索）≥2000 局；每次决策**额外**用同一编码口径
 * 对全部候选动作算 Q（不改行为），记录 maxQ / chosenQ；对局结束后与真实终局升级分对齐：
 *   realized = 该决策座位所在队胜 ? +upgrade : −upgrade（±1/2/3）。
 * 输出：总体 bias（mean(maxQ − realized)）/ MAE / RMSE / Spearman；
 *       按「决策方最终是胜方队伍 / 负方队伍」分组（检验乐观偏差与行动方偏差）；
 *       按 maxQ 分桶的校准表。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/qCalibration.test.ts
 * 环境变量：Q_CALIB_DEALS（默认 1000 副 → 2000 局）、Q_CALIB_WORKERS（默认 8）
 */
import { describe, expect, it } from 'vitest';
import { DEAL_SEED_BASE } from './duelCore';
import type { DuelConfig } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEAL_COUNT = envNumber('Q_CALIB_DEALS', 1000);
const WORKERS = envNumber('Q_CALIB_WORKERS', 8);

function mean(values: readonly number[]): number {
  return values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length;
}

function ranks(values: readonly number[]): number[] {
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const out = new Array<number>(values.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && values[order[j + 1]] === values[order[i]]) j += 1;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k += 1) out[order[k]] = avgRank;
    i = j + 1;
  }
  return out;
}

function spearman(x: readonly number[], y: readonly number[]): number {
  if (x.length !== y.length || x.length < 2) return 0;
  const rx = ranks(x);
  const ry = ranks(y);
  const mx = mean(rx);
  const my = mean(ry);
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < rx.length; i += 1) {
    const a = rx[i] - mx;
    const b = ry[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

interface CalibStats {
  readonly n: number;
  readonly meanMaxQ: number;
  readonly meanRealized: number;
  readonly bias: number;
  readonly mae: number;
  readonly rmse: number;
}

function calibStats(x: readonly number[], y: readonly number[]): CalibStats {
  if (x.length === 0) {
    return { n: 0, meanMaxQ: 0, meanRealized: 0, bias: 0, mae: 0, rmse: 0 };
  }
  let sumDiff = 0;
  let sumAbs = 0;
  let sumSq = 0;
  for (let i = 0; i < x.length; i += 1) {
    const diff = x[i] - y[i];
    sumDiff += diff;
    sumAbs += Math.abs(diff);
    sumSq += diff * diff;
  }
  return {
    n: x.length,
    meanMaxQ: mean(x),
    meanRealized: mean(y),
    bias: sumDiff / x.length,
    mae: sumAbs / x.length,
    rmse: Math.sqrt(sumSq / x.length),
  };
}

function fmt(stats: CalibStats): string {
  return `n=${stats.n} mean(maxQ)=${stats.meanMaxQ.toFixed(3)} mean(realized)=${stats.meanRealized.toFixed(3)} bias=${stats.bias.toFixed(3)} MAE=${stats.mae.toFixed(3)} RMSE=${stats.rmse.toFixed(3)}`;
}

describe('E2c Q 校准（旧大师自对弈）', () => {
  it('输出 maxQ 与真实升级分的偏差 / MAE / Spearman / 分组 / 分桶校准', async () => {
    const config: DuelConfig = {
      dealCount: DEAL_COUNT,
      seedBase: DEAL_SEED_BASE,
      newMasterTier: 'balanced',
      newMasterTrigger: 'tactical',
      newMasterUseMinusOneForPassOnly: true,
      // 双方都是旧大师（哨兵口径）、无搜索；只开 Q 校准采样
      oldVsOld: { firstUseMinusOneForPassOnly: true, secondUseMinusOneForPassOnly: true },
      collectProbe: false,
      qCalibration: true,
    };
    const startedAt = performance.now();
    const outcomes = await runDuelParallel(config, WORKERS);
    const elapsedSec = ((performance.now() - startedAt) / 1000).toFixed(1);

    const maxQ: number[] = [];
    const chosenQ: number[] = [];
    const realized: number[] = [];
    for (const outcome of outcomes) {
      const calib = outcome.qCalib;
      if (!calib) continue;
      for (let i = 0; i < calib.maxQ.length; i += 1) {
        maxQ.push(calib.maxQ[i]);
        chosenQ.push(calib.chosenQ[i]);
        realized.push(calib.realized[i]);
      }
    }
    expect(outcomes.length).toBe(DEAL_COUNT * 2);
    // 每局约 80–90 个决策；按规模断言样本数（冒烟 4 副也可通过）
    expect(maxQ.length).toBeGreaterThan(DEAL_COUNT * 2 * 50);

    const winnerIdx: number[] = [];
    const loserIdx: number[] = [];
    for (let i = 0; i < realized.length; i += 1) {
      if (realized[i] > 0) winnerIdx.push(i);
      else loserIdx.push(i);
    }
    const pick = (idx: readonly number[], source: readonly number[]): number[] =>
      idx.map((i) => source[i]);

    const edges: Array<{ label: string; lo: number; hi: number }> = [
      { label: '(-inf,-2)', lo: Number.NEGATIVE_INFINITY, hi: -2 },
      { label: '[-2,-1)', lo: -2, hi: -1 },
      { label: '[-1,0)', lo: -1, hi: 0 },
      { label: '[0,1)', lo: 0, hi: 1 },
      { label: '[1,2)', lo: 1, hi: 2 },
      { label: '[2,3)', lo: 2, hi: 3 },
      { label: '[3,+inf)', lo: 3, hi: Number.POSITIVE_INFINITY },
    ];
    const binLines: string[] = [];
    for (const edge of edges) {
      const xs: number[] = [];
      const ys: number[] = [];
      for (let i = 0; i < maxQ.length; i += 1) {
        if (maxQ[i] >= edge.lo && maxQ[i] < edge.hi) {
          xs.push(maxQ[i]);
          ys.push(realized[i]);
        }
      }
      binLines.push(`  ${edge.label.padEnd(10)} | ${fmt(calibStats(xs, ys))}`);
    }

    console.log(
      [
        '================ E2c Q 校准（旧大师自对弈，哨兵口径） ================',
        `规模：${DEAL_COUNT} 副 × 2 = ${outcomes.length} 局；样本 ${maxQ.length} 个决策；耗时 ${elapsedSec} s（worker=${WORKERS}）`,
        `总体（maxQ vs realized）: ${fmt(calibStats(maxQ, realized))}`,
        `  Spearman(maxQ, realized)=${spearman(maxQ, realized).toFixed(4)}；chosenQ: ${fmt(calibStats(chosenQ, realized))}`,
        `胜方队伍决策: ${fmt(calibStats(pick(winnerIdx, maxQ), pick(winnerIdx, realized)))}`,
        `负方队伍决策: ${fmt(calibStats(pick(loserIdx, maxQ), pick(loserIdx, realized)))}`,
        '按 maxQ 分桶的校准表：',
        ...binLines,
      ].join('\n'),
    );
  }, 1_800_000);
});

