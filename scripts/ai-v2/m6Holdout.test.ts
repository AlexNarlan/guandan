import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DEFAULT_AI_CONFIG, loadAIConfig } from '../../src/core/ai_v2/config';
import { M6_DEFAULTS } from './m6TuningShared';
import { evaluateHeadToHead, makeDeals } from './m6Tuner';

const TUNED_JSON_PATH = resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json');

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

describe('M6 调参保留集验证（独立脚本，不随 npm test 运行）', () => {
  it(`新参数 vs 默认参数：${M6_DEFAULTS.holdoutDeals} 副牌未参与调参的保留集，新参数不低于默认参数`, () => {
    const tunedRaw = readFileSync(TUNED_JSON_PATH, 'utf8');
    const tuned = loadAIConfig(tunedRaw);
    const deals = makeDeals(M6_DEFAULTS.holdoutDeals, M6_DEFAULTS.holdoutDealSeedBase);
    const start = performance.now();
    const result = evaluateHeadToHead(tuned, DEFAULT_AI_CONFIG, deals);
    const elapsed = ((performance.now() - start) / 1000).toFixed(0);

    const winCi = ratioCi(result.winsA, result.games);
    const netCi = meanCi(result.perDealNetA);
    const fmt = (x: number): string => `${x >= 0 ? '+' : ''}${x.toFixed(3)}`;
    console.log(
      `【M6 保留集】${M6_DEFAULTS.holdoutDeals} 副牌 × 2（对调座位）= ${result.games} 局（牌种子 ${M6_DEFAULTS.holdoutDealSeedBase}，与调参牌不重叠），耗时 ${elapsed}s\n` +
        `  新参数队胜率 ${(winCi.rate * 100).toFixed(1)}%，95% CI [${(winCi.low * 100).toFixed(1)}%, ${(winCi.high * 100).toFixed(1)}%]\n` +
        `  新参数队每局平均净升级分 ${fmt(result.meanNetA)}；按副均值 ${fmt(netCi.mean)}，95% CI [${fmt(netCi.low)}, ${fmt(netCi.high)}]`,
    );

    // 验收：保留集上新参数不低于默认参数（同一评估器口径：对调座位净升级分 ≥ 0；胜率同时不低于 50%）
    expect(result.meanNetA).toBeGreaterThanOrEqual(0);
    expect(result.winRateA).toBeGreaterThanOrEqual(0.5);
  }, 1_800_000);
});
