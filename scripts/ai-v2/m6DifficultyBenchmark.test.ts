import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import type { Difficulty } from '../../src/core/ai_v2/difficulty';
import { M6_DEFAULTS } from './m6TuningShared';
import { evaluateHeadToHead, makeDeals } from './m6Tuner';
import type { TuneDeal } from './m6Tuner';

const TUNED_JSON_PATH = resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json');

interface MatchSummary {
  readonly games: number;
  readonly wins: number;
  readonly rate: number;
  readonly ciLow: number;
  readonly ciHigh: number;
  readonly meanNet: number;
}

/** 复盘赛：强队 vs 弱队，同一批牌对调座位；每 20 副打印一次进度 */
function runMatch(
  label: string,
  strong: AIConfig,
  weak: AIConfig,
  deals: readonly TuneDeal[],
): MatchSummary {
  let games = 0;
  let wins = 0;
  let netSum = 0;
  const start = performance.now();
  const chunkSize = 20;
  for (let i = 0; i < deals.length; i += chunkSize) {
    const chunk = deals.slice(i, i + chunkSize);
    const partial = evaluateHeadToHead(strong, weak, chunk);
    games += partial.games;
    wins += partial.winsA;
    netSum += partial.meanNetA * partial.games;
    const elapsed = ((performance.now() - start) / 1000).toFixed(0);
    console.log(
      `【${label} 进度】${Math.min(deals.length, i + chunkSize)}/${deals.length} 副（${games} 局）：` +
        `强队胜 ${wins}，当前胜率 ${((wins / games) * 100).toFixed(1)}%，累计 ${elapsed}s`,
    );
  }
  const rate = wins / games;
  const se = Math.sqrt((rate * (1 - rate)) / games);
  return {
    games,
    wins,
    rate,
    ciLow: Math.max(0, rate - 1.96 * se),
    ciHigh: Math.min(1, rate + 1.96 * se),
    meanNet: netSum / games,
  };
}

describe('M6 三档难度互打复盘赛（独立基准，不随 npm test 运行）', () => {
  it(`普通 > 简单 且 困难 > 普通：各 ${M6_DEFAULTS.difficultyDeals} 副牌（对调座位），差距各自显著（95% CI 下界 > 50%）`, () => {
    // 困难档加载调参后的参数（tunedParams.json → AIConfig），普通 / 简单使用默认参数：
    // 调参结果只被困难档采用，用来体现难度阶梯（调参验收见 m6Holdout.test.ts）。
    const tunedBase = loadAIConfig(readFileSync(TUNED_JSON_PATH, 'utf8'));
    const tier = (difficulty: Difficulty): AIConfig =>
      (difficulty === 'hard' ? configForDifficulty('hard', tunedBase) : configForDifficulty(difficulty)) as AIConfig;
    const deals = makeDeals(M6_DEFAULTS.difficultyDeals, M6_DEFAULTS.difficultyDealSeedBase);
    const fmtPct = (x: number): string => `${(x * 100).toFixed(1)}%`;
    const fmtNet = (x: number): string => `${x >= 0 ? '+' : ''}${x.toFixed(3)}`;

    const normalVsEasy = runMatch('普通 vs 简单', tier('normal'), tier('easy'), deals);
    console.log(
      `【普通 vs 简单】${M6_DEFAULTS.difficultyDeals} 副牌 × 2 = ${normalVsEasy.games} 局：普通胜 ${normalVsEasy.wins}，` +
        `胜率 ${fmtPct(normalVsEasy.rate)}，95% CI [${fmtPct(normalVsEasy.ciLow)}, ${fmtPct(normalVsEasy.ciHigh)}]，` +
        `平均净升级分 ${fmtNet(normalVsEasy.meanNet)}`,
    );

    const hardVsNormal = runMatch('困难 vs 普通', tier('hard'), tier('normal'), deals);
    console.log(
      `【困难 vs 普通】${M6_DEFAULTS.difficultyDeals} 副牌 × 2 = ${hardVsNormal.games} 局：困难胜 ${hardVsNormal.wins}，` +
        `胜率 ${fmtPct(hardVsNormal.rate)}，95% CI [${fmtPct(hardVsNormal.ciLow)}, ${fmtPct(hardVsNormal.ciHigh)}]，` +
        `平均净升级分 ${fmtNet(hardVsNormal.meanNet)}`,
    );

    // 验收：困难 > 普通 > 简单，两场差距各自显著（95% 置信区间下界 > 50%）
    expect(normalVsEasy.ciLow).toBeGreaterThan(0.5);
    expect(hardVsNormal.ciLow).toBeGreaterThan(0.5);
  }, 3_600_000);
});
