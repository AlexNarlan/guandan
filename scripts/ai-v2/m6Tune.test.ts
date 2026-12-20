import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { formatParams, M6_DEFAULTS } from './m6TuningShared';
import { runTuning, tuningResultToJson } from './m6Tuner';

const SEED = Number(process.env.M6_SEED ?? M6_DEFAULTS.seed);
const ROUNDS = Number(process.env.M6_ROUNDS ?? M6_DEFAULTS.rounds);
const DEALS = Number(process.env.M6_DEALS ?? M6_DEFAULTS.deals);
const OUT_PATH = resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json');

describe('M6 自对弈调参（独立脚本，不随 npm test 运行）', () => {
  it(`随机局部搜索：${ROUNDS} 轮 × ${DEALS} 副牌（useSearch=false），保留更优参数并写出 JSON`, () => {
    const start = performance.now();
    const result = runTuning({
      seed: SEED,
      rounds: ROUNDS,
      deals: DEALS,
      dealSeedBase: M6_DEFAULTS.tuneDealSeedBase,
      minImprovement: M6_DEFAULTS.minImprovement,
      perturbCount: 1,
      onRound: (log) => {
        const elapsed = ((performance.now() - start) / 1000).toFixed(0);
        console.log(
          `【M6 调参 第 ${log.round}/${ROUNDS} 轮】胜率 ${(log.winRate * 100).toFixed(1)}%，` +
            `平均净升级分 ${log.meanNet >= 0 ? '+' : ''}${log.meanNet.toFixed(3)}，` +
            `${log.accepted ? '接受（更新最优）' : '未超越当前最优（保留原最优）'}；` +
            `参数=${formatParams(log.params)}（累计 ${elapsed}s）`,
        );
      },
    });
    const json = tuningResultToJson(result);
    writeFileSync(OUT_PATH, json, 'utf8');
    const acceptedRounds = result.rounds.filter((r) => r.accepted).length;
    console.log(
      `【M6 调参结果】seed=${SEED}，${ROUNDS} 轮 × ${DEALS} 副牌，接受 ${acceptedRounds} 轮；` +
        `最优平均净升级分 ${result.bestScore >= 0 ? '+' : ''}${result.bestScore.toFixed(3)}；` +
        `内部验证集：${result.validation.games} 局，胜率 ${(result.validation.winRate * 100).toFixed(1)}%，` +
        `平均净分 ${result.validation.meanNet >= 0 ? '+' : ''}${result.validation.meanNet.toFixed(3)}，` +
        `${result.validation.fellBackToDefault ? '未优于默认 → 已回退默认参数' : '优于默认 → 保留调参结果'}；` +
        `已写出 ${OUT_PATH}`,
    );
    console.log(`【M6 最优参数 JSON】\n${json}`);
    expect(result.rounds.length).toBe(ROUNDS);
    expect(Object.keys(result.bestParams).length).toBeGreaterThan(20);
  }, 3_600_000);
});
