import { describe, expect, it } from 'vitest';
import { M6_DEFAULTS } from './m6TuningShared';
import { runTuning, tuningResultToJson } from './m6Tuner';

const SMALL = {
  seed: M6_DEFAULTS.seed,
  rounds: 4,
  deals: 24,
  dealSeedBase: M6_DEFAULTS.tuneDealSeedBase,
  minImprovement: M6_DEFAULTS.minImprovement,
  perturbCount: 1,
};

function normalizeResult(result: ReturnType<typeof runTuning>) {
  return {
    bestParams: result.bestParams,
    bestScore: result.bestScore,
    validation: result.validation,
    rounds: result.rounds.map((log) => ({
      round: log.round,
      winRate: log.winRate,
      meanNet: log.meanNet,
      accepted: log.accepted,
      params: log.params,
    })),
  };
}

describe('M6 调参可复现（独立脚本）', () => {
  it('同一随机种子跑两次：每轮胜率、参数、最终 JSON 完全相同', () => {
    const a = runTuning(SMALL);
    const b = runTuning(SMALL);
    expect(normalizeResult(a)).toEqual(normalizeResult(b));
    expect(tuningResultToJson(a)).toBe(tuningResultToJson(b));
    expect(a.rounds.length).toBe(SMALL.rounds);

    // 不同种子：首轮扰动参数应不同（说明扰动确实由种子驱动）
    const c = runTuning({ ...SMALL, seed: SMALL.seed + 1 });
    expect(c.rounds[0].params).not.toEqual(a.rounds[0].params);
  }, 1_800_000);
});
