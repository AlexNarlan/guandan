/// <reference types="node" />
/**
 * Phase 7 验收 — rollout 改判层单步延迟（p50/p95）与预算内检查
 *
 * 取样：24 副不同 seed 的真实对局（四家 DanZeroAgent argmax），各取首个「总余牌 ≤ 20、
 * 可选动作 ≥ 2、无 H1 收尾、至少一个非炸弹」的残局决策点（= rollout 层实际入口）。
 * 对每个决策点调用 decideSearch（balanced 档默认参数：rolloutTotalCards=20 / rolloutWorlds=16 /
 * rolloutCandidates=3 / rolloutMinWorlds=16 / rolloutMarginSE=1.5 / rolloutBudgetMs=250），
 * 分别测 wasm 与 js 后端：p50/p95、stats.rollout.rolloutMs、完成世界数、是否提交改判。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/phase7RolloutLatency.test.ts
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { determineFirstLead, GameRound } from '../../src/core/GameRound';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { Belief } from '../../src/core/ai_v2/belief';
import { isBombClass, legalActions, observeRound } from '../../src/core/ai_v2/adapter';
import { relativeSeatOf } from '../../src/core/ai_v2/seats';
import type { Observation, Seat } from '../../src/core/ai_v2/types';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { decideSearch, searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const FIXTURES = envNumber('P7LAT_FIXTURES', 24);
const REPEATS = envNumber('P7LAT_REPEATS', 3);
/** rollout 层预算 / 窗口覆盖（缺省 = 档位默认）；P7LAT_WINDOW 同时作用于引擎参数与取样条件 */
const BUDGET_ENV = envNumber('P7LAT_BUDGET', 0);
const WINDOW_ENV = envNumber('P7LAT_WINDOW', 0);
/** rollout 世界数 K 覆盖（samples / rolloutWorlds / rolloutMinWorlds 同步；0 = 用档位默认 16） */
const WORLDS_ENV = envNumber('P7LAT_WORLDS', 0);
const PARAMS = {
  ...searchParametersForTier('balanced'),
  ...(WINDOW_ENV > 0 ? { rolloutTotalCards: WINDOW_ENV } : {}),
  ...(BUDGET_ENV > 0 ? { rolloutBudgetMs: BUDGET_ENV } : {}),
  ...(WORLDS_ENV > 0
    ? { samples: WORLDS_ENV, rolloutWorlds: WORLDS_ENV, rolloutMinWorlds: WORLDS_ENV }
    : {}),
};
const BUDGET = PARAMS.rolloutBudgetMs ?? 1200;
const SAMPLE_WINDOW = PARAMS.rolloutTotalCards ?? 30;
const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS = readFileSync(WEIGHTS_PATH);
const JS_MODEL = new DanZeroModel(WEIGHTS);
const KERNEL = DanZeroWasmKernel.instantiate(readFileSync(KERNEL_PATH), WEIGHTS);
const WASM_MODEL = new DanZeroModel(WEIGHTS, { backend: 'wasm', wasmKernel: KERNEL });

function endgameObservation(seed: number, model: DanZeroModel): Observation | null {
  const deal = dealCards('2', mulberry32(20260000 + seed));
  const round = new GameRound({
    level: '2',
    roundNumber: 1,
    hands: deal.hands,
    firstLead: determineFirstLead({
      roundNumber: 1,
      level: '2',
      markedCardOwner: deal.markedCardOwner,
    }),
  });
  const agents = ([0, 1, 2, 3] as Seat[]).map(
    () =>
      new DanZeroAgent({
        model,
        config: DEFAULT_AI_CONFIG,
        useMinusOneForPassOnly: true,
        name: 'lat-argmax',
      }),
  );
  while (!round.isFinished) {
    const total = (['north', 'east', 'south', 'west'] as const).reduce(
      (sum, abs) => sum + round.handSizeOf(abs),
      0,
    );
    const abs = round.currentTurn;
    const rel = relativeSeatOf(abs, 'north');
    const obs = observeRound(round, abs);
    const legal = legalActions(obs);
    const actionCount = legal.combos.length + (legal.canPass ? 1 : 0);
    const noFinisher = legal.combos.every((c) => c.size < obs.hand.length);
    const hasNonBomb = legal.combos.some((c) => !isBombClass(c));
    if (total <= SAMPLE_WINDOW && actionCount >= 2 && obs.hand.length >= 2 && noFinisher && hasNonBomb) {
      return obs;
    }
    const action = agents[rel].chooseAction(obs, legal.combos, legal.canPass);
    if (action === 'pass') round.pass(abs);
    else round.play(abs, action.cards);
  }
  return null;
}

function percentile(sorted: readonly number[], p: number): number {
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return sorted[idx];
}

interface LatencyRow {
  readonly label: string;
  readonly p50: number;
  readonly p95: number;
  readonly max: number;
  readonly rolloutMsP95: number;
  readonly minWorlds: number;
  readonly minCommittedWorlds: number;
  readonly worldsMean: number;
  readonly commits: number;
  readonly decisions: number;
}

describe('Phase 7 — rollout 层单步延迟（预算内检查）', () => {
  it('24 个残局决策点：wasm 与 js 的 p50/p95、完成世界数与提交率', () => {
    const observations: Observation[] = [];
    for (let seed = 1; seed <= FIXTURES; seed += 1) {
      const obs = endgameObservation(seed, WASM_MODEL);
      if (obs !== null) observations.push(obs);
    }
    expect(observations.length).toBeGreaterThanOrEqual(Math.min(FIXTURES, 12));

    const runBackend = (label: string, model: DanZeroModel): LatencyRow => {
      const durations: number[] = [];
      const rolloutDurations: number[] = [];
      let minWorlds = Number.POSITIVE_INFINITY;
      let minCommittedWorlds = Number.POSITIVE_INFINITY;
      let worldsSum = 0;
      let commits = 0;
      let decisions = 0;
      for (const obs of observations) {
        const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
        for (let rep = 0; rep < REPEATS; rep += 1) {
          const started = performance.now();
          const result = decideSearch(obs, belief, model, 'balanced', 'tactical', { params: PARAMS });
          durations.push(performance.now() - started);
          const r = result.stats.rollout;
          if (r !== undefined) {
            rolloutDurations.push(r.rolloutMs);
            if (r.worlds < minWorlds) minWorlds = r.worlds;
            worldsSum += r.worlds;
            if (r.committed) {
              commits += 1;
              if (r.worlds < minCommittedWorlds) minCommittedWorlds = r.worlds;
            }
          }
          decisions += 1;
        }
      }
      durations.sort((a, b) => a - b);
      rolloutDurations.sort((a, b) => a - b);
      return {
        label,
        p50: percentile(durations, 0.5),
        p95: percentile(durations, 0.95),
        max: durations[durations.length - 1],
        rolloutMsP95: rolloutDurations.length > 0 ? percentile(rolloutDurations, 0.95) : 0,
        minWorlds: Number.isFinite(minWorlds) ? minWorlds : 0,
        minCommittedWorlds: Number.isFinite(minCommittedWorlds) ? minCommittedWorlds : 0,
        worldsMean: rolloutDurations.length > 0 ? worldsSum / rolloutDurations.length : 0,
        commits,
        decisions,
      };
    };

    const wasm = runBackend('wasm', WASM_MODEL);
    const js = runBackend('js', JS_MODEL);
    const fmt = (r: LatencyRow): string =>
      `  ${r.label}：决策 p50=${r.p50.toFixed(1)}ms p95=${r.p95.toFixed(1)}ms max=${r.max.toFixed(1)}ms` +
      ` ｜ rollout 层 p95=${r.rolloutMsP95.toFixed(1)}ms ｜ 完成世界 mean=${r.worldsMean.toFixed(1)} min=${r.minWorlds}` +
      ` ｜ 提交 ${r.commits}/${r.decisions}（提交时完成世界 min=${r.minCommittedWorlds}）`;
    console.log(
      [
        `[phase7 延迟] fixture=${observations.length} 个残局决策点；balanced（rolloutBudgetMs=${BUDGET}, rolloutWorlds=${PARAMS.rolloutWorlds}）`,
        fmt(wasm),
        fmt(js),
      ].join('\n'),
    );
    // 预算内检查：wasm 后端 p95 应 ≤ rolloutBudgetMs + 单批次 overshoot 余量
    expect(wasm.p95).toBeLessThanOrEqual(BUDGET + 80);
    // 提交与完成世界的一致性：有提交 ⇒ 提交时的完成世界 ≥ rolloutMinWorlds（未跑完不提交）
    if (wasm.commits > 0) {
      expect(wasm.minCommittedWorlds).toBeGreaterThanOrEqual(PARAMS.rolloutMinWorlds ?? 16);
    }
    expect(wasm.worldsMean).toBeGreaterThan(0);
  }, 900_000);
});
