/// <reference types="node" />
/**
 * rollout 改判层「世界数 K」扫描基准（独立 benchmark，不进 npm test）。
 *
 * 对照臂固定为 B（旧大师 + H6/H7，forceQuick），双方哨兵；除 K 外参数与 Phase 7 验收一致：
 *   窗口 30、候选 3、marginSE 1.5、rowBudget 64；
 *   K ∈ {16, 32, 64}：samples=K、rolloutWorlds=K、rolloutMinWorlds=K；
 *   预算给足以便跑满 K 个世界：K16=1200（现网 balanced 默认）、K32=2400、K64=4200（可用 RWS_BUDGET 覆盖）。
 *
 * 用法：
 *   MASTER_DUEL_WASM=1 RWS_K=32 RWS_DEALS=400 RWS_WORKERS=8 \
 *   RWS_RESULT_PATH=.../rws-k32-results.json.gz \
 *   npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/rolloutWorldsScan.test.ts
 * 环境变量：RWS_K、RWS_DEALS（默认 400）、RWS_WORKERS（默认 8）、RWS_WINDOW（30）、RWS_TOPK（3）、
 *   RWS_MARGIN（1.5）、RWS_BUDGET（默认按 K：1200/2400/4200）、RWS_RESULT_PATH（可选逐局结果）。
 */
import { writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DEAL_SEED_BASE, summarizeOutcomes } from './duelCore';
import type { DuelConfig } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}
function envString(name: string, fallback: string): string {
  const raw = process.env[name];
  return raw === undefined || raw.trim() === '' ? fallback : raw.trim();
}

const K = envNumber('RWS_K', 32);
const DEALS = envNumber('RWS_DEALS', 400);
const WORKERS = envNumber('RWS_WORKERS', 8);
const WINDOW = envNumber('RWS_WINDOW', 30);
const TOPK = envNumber('RWS_TOPK', 3);
const MARGIN = envNumber('RWS_MARGIN', 1.5);
const DEFAULT_BUDGET: Record<number, number> = { 16: 1200, 32: 2400, 64: 4200 };
const BUDGET = envNumber('RWS_BUDGET', DEFAULT_BUDGET[K] ?? 1200);
const RESULT_PATH = envString('RWS_RESULT_PATH', '');

const PARAMS: DanZeroSearchParameters = {
  ...searchParametersForTier('balanced'),
  samples: K,
  rolloutTotalCards: WINDOW,
  rolloutWorlds: K,
  rolloutCandidates: TOPK,
  rolloutMinWorlds: K,
  rolloutMarginSE: MARGIN,
  rolloutBudgetMs: BUDGET,
  rowBudget: 64,
};

const CONFIG: DuelConfig = {
  dealCount: DEALS,
  seedBase: DEAL_SEED_BASE,
  newMasterTier: 'balanced',
  newMasterTrigger: 'tactical',
  newMasterParams: PARAMS,
  newMasterUseMinusOneForPassOnly: true,
  oldMasterUseMinusOneForPassOnly: true,
  oldMasterForceQuick: true,
  collectProbe: true,
  refereeMaxPerGame: 0,
  recordGames: false,
};

interface MeanCI {
  readonly mean: number;
  readonly ciLow: number;
  readonly ciHigh: number;
}

/** 按 dealIndex 聚类的均值 95% CI（每副 2 局） */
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

describe('rollout 世界数 K 扫描（vs B 旧大师+H6/H7）', () => {
  it(`K=${K}（samples/worlds/minWorlds=K，budget=${BUDGET}ms）· ${DEALS} 副 = ${DEALS * 2} 局`, async () => {
    const startedAt = Date.now();
    const outcomes = await runDuelParallel(CONFIG, WORKERS);
    const elapsed = Date.now() - startedAt;
    expect(outcomes).toHaveLength(DEALS * 2);

    const summary = summarizeOutcomes(outcomes);
    const total = summary.total;
    const net = clusterMeanCI(
      outcomes.map((outcome) => ({
        dealIndex: outcome.dealIndex,
        value: outcome.newWon ? outcome.upgrade : -outcome.upgrade,
      })),
    );
    const win = clusterMeanCI(
      outcomes.map((outcome) => ({
        dealIndex: outcome.dealIndex,
        value: outcome.newWon ? 1 : 0,
      })),
    );
    const probe = summary.probe;
    const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
    const newCpu = outcomes.reduce((acc, o) => acc + o.newTimer.ms, 0) / total.games / 1000;
    console.log(
      [
        `\n================ rollout 世界数 K 扫描：K=${K}（vs B 旧大师+H6/H7） ================`,
        `规模：${DEALS} 副 × 2 = ${total.games} 局；workers=${WORKERS}；耗时 ${(elapsed / 1000).toFixed(1)}s；` +
          `参数：窗口=${WINDOW}, 候选=${TOPK}, marginSE=${MARGIN}, samples/worlds/minWorlds=${K}, 预算=${BUDGET}ms`,
        `  胜率：${pct(win.mean)}（${total.newMaster.wins}/${total.games}），按副聚类 95% CI [${pct(win.ciLow)}, ${pct(win.ciHigh)}]`,
        `  每局净升级分：${net.mean.toFixed(3)}（按副聚类 95% CI [${net.ciLow.toFixed(3)}, ${net.ciHigh.toFixed(3)}]）`,
        `  决策：短路 ${total.modes.shortcut} / 直觉 ${total.modes.quick} / full ${total.modes.full}；` +
          `rollout 层 ${probe.rolloutDecisions} 次，提交改判 ${probe.rolloutCommitted} 次（${pct(probe.rolloutCommitRate)}）`,
        `  新大师侧平均 CPU/局：${newCpu.toFixed(2)}s`,
      ].join('\n'),
    );

    if (RESULT_PATH !== '') {
      const compact = outcomes.map((o) => ({
        dealIndex: o.dealIndex,
        roundIndex: o.roundIndex,
        newWon: o.newWon,
        upgrade: o.upgrade,
      }));
      const gz = gzipSync(Buffer.from(JSON.stringify(compact), 'utf8'), { level: 6 });
      writeFileSync(RESULT_PATH, gz);
      console.log(`逐局结果: ${compact.length} 局 → ${RESULT_PATH}（gz ${(gz.length / 1e3).toFixed(1)}KB）`);
    }
  }, 4 * 60 * 60 * 1000);
});

