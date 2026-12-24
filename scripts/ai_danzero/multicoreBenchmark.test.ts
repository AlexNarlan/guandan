/// <reference types="node" />
/**
 * 多核加速比压测（独立基准，不随 npm test 运行）
 *
 * 固定局面：打 A、四家各 15 张手牌、0 号位领出的真实中局（见 midgameFixture.ts，27 个合法候选）。
 * 用**同一组深度搜索**在 1 / 2 / 4 核下跑 decideSearchWithPool（生产 WorkerPool 调度 +
 * NodeSearchThreadPool 真实 worker_threads 并行），记录单步决策实际毫秒数与多核加速比。
 *
 * 两组工作量：
 *  A. 固定工作量深搜（K=16 世界 × D=3 × Top3，放开 nodeBudget / budgetMs）：
 *     四核计算量完全相同（探索节点数逐位一致），用于量出真实的并行加速比；
 *  B. 生产「深算」档默认预算（budgetMs=46 / nodeBudget=7200）：观察延迟是否被压低、搜索量如何变化。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/multicoreBenchmark.test.ts
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { Belief } from '../../src/core/ai_v2/belief';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import {
  decideSearchWithPool,
  searchParametersForTier,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroSearchParameters,
  DanZeroSearchResult,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { WorkerPool } from '../../src/workers/WorkerPool';
import { bundleNodeSearchWorker } from './bundleNodeWorker';
import { buildMidgameFixture } from './midgameFixture';
import { NodeSearchThreadPool } from './nodeThreadPool';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const WEIGHTS_BUFFER: ArrayBuffer = Uint8Array.from(readFileSync(WEIGHTS_PATH)).buffer;
const MODEL = new DanZeroModel(readFileSync(WEIGHTS_PATH));
const CORE_LADDER = [1, 2, 4] as const;

/** B 段「生产深算档默认预算」：保持 6.5 之前口径（每块按 budgetMs 计量，不叠加行预算） */
const DEEP_DEFAULT_PARAMS: DanZeroSearchParameters = {
  ...searchParametersForTier('deep'),
  rowBudget: undefined,
  rolloutTotalCards: undefined,
};

/** 固定工作量深搜：K=16 世界 × D=3 × Top3，预算放开到不会截断（四核工作量完全相同） */
const FIXED_WORK_PARAMS: DanZeroSearchParameters = {
  ...searchParametersForTier('deep'),
  samples: 16,
  depth: 3,
  topM: 3,
  endgame: false,
  nodeBudget: 1_000_000,
  budgetMs: 1_000_000,
  // 保持原「固定工作量深搜」口径（不叠加 6.5 行预算 / 7 rollout 层）：四核工作量完全相同
  rowBudget: undefined,
  rolloutTotalCards: undefined,
};

interface CoreRun {
  readonly cores: number;
  readonly actionKey: string;
  readonly exploredNodes: number;
  readonly sampledWorlds: number;
  readonly candidateMeans: readonly number[];
  readonly timingsMs: readonly number[];
}

function actionKeyOf(result: DanZeroSearchResult): string {
  if (result.action === 'pass') return 'pass';
  return `${result.action.type}:${result.action.key}:${result.action.cards
    .map((card) => card.id)
    .sort()
    .join(',')}`;
}

function meanOf(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

function medianOf(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}


/** 用 cores 个线程（1 核 = 生产主线程内联路径）跑同一组搜索，返回结果与每次决策耗时 */
async function measureCores(
  cores: 1 | 2 | 4,
  params: DanZeroSearchParameters,
  workerScript: string,
  repeats: number,
): Promise<CoreRun> {
  const fixture = buildMidgameFixture('A');
  const observation = fixture.observation;
  const belief = new Belief(DEFAULT_AI_CONFIG).update(observation);
  let threadPool: NodeSearchThreadPool | null = null;
  let pool: WorkerPool;
  if (cores === 1) {
    // 生产 1 核路径：usesWorkers() = false → WorkerPool 主线程内联 evaluateSearchChunk
    pool = new WorkerPool(WEIGHTS_BUFFER, 1);
  } else {
    threadPool = new NodeSearchThreadPool(workerScript, WEIGHTS_BUFFER, cores);
    await threadPool.ready();
    pool = new WorkerPool(WEIGHTS_BUFFER, cores, {
      dispatcher: threadPool.dispatcher(),
      forceDistributed: true,
      supported: true,
    });
  }
  try {
    // 热身 1 次（JIT / 线程池 / 权重副本已就绪），不计入统计
    await decideSearchWithPool(observation, belief, MODEL, 'deep', 'always', pool, { params });
    const timingsMs: number[] = [];
    let last: DanZeroSearchResult | null = null;
    for (let i = 0; i < repeats; i += 1) {
      const result = await decideSearchWithPool(observation, belief, MODEL, 'deep', 'always', pool, {
        params,
      });
      timingsMs.push(result.timing.totalMs);
      last = result;
    }
    if (last === null) throw new Error('measureCores: 未取得结果');
    return {
      cores,
      actionKey: actionKeyOf(last),
      exploredNodes: last.stats.exploredNodes,
      sampledWorlds: last.stats.sampledWorlds,
      candidateMeans: last.candidateMeanScores ?? [],
      timingsMs,
    };
  } finally {
    pool.dispose();
    threadPool?.dispose();
  }
}

function formatCoreTable(label: string, runs: readonly CoreRun[]): string {
  const baseline = runs.find((run) => run.cores === 1);
  const baseMean = baseline ? meanOf(baseline.timingsMs) : 0;
  const lines = [
    `【${label}】共 ${runs.length} 档核心`,
    '  核心 | 单步决策均值(ms) | 中位数(ms) | 相对 1 核加速比 | 并行效率 | 探索节点 | 采样世界 | 选中动作一致',
  ];
  for (const run of runs) {
    const mean = meanOf(run.timingsMs);
    const median = medianOf(run.timingsMs);
    const speedup = mean > 0 ? baseMean / mean : 0;
    const efficiency = run.cores > 0 ? speedup / run.cores : 0;
    const sameAsBase = baseline ? run.actionKey === baseline.actionKey : true;
    lines.push(
      `  ${String(run.cores).padStart(4)} | ${mean.toFixed(1).padStart(16)} | ${median
        .toFixed(1)
        .padStart(10)} | ${`${speedup.toFixed(2)}×`.padStart(14)} | ${`${(efficiency * 100).toFixed(
        0,
      )}%`.padStart(8)} | ${String(run.exploredNodes).padStart(8)} | ${String(
        run.sampledWorlds,
      ).padStart(8)} | ${sameAsBase ? '一致' : '不一致'}`,
    );
  }
  return lines.join('\n');
}


describe('DanZero 树搜索多核加速比压测（固定复杂中局：打 A / 各家 15 张 / 27 个合法候选）', () => {
  it('1 / 2 / 4 核跑同一组深度搜索：输出单步决策毫秒数与多核加速比', async () => {
    const fixture = buildMidgameFixture('A');
    expect([...fixture.handCounts]).toEqual([15, 15, 15, 15]);
    expect(fixture.observation.lastPlay).toBeNull(); // 轮到 0 号位领出：候选分支最多
    const workerScript = await bundleNodeSearchWorker();

    const fixedWorkRuns: CoreRun[] = [];
    for (const cores of CORE_LADDER) {
      fixedWorkRuns.push(await measureCores(cores, FIXED_WORK_PARAMS, workerScript, 2));
    }

    // 跨核一致性：同一组世界 × 同一组候选 → 选中动作、探索节点、候选均值必须完全一致
    const reference = fixedWorkRuns[0];
    for (const run of fixedWorkRuns) {
      expect(run.exploredNodes).toBe(reference.exploredNodes);
      expect(run.sampledWorlds).toBe(reference.sampledWorlds);
      expect(run.actionKey).toBe(reference.actionKey);
      expect(run.candidateMeans).toHaveLength(reference.candidateMeans.length);
      for (let i = 0; i < run.candidateMeans.length; i += 1) {
        expect(run.candidateMeans[i]).toBeCloseTo(reference.candidateMeans[i], 6);
      }
    }

    // 生产「深算」档默认预算：每块各自计量 budgetMs（46ms）→ 观察延迟与搜索量随核心数的变化
    const productionRuns: CoreRun[] = [];
    for (const cores of CORE_LADDER) {
      productionRuns.push(
        await measureCores(cores, DEEP_DEFAULT_PARAMS, workerScript, 2),
      );
    }
    const deepDefault = DEEP_DEFAULT_PARAMS;

    console.log(
      [
        '================ DanZero 树搜索多核加速比压测 ================',
        `固定局面：打 ${fixture.level}，四家手牌 ${fixture.handCounts.join('/')}，出牌记录 ${fixture.recordCount} 条，0 号位领出`,
        `A. 固定工作量深搜：K=${FIXED_WORK_PARAMS.samples} 世界 × D=${FIXED_WORK_PARAMS.depth} × Top${FIXED_WORK_PARAMS.topM}（预算放开，四核计算量相同）`,
        formatCoreTable('A. 固定工作量深搜', fixedWorkRuns),
        '',
        `B. 生产「深算」档默认预算（budgetMs=${deepDefault.budgetMs}，nodeBudget=${deepDefault.nodeBudget}，K=${deepDefault.samples} 世界 × D=${deepDefault.depth}）`,
        formatCoreTable('B. 生产深算档默认预算', productionRuns),
      ].join('\n'),
    );

    const singleCore = fixedWorkRuns.find((run) => run.cores === 1);
    const fourCore = fixedWorkRuns.find((run) => run.cores === 4);
    expect(singleCore).toBeDefined();
    expect(fourCore).toBeDefined();
    if (singleCore && fourCore) {
      const speedup = meanOf(singleCore.timingsMs) / meanOf(fourCore.timingsMs);
      // 4 核必须真实压低延迟（宽松门槛：≥ 1.8×，避免 CI 抖动误报）
      expect(speedup).toBeGreaterThan(1.8);
    }
  }, 1_800_000);
});
