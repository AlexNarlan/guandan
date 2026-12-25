/// <reference types="node" />
/**
 * WorkerPool 单测：
 * - 世界切分 / 结果合并的代数一致性；
 * - 注入式伪调度（不 spawn 真实 Worker）验证「K 组世界按 1/2/4 核分发→各核→主线程汇总」
 *   与「单线程对全部世界评估」逐位一致；
 * - 不支持 Worker 时自动降级主线程内联，结果同样一致。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { deckCards } from '../core/__tests__/helpers';
import { mulberry32 } from '../core/Deck';
import type { Rng } from '../core/Deck';
import { DEFAULT_AI_CONFIG } from '../core/ai_v2/config';
import { Belief } from '../core/ai_v2/belief';
import type { HiddenHands } from '../core/ai_v2/belief';
import type { Combo, Observation, Seat } from '../core/ai_v2/types';
import { DanZeroModel } from '../core/ai_danzero/DanZeroModel';
import {
  evaluateSearchChunk,
  rootCandidateActions,
  searchParametersForTier,
  seedForObservation,
} from '../core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../core/ai_danzero/DanZeroSearchEngine';
import {
  clampCores,
  mergeChunkResults,
  serializableSearchOptions,
  splitWorlds,
  supportsWorkers,
  workerInitPayload,
  WorkerPool,
} from './WorkerPool';
import type { ChunkDispatcher, DistributedChunkResult } from './WorkerPool';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
/** 独立 ArrayBuffer（供 WorkerPool 构造；worker 侧 clone 使用） */
const WEIGHTS_BUFFER: ArrayBuffer = Uint8Array.from(readFileSync(WEIGHTS_PATH)).buffer;
const MODEL = new DanZeroModel(readFileSync(WEIGHTS_PATH));

function countsFor(handLength: number): Record<Seat, number> {
  const others = 108 - handLength;
  const a = Math.floor(others / 3);
  const b = Math.floor((others - a) / 2);
  const c = others - a - b;
  return { 0: handLength, 1: a, 2: b, 3: c };
}

interface Scenario {
  readonly obs: Observation;
  readonly worlds: HiddenHands[];
  readonly root: readonly (Combo | 'pass')[];
  readonly params: DanZeroSearchParameters;
}

function setup(): Scenario {
  const hand = deckCards('S5', 'C5', 'H10', 'D8');
  const obs: Observation = Object.freeze({
    hand: Object.freeze(hand),
    handCounts: Object.freeze(countsFor(hand.length)),
    playHistory: Object.freeze([]),
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: Object.freeze([]),
    level: '2',
    tribute: null,
  });
  const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
  // 预算按块独立计量：要让「分块汇总」与「单线程全量」逐位一致，必须保证整批世界都不触发预算截断。
  // 故这里关掉残局无限加深（endgame: false）并给足 nodeBudget / budgetMs，同时关闭行预算（rowBudget）。
  const params: DanZeroSearchParameters = {
    ...searchParametersForTier('deep'),
    samples: 6,
    depth: 1,
    endgame: false,
    budgetMs: 10_000,
    nodeBudget: 5_000,
    rowBudget: undefined,
  };
  const rng: Rng = mulberry32(seedForObservation(obs, params.baseSeed));
  const worlds: HiddenHands[] = [];
  for (let i = 0; i < 6; i += 1) worlds.push(belief.sampleHiddenHands(rng));
  const root = rootCandidateActions(MODEL, obs, worlds[0], params, {});
  return { obs, worlds, root, params };
}

/** 单线程参考：对全部世界评估 */
function singleThread(p: Scenario): DistributedChunkResult {
  const r = evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, p.params, {});
  return {
    sums: [...r.sums],
    counts: [...r.counts],
    exploredNodes: r.exploredNodes,
    sampledWorlds: r.sampledWorlds,
    timing: {
      actionEnumMs: r.timing.actionEnumMs,
      encodeMs: r.timing.encodeMs,
      nnMs: r.timing.nnMs,
    },
  };
}

/** 注入式伪调度：每个子块用真实引擎 evaluateSearchChunk 计算（模拟一个 Worker） */
function engineDispatcher(): ChunkDispatcher {
  return async (chunk, job) => {
    const r = evaluateSearchChunk(job.model, job.observation, chunk, job.rootActions, job.params, job.options);
    return {
      sums: [...r.sums],
      counts: [...r.counts],
      exploredNodes: r.exploredNodes,
      sampledWorlds: r.sampledWorlds,
      timing: {
        actionEnumMs: r.timing.actionEnumMs,
        encodeMs: r.timing.encodeMs,
        nnMs: r.timing.nnMs,
      },
    };
  };
}

async function pooled(
  core: number,
  p: Scenario,
  dispatcher: ChunkDispatcher,
): Promise<DistributedChunkResult> {
  const pool = new WorkerPool(WEIGHTS_BUFFER, core, {
    dispatcher,
    forceDistributed: true,
    supported: true,
  });
  try {
    return await pool.runSearch({
      model: MODEL,
      observation: p.obs,
      rootActions: p.root,
      worlds: p.worlds,
      params: p.params,
      options: {},
    });
  } finally {
    pool.dispose();
  }
}

function expectSumsClose(actual: readonly number[], expected: readonly number[]): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    // 不同分块求和顺序会带来末位浮点差，用近似断言；counts 则严格相等
    expect(actual[i]).toBeCloseTo(expected[i], 6);
  }
}

describe('纯切分 / 合并', () => {
  it('splitWorlds：顺序保持、总量保持、块数归一到目标', () => {
    const worlds = [0, 1, 2, 3, 4, 5];
    for (const cores of [1, 2, 4] as const) {
      const chunks = splitWorlds(worlds, cores);
      expect(chunks.length).toBe(cores);
      expect(chunks.flat()).toEqual(worlds);
    }
  });

  it('splitWorlds 空列表 → 一个空子块', () => {
    expect(splitWorlds<number>([], 4)).toEqual([[]]);
  });

  it('mergeChunkResults：sums/counts/耗时逐块累加', () => {
    const merged = mergeChunkResults([
      { sums: [3, 1], counts: [2, 1], exploredNodes: 10, sampledWorlds: 2, timing: { actionEnumMs: 1, encodeMs: 2, nnMs: 3 } },
      { sums: [4, 5], counts: [3, 2], exploredNodes: 20, sampledWorlds: 5, timing: { actionEnumMs: 4, encodeMs: 5, nnMs: 6 } },
    ]);
    expect(merged.sums).toEqual([7, 6]);
    expect(merged.counts).toEqual([5, 3]);
    expect(merged.exploredNodes).toBe(30);
    expect(merged.sampledWorlds).toBe(7);
    expect(merged.timing.actionEnumMs).toBe(5);
  });

  it('clampCores 归一到 1/2/4', () => {
    expect(clampCores(0)).toBe(1);
    expect(clampCores(1)).toBe(1);
    expect(clampCores(2)).toBe(2);
    expect(clampCores(3)).toBe(2);
    expect(clampCores(4)).toBe(4);
    expect(clampCores(99)).toBe(4);
  });

  it('workerInitPayload：可选内核字节、独立副本（不共享/不转移原 buffer）', () => {
    const weights = new Uint8Array([1, 2, 3, 4]).buffer;
    const kernel = new Uint8Array([9, 8]).buffer;
    const plain = workerInitPayload(weights);
    expect(plain.type).toBe('init');
    expect('kernel' in plain).toBe(false);
    expect(plain.weights).not.toBe(weights);
    expect(Array.from(new Uint8Array(plain.weights))).toEqual([1, 2, 3, 4]);

    const withKernel = workerInitPayload(weights, kernel);
    expect(withKernel.type).toBe('init');
    expect(withKernel.kernel).not.toBe(kernel);
    expect(withKernel.weights).not.toBe(weights);
    expect(Array.from(new Uint8Array(withKernel.kernel!))).toEqual([9, 8]);

    // 修改原 buffer 不影响 init 消息副本
    new Uint8Array(weights)[0] = 42;
    new Uint8Array(kernel)[0] = 7;
    expect(new Uint8Array(withKernel.weights)[0]).toBe(1);
    expect(new Uint8Array(withKernel.kernel!)[0]).toBe(9);
  });

  it('WorkerPool 接受 wasmKernelBytes 选项（构造/释放不抛错）', () => {
    const pool = new WorkerPool(WEIGHTS_BUFFER, 2, {
      supported: false,
      wasmKernelBytes: new Uint8Array([1, 2, 3]).buffer,
    });
    expect(pool.activeCoreCount).toBe(2);
    pool.dispose();
  });
});

/** 伪 Worker：记录 init/search 消息与终止状态，供生命周期单测（不 spawn 真实线程） */
class FakeWorker {
  static instances: FakeWorker[] = [];
  readonly messages: unknown[] = [];
  terminated = false;
  private readonly listeners = new Map<string, Set<(event: never) => void>>();
  constructor() {
    FakeWorker.instances.push(this);
  }
  postMessage(message: unknown): void {
    this.messages.push(message);
  }
  addEventListener(type: string, listener: (event: never) => void): void {
    const set = this.listeners.get(type) ?? new Set();
    set.add(listener);
    this.listeners.set(type, set);
  }
  removeEventListener(type: string, listener: (event: never) => void): void {
    this.listeners.get(type)?.delete(listener);
  }
  terminate(): void {
    this.terminated = true;
  }
}

describe('WorkerPool 生命周期（spawn / init 载荷 / dispose 取消）', () => {
  it('spawn 出 N 个 Worker 并下发含 kernel 的 init；dispose 终止 Worker 且拒绝在途请求', async () => {
    const g = globalThis as unknown as { Worker?: unknown };
    const previousWorker = g.Worker;
    FakeWorker.instances = [];
    g.Worker = FakeWorker as unknown;
    try {
      const p = setup();
      const kernelBytes = new Uint8Array([1, 2, 3]).buffer;
      const pool = new WorkerPool(WEIGHTS_BUFFER, 2, { wasmKernelBytes: kernelBytes });
      const pending = pool.runSearch({
        model: MODEL,
        observation: p.obs,
        rootActions: p.root,
        worlds: p.worlds,
        params: p.params,
        options: {},
      });
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(FakeWorker.instances.length).toBe(2);
      for (const worker of FakeWorker.instances) {
        const init = worker.messages[0] as { type?: string; kernel?: ArrayBuffer };
        expect(init.type).toBe('init');
        expect(init.kernel?.byteLength).toBe(3);
        const search = worker.messages[1] as { type?: string };
        expect(search.type).toBe('search');
      }
      pool.dispose();
      await expect(pending).rejects.toThrow('已释放');
      expect(FakeWorker.instances.every((worker) => worker.terminated)).toBe(true);
    } finally {
      if (previousWorker === undefined) delete g.Worker;
      else g.Worker = previousWorker;
    }
  });
});

describe('跨核分发汇总与单线程一致（注入式伪调度）', () => {
  it('1/2/4 核分发汇总与单线程全量评估逐位一致', async () => {
    const p = setup();
    const reference = singleThread(p);
    for (const core of [1, 2, 4] as const) {
      const result = await pooled(core, p, engineDispatcher());
      expectSumsClose(result.sums, reference.sums);
      for (let i = 0; i < result.counts.length; i += 1) {
        expect(result.counts[i]).toBe(reference.counts[i]);
      }
      expect(result.sampledWorlds).toBe(reference.sampledWorlds);
    }
  }, 60_000);

  it('不支持 Worker → 自动降级主线程内联，与单线程一致', async () => {
    const p = setup();
    const reference = singleThread(p);
    const pool = new WorkerPool(WEIGHTS_BUFFER, 2, { supported: false });
    try {
      const result = await pool.runSearch({
        model: MODEL,
        observation: p.obs,
        rootActions: p.root,
        worlds: p.worlds,
        params: p.params,
        options: {},
      });
      expect(pool.usesWorkers()).toBe(false);
      expectSumsClose(result.sums, reference.sums);
      expect(result.counts).toEqual(reference.counts);
    } finally {
      pool.dispose();
    }
  });

  it('2/4 核切分的子块数分别为 2/4 且总顺序不变', () => {
    const p = setup();
    expect(splitWorlds(p.worlds, 2).length).toBe(2);
    expect(splitWorlds(p.worlds, 4).length).toBe(4);
    expect(splitWorlds(p.worlds, 4).flat()).toEqual(p.worlds);
  });

  it('supportsWorkers 在本机（Node）返回布尔能力探针', () => {
    expect(typeof supportsWorkers()).toBe('boolean');
  });

  it('Phase 6.5：serializableSearchOptions 去掉函数字段（now/wallNow/rng/worlds），保留 deadline 与行预算世界数', () => {
    const stripped = serializableSearchOptions({
      now: () => 1,
      wallNow: () => Date.now(),
      rng: mulberry32(1),
      worlds: [],
      useMinusOneForPassOnly: true,
      disableAlphaBeta: false,
      forceQuick: true,
      deadline: 123456,
      rowBudgetWorlds: 24,
    });
    expect(stripped).toEqual({
      useMinusOneForPassOnly: true,
      disableAlphaBeta: false,
      forceQuick: true,
      deadline: 123456,
      rowBudgetWorlds: 24,
    });
    expect(Object.keys(stripped).sort()).toEqual([
      'deadline',
      'disableAlphaBeta',
      'forceQuick',
      'rowBudgetWorlds',
      'useMinusOneForPassOnly',
    ]);
  });

  it('Phase 6.5：runSearch 自动注入 rowBudgetWorlds（总世界数）→ 行预算按总世界均分', async () => {
    const p = setup();
    const params: DanZeroSearchParameters = { ...p.params, rowBudget: p.worlds.length * 5 };
    const seen: number[] = [];
    const dispatcher: ChunkDispatcher = async (chunk, job) => {
      seen.push(job.options.rowBudgetWorlds ?? -1);
      const r = evaluateSearchChunk(job.model, job.observation, chunk, job.rootActions, job.params, job.options);
      return {
        sums: [...r.sums],
        counts: [...r.counts],
        exploredNodes: r.exploredNodes,
        sampledWorlds: r.sampledWorlds,
        timing: r.timing,
        rowsUsed: r.rowsUsed,
        qStats: r.qStats,
      };
    };
    const pool = new WorkerPool(WEIGHTS_BUFFER, 4, { dispatcher, forceDistributed: true, supported: true });
    try {
      const result = await pool.runSearch({
        model: MODEL,
        observation: p.obs,
        rootActions: p.root,
        worlds: p.worlds,
        params,
        options: {},
      });
      // 4 个分块，每块都收到「总世界数」= 6（不是本块 1~2 个）
      expect(seen).toEqual([6, 6, 6, 6]);
      expect(result.rowsUsed ?? 0).toBeGreaterThan(0);
    } finally {
      pool.dispose();
    }
  }, 60_000);
});
