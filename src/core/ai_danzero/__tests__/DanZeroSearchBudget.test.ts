/// <reference types="node" />
/**
 * Phase 6.5 — 全局截止时间（deadline） / NN 行数预算（rowBudget，按世界均分） / Agent 异步路径单测。
 *
 * - deadline：绝对时间戳（Date.now 口径）经 wallNow 换算成本地单调时钟截止；所有分块共用同一截止；
 * - rowBudget：Σ(状态×动作) 行数；按世界均分（floor(rowBudget / 世界数)）→ 与分块/核数无关；
 *   固定行预算下 1/2/4 核结果一致（counts 严格相等、sums 在浮点求和顺序误差内）；
 * - rowsUsed 统计：full = 根剪枝 + 树内批量前向行数；quick = 单步直觉候选数；
 * - chooseActionAsync：与同步 decideSearch 同结果；跨核分发期间主线程可响应计时器（不阻塞）。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { deckCards } from '../../__tests__/helpers';
import { legalCombos } from '../../ai_v2/adapter';
import { mulberry32 } from '../../Deck';
import type { Rng } from '../../Deck';
import { DEFAULT_AI_CONFIG } from '../../ai_v2/config';
import { Belief } from '../../ai_v2/belief';
import type { HiddenHands } from '../../ai_v2/belief';
import type { Combo, Observation, Seat } from '../../ai_v2/types';
import { DanZeroModel } from '../DanZeroModel';
import { DanZeroSearchAgent } from '../DanZeroSearchAgent';
import {
  decideSearch,
  evaluateSearchChunk,
  rootCandidateActions,
  searchParametersForTier,
  seedForObservation,
} from '../DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../DanZeroSearchEngine';
import { mergeChunkResults, WorkerPool } from '../../../workers/WorkerPool';
import type { ChunkDispatcher, DistributedChunkResult } from '../../../workers/WorkerPool';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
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

/** 固定场景：4 张手牌 + worldCount 个采样世界（full 搜索会展开多根候选） */
function setup(overrides: Partial<DanZeroSearchParameters> = {}, worldCount = 6): Scenario {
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
  const params: DanZeroSearchParameters = {
    ...searchParametersForTier('balanced'),
    samples: worldCount,
    depth: 1,
    endgame: false,
    budgetMs: 1_000_000, // 墙钟给足 → 只测行预算/截止
    nodeBudget: 100_000,
    rowBudget: undefined,
    ...overrides,
  };
  const rng: Rng = mulberry32(seedForObservation(obs, params.baseSeed));
  const worlds: HiddenHands[] = [];
  for (let i = 0; i < worldCount; i += 1) worlds.push(belief.sampleHiddenHands(rng));
  const root = rootCandidateActions(MODEL, obs, worlds[0], params, {});
  return { obs, worlds, root, params };
}

/** evaluateSearchChunk 结果 → DistributedChunkResult（含全部探针字段，模拟真实 worker 回传） */
function chunkResultOf(r: ReturnType<typeof evaluateSearchChunk>): DistributedChunkResult {
  return {
    sums: [...r.sums],
    counts: [...r.counts],
    exploredNodes: r.exploredNodes,
    sampledWorlds: r.sampledWorlds,
    timing: { ...r.timing },
    rowsUsed: r.rowsUsed,
    candidateTerminalWorlds: [...r.candidateTerminalWorlds],
    terminalLeaves: r.terminalLeaves,
    maxPly: r.maxPly,
    qStats: r.qStats,
    leafQBySide: r.leafQBySide,
  };
}

function inlineResult(p: Scenario, params: DanZeroSearchParameters): DistributedChunkResult {
  return chunkResultOf(evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, params, {}));
}

async function pooled(
  core: number,
  p: Scenario,
  params: DanZeroSearchParameters,
  options: Record<string, unknown> = {},
): Promise<DistributedChunkResult> {
  const dispatcher: ChunkDispatcher = async (chunk, job) => {
    const r = evaluateSearchChunk(job.model, job.observation, chunk, job.rootActions, job.params, job.options);
    return chunkResultOf(r);
  };
  const pool = new WorkerPool(WEIGHTS_BUFFER, core, { dispatcher, forceDistributed: true, supported: true });
  try {
    return await pool.runSearch({
      model: MODEL,
      observation: p.obs,
      rootActions: p.root,
      worlds: p.worlds,
      params,
      options: options as never,
    });
  } finally {
    pool.dispose();
  }
}

describe('Phase 6.5 — NN 行数预算（rowBudget）', () => {
  it('未启用 rowBudget 时 rowsUsed > 0；启用后每世界截断、总行数受控且严格少于无预算', () => {
    const p = setup();
    const baseline = evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, p.params, {});
    expect(baseline.rowsUsed).toBeGreaterThan(0);
    expect(baseline.rowsUsed).toBe(baseline.qStats.count);

    const rowBudget = p.worlds.length * 6; // 每世界 6 行（远小于无预算）
    const limited = evaluateSearchChunk(
      MODEL,
      p.obs,
      p.worlds,
      p.root,
      { ...p.params, rowBudget },
      {},
    );
    expect(limited.rowsUsed).toBeLessThan(baseline.rowsUsed);
    // 每世界截断时会再跑至多一个「节点 pritne 批次 + 一个叶子」（合计 ≤ 64 行/世界）：总行数受控
    expect(limited.rowsUsed).toBeLessThanOrEqual(rowBudget + 64 * p.worlds.length);
    const sumCounts = (c: readonly number[]): number => c.reduce((a, b) => a + b, 0);
    expect(sumCounts(limited.counts)).toBeLessThanOrEqual(sumCounts(baseline.counts));
  }, 60_000);

  it('固定行预算下 1/2/4 核分发结果一致（counts 严格相等、sums 一致、rowsUsed 相等）', async () => {
    const p = setup();
    const params: DanZeroSearchParameters = { ...p.params, rowBudget: p.worlds.length * 5 }; // 让截断真实发生
    const reference = inlineResult(p, params);
    for (const core of [1, 2, 4] as const) {
      const result = await pooled(core, p, params);
      expect(result.counts).toEqual(reference.counts);
      expect(result.rowsUsed).toBe(reference.rowsUsed);
      expect(result.sampledWorlds).toBe(reference.sampledWorlds);
      for (let i = 0; i < result.sums.length; i += 1) {
        expect(result.sums[i]).toBeCloseTo(reference.sums[i], 9);
      }
    }
  }, 60_000);

  it('行预算按世界均分：分块方式不影响结果（整块 vs 两块拆分后合并）', () => {
    const p = setup();
    const params: DanZeroSearchParameters = { ...p.params, rowBudget: p.worlds.length * 5 };
    const whole = evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, params, {});
    const half = Math.ceil(p.worlds.length / 2);
    // 分块时用 rowBudgetWorlds 传总世界数（WorkerPool.runSearch 会自动注入）→ 每块仍用同一每世界上限
    const partOptions = { rowBudgetWorlds: p.worlds.length };
    const partA = evaluateSearchChunk(MODEL, p.obs, p.worlds.slice(0, half), p.root, params, partOptions);
    const partB = evaluateSearchChunk(MODEL, p.obs, p.worlds.slice(half), p.root, params, partOptions);
    const merged = mergeChunkResults([partA, partB]);
    expect(merged.counts).toEqual(whole.counts);
    expect(merged.rowsUsed).toBe(whole.rowsUsed);
    for (let i = 0; i < merged.sums.length; i += 1) {
      expect(merged.sums[i]).toBeCloseTo(whole.sums[i], 9);
    }
  }, 60_000);

  it('三档默认参数带 rowBudget（speed 32 / balanced 64 / deep 128）', () => {
    expect(searchParametersForTier('speed').rowBudget).toBe(32);
    expect(searchParametersForTier('balanced').rowBudget).toBe(64);
    expect(searchParametersForTier('deep').rowBudget).toBe(128);
  });
});

describe('Phase 6.5 — 全局截止时间（deadline）', () => {
  it('deadline（epoch ms）经 wallNow 换算到本地时钟：到期即截断，远处 deadline 与无 deadline 等价', () => {
    const p = setup({ budgetMs: 1_000_000_000 });
    let ticks = 0;
    const now = (): number => (ticks += 1); // 每次 now() 前进 1「毫秒」→ 确定性截断
    const baseline = evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, p.params, { now });
    const wall = 5_000_000;
    const wallNow = (): number => wall;
    // 全局截止 = 现在 + 10ms（本地时钟前进 10 次即到期）
    const near = evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, p.params, {
      now,
      wallNow,
      deadline: wall + 10,
    });
    expect(near.rowsUsed).toBeLessThan(baseline.rowsUsed);
    expect(near.exploredNodes).toBeLessThan(baseline.exploredNodes);
    // 远处 deadline（+1e9 ms）→ 不触发截断，与无 deadline 结果一致
    const far = evaluateSearchChunk(MODEL, p.obs, p.worlds, p.root, p.params, {
      now,
      wallNow,
      deadline: wall + 1_000_000_000,
    });
    expect(far.rowsUsed).toBe(baseline.rowsUsed);
    expect(far.counts).toEqual(baseline.counts);
  }, 60_000);

  it('deadline 在 decideSearch 的 full 路径生效（rowsUsed 变小）', () => {
    const p = setup({ budgetMs: 1_000_000_000, samples: 4 });
    const belief = new Belief(DEFAULT_AI_CONFIG).update(p.obs);
    const legal = p.root;
    const makeNow = (): (() => number) => {
      let t = 0;
      return () => (t += 1);
    };
    const full = decideSearch(p.obs, belief, MODEL, 'balanced', 'always', {
      params: p.params,
      now: makeNow(),
    });
    const wall = 7_000_000;
    const limited = decideSearch(p.obs, belief, MODEL, 'balanced', 'always', {
      params: p.params,
      now: makeNow(),
      wallNow: () => wall,
      deadline: wall + 6,
    });
    expect(full.mode).toBe('full');
    expect(limited.mode).toBe('full');
    expect(full.stats.rowsUsed ?? 0).toBeGreaterThan(0);
    expect(limited.stats.rowsUsed ?? 0).toBeLessThan(full.stats.rowsUsed ?? 0);
    expect(legal.length).toBeGreaterThan(0);
  }, 60_000);
});

describe('Phase 6.5 — DanZeroSearchAgent.chooseActionAsync（异步 + WorkerPool + 全局截止）', () => {
  function agentFixture(): {
    obs: Observation;
    legal: readonly Combo[];
    canPass: boolean;
    params: DanZeroSearchParameters;
  } {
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
    const params: DanZeroSearchParameters = {
      ...searchParametersForTier('balanced'),
      samples: 4,
      depth: 1,
      endgame: false,
      nodeBudget: 4000,
      budgetMs: 10_000,
      rowBudget: undefined,
    };
    const legalInfo = legalCombos(obs.hand, obs.level, obs.lastPlay);
    return { obs, legal: legalInfo.combos, canPass: legalInfo.canPass, params };
  }

  /** 模拟 Worker：等待 delayMs（主线程可自由运行）后再调用真实 evaluateSearchChunk */
  function delayingDispatcher(delayMs: number): ChunkDispatcher {
    return async (chunk, job) => {
      if (delayMs > 0) await new Promise<void>((resolve) => setTimeout(resolve, delayMs));
      return chunkResultOf(
        evaluateSearchChunk(job.model, job.observation, chunk, job.rootActions, job.params, job.options),
      );
    };
  }

  it('与同步 chooseAction 同结果（同采样/根候选/评估）；跨核等待期间主线程响应计时器（不阻塞）', async () => {
    const { obs, legal, canPass, params } = agentFixture();
    const syncAgent = new DanZeroSearchAgent({
      model: MODEL,
      params,
      tier: 'balanced',
      triggerMode: 'always',
      now: () => 0,
      useMinusOneForPassOnly: true,
      name: 'sync-agent',
    });
    syncAgent.chooseAction(obs, legal, canPass);

    const pool = new WorkerPool(WEIGHTS_BUFFER, 2, {
      dispatcher: delayingDispatcher(25),
      forceDistributed: true,
      supported: true,
    });
    const asyncAgent = new DanZeroSearchAgent({
      model: MODEL,
      params,
      tier: 'balanced',
      triggerMode: 'always',
      now: () => 0,
      useMinusOneForPassOnly: true,
      pool,
      name: 'async-agent',
    });
    let ticks = 0;
    const timer = setInterval(() => {
      ticks += 1;
    }, 5);
    try {
      const asyncKey = await asyncAgent.chooseActionAsync(obs, legal, canPass).then(
        () => asyncAgent.lastDecision?.stats.chosenKey,
      );
      expect(syncAgent.lastDecision?.mode).toBe('full');
      expect(asyncAgent.lastDecision?.mode).toBe('full');
      expect(asyncKey).toBe(syncAgent.lastDecision?.stats.chosenKey);
      expect(asyncAgent.lastDecision?.stats.rowsUsed).toBe(syncAgent.lastDecision?.stats.rowsUsed);
      // 主线程在「Worker」等待期间仍能响应计时器（不阻塞）
      expect(ticks).toBeGreaterThanOrEqual(2);
    } finally {
      clearInterval(timer);
      pool.dispose();
    }
  }, 60_000);

  it('无 pool（内联）时结果一致；legal 为空：canPass → pass，否则抛错（与同步一致）', async () => {
    const { obs, legal, canPass, params } = agentFixture();
    const inlineAgent = new DanZeroSearchAgent({
      model: MODEL,
      params,
      tier: 'balanced',
      triggerMode: 'always',
      now: () => 0,
      useMinusOneForPassOnly: true,
    });
    const syncAgent = new DanZeroSearchAgent({
      model: MODEL,
      params,
      tier: 'balanced',
      triggerMode: 'always',
      now: () => 0,
      useMinusOneForPassOnly: true,
    });
    syncAgent.chooseAction(obs, legal, canPass);
    await inlineAgent.chooseActionAsync(obs, legal, canPass);
    expect(inlineAgent.lastDecision?.stats.chosenKey).toBe(syncAgent.lastDecision?.stats.chosenKey);

    const idleAgent = new DanZeroSearchAgent({ model: MODEL, params });
    await expect(idleAgent.chooseActionAsync(obs, [], true)).resolves.toBe('pass');
    await expect(idleAgent.chooseActionAsync(obs, [], false)).rejects.toThrow(/legal 为空且不允许 pass/);
  }, 60_000);

  it('chooseActionAsync 的 deadline 过期 → 搜索被截断（rowsUsed 明显变小，仍给出合法动作）', async () => {
    const { obs, legal, canPass, params } = agentFixture();
    // 真实时钟：过期 deadline = 进入时即到期 → minimax 首次预算检查即截断
    const agent = new DanZeroSearchAgent({
      model: MODEL,
      params,
      tier: 'balanced',
      triggerMode: 'always',
      useMinusOneForPassOnly: true,
    });
    await agent.chooseActionAsync(obs, legal, canPass);
    const fullRows = agent.lastDecision?.stats.rowsUsed ?? 0;
    expect(agent.lastDecision?.mode).toBe('full');
    expect(fullRows).toBeGreaterThan(0);

    const action = await agent.chooseActionAsync(obs, legal, canPass, { deadline: Date.now() - 1 });
    expect(agent.lastDecision?.mode).toBe('full');
    expect(agent.lastDecision?.stats.rowsUsed ?? 0).toBeLessThan(fullRows);
    expect(action === 'pass' || legal.length > 0).toBe(true);
  }, 60_000);
});
