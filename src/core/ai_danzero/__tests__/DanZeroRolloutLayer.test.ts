/// <reference types="node" />
/**
 * Phase 7 — rollout 改判层（层 2）单测：
 * - 触发窗口只看总余牌（isRolloutWindow/totalCardsOf）；
 * - 窗口内走 rollout 层（stats.rollout 给出）：只提交完整世界、提交门槛 meanDiff > margin×SE、
 *   不改判时保持 NN top1（chosenIndex=0 / chosenKey=nnTop1Key）、不跑 minimax（exploredNodes=0）；
 * - 世界不足 minWorlds → 本层不启用（回落旧 minimax 路径，stats.rollout 缺省）；
 * - marginSE 极大 → 算但不改判；
 * - decideSearchWithPool：rollout 层在主线程执行（不调用 WorkerPool 分发）；
 * - chooseActionAsync 窗口内用 rolloutBudgetMs，结果与同步 chooseAction 一致；
 * - 同参数重复调用确定性一致。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { determineFirstLead, GameRound } from '../../GameRound';
import { dealCards, mulberry32 } from '../../Deck';
import { DEFAULT_AI_CONFIG } from '../../ai_v2/config';
import { Belief } from '../../ai_v2/belief';
import type { HiddenHands } from '../../ai_v2/belief';
import { isBombClass, legalActions, legalCombos, observeRound } from '../../ai_v2/adapter';
import { relativeSeatOf } from '../../ai_v2/seats';
import type { Combo, Observation, Seat } from '../../ai_v2/types';
import { DanZeroAgent } from '../DanZeroAgent';
import { DanZeroModel } from '../DanZeroModel';
import { DanZeroSearchAgent } from '../DanZeroSearchAgent';
import {
  decideSearch,
  decideSearchWithPool,
  isRolloutWindow,
  rootCandidateActions,
  searchParametersForTier,
  seedForObservation,
  totalCardsOf,
} from '../DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../DanZeroSearchEngine';
import { DanZeroWasmKernel } from '../wasm/kernel';
import { WorkerPool } from '../../../workers/WorkerPool';
import type { ChunkDispatcher } from '../../../workers/WorkerPool';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS = readFileSync(WEIGHTS_PATH);
const WEIGHTS_BUFFER: ArrayBuffer = Uint8Array.from(WEIGHTS).buffer;
const KERNEL = DanZeroWasmKernel.instantiate(readFileSync(KERNEL_PATH), WEIGHTS);
const MODEL = new DanZeroModel(WEIGHTS, { backend: 'wasm', wasmKernel: KERNEL });

/**
 * 真实残局局面 fixture：一副真实发牌用 DanZeroAgent（四家 argmax）打到
 * 「总余牌 ≤ targetTotal、可选动作 ≥ 2、无 H1 收尾、至少一个非炸弹动作」的首个决策点。
 * 返回的 Observation 含完整 playHistory → Belief/采样世界可直接复现（与实战口径一致）。
 */
function buildEndgameFixture(targetTotal: number): Observation {
  const deal = dealCards('2', mulberry32(20261224));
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
        model: MODEL,
        config: DEFAULT_AI_CONFIG,
        useMinusOneForPassOnly: true,
        name: 'fixture-argmax',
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
    if (total <= targetTotal && actionCount >= 2 && obs.hand.length >= 2 && noFinisher && hasNonBomb) {
      return obs;
    }
    const action = agents[rel].chooseAction(obs, legal.combos, legal.canPass);
    if (action === 'pass') round.pass(abs);
    else round.play(abs, action.cards);
  }
  throw new Error('buildEndgameFixture: 未找到符合条件的残局决策点');
}

/** 残局 fixture（总余牌 ≤ 12；落在默认 rollout 窗口 20 内） */
const ENDGAME_OBS = buildEndgameFixture(12);

function rolloutParams(overrides: Partial<DanZeroSearchParameters> = {}): DanZeroSearchParameters {
  return {
    ...searchParametersForTier('balanced'),
    samples: 20,
    depth: 1,
    endgame: false,
    budgetMs: 1_000_000,
    nodeBudget: 100_000,
    rowBudget: undefined,
    rolloutTotalCards: 20,
    rolloutWorlds: 16,
    rolloutCandidates: 2,
    rolloutMinWorlds: 16,
    rolloutMarginSE: 1.5,
    rolloutBudgetMs: 1_000_000,
    ...overrides,
  };
}

function worldsFor(obs: Observation, params: DanZeroSearchParameters): HiddenHands[] {
  const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
  const rng = mulberry32(seedForObservation(obs, params.baseSeed));
  const worlds: HiddenHands[] = [];
  for (let i = 0; i < params.samples; i += 1) worlds.push(belief.sampleHiddenHands(rng));
  return worlds;
}

function isValid(action: Combo | 'pass', obs: Observation): boolean {
  const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
  if (action === 'pass') return legal.canPass;
  return legal.combos.some((c) => c.type === action.type && c.key === action.key && c.size === action.size);
}

describe('Phase 7 — rollout 改判层（层 2）', () => {
  it('触发窗口只看总余牌；窗口外 stats.rollout 缺省', () => {
    const p = rolloutParams();
    const total = totalCardsOf(ENDGAME_OBS);
    expect(total).toBeGreaterThan(0);
    expect(total).toBeLessThanOrEqual(12); // fixture：打到总余牌 ≤ 12 的决策点
    expect(isRolloutWindow(ENDGAME_OBS, p)).toBe(true);
    expect(isRolloutWindow(ENDGAME_OBS, { ...p, rolloutTotalCards: undefined })).toBe(false);
    expect(isRolloutWindow(ENDGAME_OBS, { ...p, rolloutTotalCards: total - 1 })).toBe(false);

    const belief = new Belief(DEFAULT_AI_CONFIG).update(ENDGAME_OBS);
    const off = decideSearch(ENDGAME_OBS, belief, MODEL, 'balanced', 'always', {
      params: { ...p, rolloutTotalCards: undefined },
      now: () => 0,
    });
    expect(off.mode).toBe('full');
    expect(off.stats.rollout).toBeUndefined();
  }, 60_000);

  it('窗口内走 rollout 层：只提交完整世界、门槛一致性、不改判保持 NN top1、不跑 minimax、可复现', () => {
    const p = rolloutParams();
    const belief = new Belief(DEFAULT_AI_CONFIG).update(ENDGAME_OBS);
    const result = decideSearch(ENDGAME_OBS, belief, MODEL, 'balanced', 'tactical', {
      params: p,
      now: () => 0,
    });
    expect(result.mode).toBe('full');
    const r = result.stats.rollout;
    expect(r).toBeDefined();
    if (!r) return;
    expect(r.worlds).toBe(16);
    expect(r.candidates).toBe(2);
    expect(result.stats.exploredNodes).toBe(0); // 未跑 minimax
    expect(result.stats.rowsUsed ?? 0).toBeGreaterThan(0);
    expect(result.stats.rootCandidates).toBe(r.candidates);
    expect(result.stats.candidateCounts).toEqual([16, 16]);
    expect(isValid(result.action, ENDGAME_OBS)).toBe(true);
    expect(result.stats.nnTop1Key).toBeTruthy();
    expect(result.stats.chosenKey).toBeTruthy();
    if (r.committed) {
      expect(r.chosenIndex).toBeGreaterThan(0);
      expect(r.worlds).toBeGreaterThanOrEqual(p.rolloutMinWorlds ?? 16);
      expect(r.meanDiff).toBeGreaterThan((p.rolloutMarginSE ?? 1.5) * r.stdErr);
      expect(result.stats.changedFromNnTop1).toBe(true);
    } else {
      expect(r.chosenIndex).toBe(0);
      expect(result.stats.chosenKey).toBe(result.stats.nnTop1Key);
      expect(result.stats.changedFromNnTop1).toBe(false);
    }
    const again = decideSearch(
      ENDGAME_OBS,
      new Belief(DEFAULT_AI_CONFIG).update(ENDGAME_OBS),
      MODEL,
      'balanced',
      'tactical',
      { params: p, now: () => 0 },
    );
    expect(again.stats.chosenKey).toBe(result.stats.chosenKey);
    expect(again.stats.rollout?.meanDiff).toBe(r.meanDiff);
    expect(again.stats.rollout?.worlds).toBe(r.worlds);
    expect(again.stats.rollout?.meanScores).toEqual(r.meanScores);
  }, 60_000);

  it('世界不足 minWorlds → 本层不启用（stats.rollout 缺省，回落旧 minimax 路径）', () => {
    const p = rolloutParams({ rolloutMinWorlds: 100 });
    const belief = new Belief(DEFAULT_AI_CONFIG).update(ENDGAME_OBS);
    const result = decideSearch(ENDGAME_OBS, belief, MODEL, 'balanced', 'always', {
      params: p,
      now: () => 0,
    });
    expect(result.mode).toBe('full');
    expect(result.stats.rollout).toBeUndefined();
    expect(result.stats.exploredNodes).toBeGreaterThan(0);
    expect(isValid(result.action, ENDGAME_OBS)).toBe(true);
  }, 60_000);

  it('marginSE 极大 → 层执行但不改判（chosenIndex=0, chosenKey=nnTop1Key）', () => {
    const p = rolloutParams({ rolloutMarginSE: 1_000_000_000 });
    const belief = new Belief(DEFAULT_AI_CONFIG).update(ENDGAME_OBS);
    const result = decideSearch(ENDGAME_OBS, belief, MODEL, 'balanced', 'tactical', {
      params: p,
      now: () => 0,
    });
    const r = result.stats.rollout;
    expect(r).toBeDefined();
    if (!r) return;
    expect(r.committed).toBe(false);
    expect(r.chosenIndex).toBe(0);
    expect(result.stats.changedFromNnTop1).toBe(false);
    expect(result.stats.chosenKey).toBe(result.stats.nnTop1Key);
    expect(r.worlds).toBe(16);
  }, 60_000);

  it('decideSearchWithPool：rollout 层在主线程执行（不调用 WorkerPool 分发）', async () => {
    const p = rolloutParams();
    const belief = new Belief(DEFAULT_AI_CONFIG).update(ENDGAME_OBS);
    let dispatched = 0;
    const dispatcher: ChunkDispatcher = async () => {
      dispatched += 1;
      throw new Error('rollout 层不应分发到 WorkerPool');
    };
    const pool = new WorkerPool(WEIGHTS_BUFFER, 2, {
      dispatcher,
      forceDistributed: true,
      supported: true,
    });
    try {
      const result = await decideSearchWithPool(
        ENDGAME_OBS,
        belief,
        MODEL,
        'balanced',
        'tactical',
        pool,
        { params: p, now: () => 0 },
      );
      expect(result.stats.rollout).toBeDefined();
      expect(dispatched).toBe(0);
      expect(isValid(result.action, ENDGAME_OBS)).toBe(true);
    } finally {
      pool.dispose();
    }
  }, 60_000);

  it('chooseActionAsync 与同步 chooseAction 结果一致（窗口内使用 rollout 层）', async () => {
    const p = rolloutParams();
    const legal = legalCombos(ENDGAME_OBS.hand, ENDGAME_OBS.level, ENDGAME_OBS.lastPlay);
    const syncAgent = new DanZeroSearchAgent({
      model: MODEL,
      params: p,
      tier: 'balanced',
      triggerMode: 'tactical',
      now: () => 0,
      useMinusOneForPassOnly: true,
    });
    syncAgent.chooseAction(ENDGAME_OBS, legal.combos, legal.canPass);
    const asyncAgent = new DanZeroSearchAgent({
      model: MODEL,
      params: p,
      tier: 'balanced',
      triggerMode: 'tactical',
      now: () => 0,
      useMinusOneForPassOnly: true,
    });
    await asyncAgent.chooseActionAsync(ENDGAME_OBS, legal.combos, legal.canPass);
    expect(syncAgent.lastDecision?.stats.rollout).toBeDefined();
    expect(asyncAgent.lastDecision?.stats.rollout).toBeDefined();
    expect(asyncAgent.lastDecision?.stats.chosenKey).toBe(syncAgent.lastDecision?.stats.chosenKey);
    expect(asyncAgent.lastDecision?.stats.rollout?.worlds).toBe(
      syncAgent.lastDecision?.stats.rollout?.worlds,
    );
  }, 60_000);

  it('worlds / rootCandidateActions 可构造 rollout 候选（3 候选 smoke）', () => {
    const p = rolloutParams({ rolloutCandidates: 3 });
    const worlds = worldsFor(ENDGAME_OBS, p);
    expect(worlds).toHaveLength(20);
    const root = rootCandidateActions(MODEL, ENDGAME_OBS, worlds[0], p, {
      useMinusOneForPassOnly: true,
    });
    expect(root.length).toBeGreaterThanOrEqual(1);
  });
});

