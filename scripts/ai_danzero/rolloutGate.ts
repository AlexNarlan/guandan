/// <reference types="node" />
/**
 * Phase 5.5 — rollout「无作弊门」核心（基准侧，v2 计划）：
 *
 * 要回答：把叶子的 NN Q 换成「真实升级分」的 rollout 后，搜索改判是否不再有害？（Phase 7 层 2/3 的前置门）
 *
 * 做法（每个「残局关键局面」= 四家总余牌 ≤ endgameTotalCards）：
 * 1. 关键局面来自确定性自对弈（四家都是旧大师 DanZeroAgent argmax，哨兵口径）的真实对局；
 * 2. 在**采样世界**（K 个，belief 采样）里对 Top 根候选（NN Q 排序、含 NN top1）各 rollout 到终局：
 *    四家各按自己可见信息出牌（NN argmax 续打，DanZeroAgent），得该候选的真实升级分（决策者队伍视角 ±1/2/3）；
 * 3. 取 rollout 均值最高的候选作为「改判」动作；
 * 4. 用 Phase 2 的**改判裁判**（真实手牌分叉、argmax 续打）算 `refDelta = value(改判) − value(NN top1)`；
 * 5. 判定：`mean(refDelta)` 的 95% CI 下界 > 0 才允许进入 Phase 7 层 2/3。
 *
 * 无作弊：采样世界来自决策者自己的 Belief（读完前缀的公开信息）；裁判用真实牌局只在基准侧打分。
 * 计算代码与 worker 共用本文件（nodeRolloutGateWorker.ts 直接调用 runRolloutGateDeals）。
 */

import { mulberry32, teamOf } from '../../src/core/Deck';
import type { Card, Seat as AbsSeat } from '../../src/core/Deck';
import { GameRound } from '../../src/core/GameRound';
import { Belief } from '../../src/core/ai_v2/belief';
import type { HiddenHands } from '../../src/core/ai_v2/belief';
import { legalActions, observeRound } from '../../src/core/ai_v2/adapter';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { playRound } from '../../src/core/ai_v2/harness';
import { engineSeatOf, relativeSeatOf } from '../../src/core/ai_v2/seats';
import type { Agent, AgentAction, Combo, Observation, PlayRecord, Seat } from '../../src/core/ai_v2/types';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroSearchAgent } from '../../src/core/ai_danzero/DanZeroSearchAgent';
import { rootCandidateInfo, searchParametersForTier, seedForObservation, stableActionKey } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchOptions, DanZeroSearchParameters } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { judgeFork, summarizeReferee } from './referee';
import type { RefereeContext, RefereeFork, RefereeSummary } from './referee';
import type { TuneDeal } from '../ai-v2/m6Tuner';
import { makeDeals } from '../ai-v2/m6Tuner';
import type { DuelAssets } from './duelCore';

const ABS_SEATS: readonly AbsSeat[] = ['north', 'east', 'south', 'west'];
const INITIAL_HAND_SIZE = 27;
const MAX_PLAYOUT_ACTIONS = 2000;

export interface RolloutGateConfig {
  readonly dealCount: number;
  readonly seedBase: number;
  /** 残局阈值：四家总余牌 ≤ 该值才取样（v2：20~24） */
  readonly endgameTotalCards: number;
  /** 采样世界数 K（v2：64~128） */
  readonly worlds: number;
  /** 参与 rollout 重排的根候选数（含 NN top1；v2：Top2~3） */
  readonly topK: number;
  /** 每副最多取多少个决策点（缺省 1：该局第一个符合条件的残局决策点） */
  readonly maxPointsPerDeal: number;
  /** 编码口径（双方哨兵 = true） */
  readonly useMinusOneForPassOnly: boolean;
}

/** 单个决策点的门样本（可跨 worker 结构化克隆） */
export interface RolloutGateSample {
  readonly dealIndex: number;
  /** 决策在 playHistory 中的下标（前缀长度） */
  readonly recordIndex: number;
  /** 决策者相对座位（base='north' → 0..3 即 north/east/south/west） */
  readonly seat: number;
  /** 决策时四家总余牌 */
  readonly totalBefore: number;
  /** 参与重排的候选数 */
  readonly candidates: number;
  /** 各候选完成 rollouts 的世界数 */
  readonly completedWorlds: readonly number[];
  /** 各候选的 rollout 均值（真实升级分，决策者队伍视角） */
  readonly rolloutMeans: readonly number[];
  readonly nnTop1Key: string;
  readonly chosenKey: string;
  /** rollout 重排是否改判（chosen ≠ NN top1） */
  readonly changed: boolean;
  /** 改判裁判 refDelta = value(chosen) − value(nnTop1)；未改判为 0；异常为 null */
  readonly refDelta: number | null;
  /** 本决策点 rollout 耗时（ms，单线程口径） */
  readonly rolloutMs: number;
}

interface DecisionPoint {
  readonly recordIndex: number;
  readonly totalBefore: number;
}

// ---------------------------------------------------------------------------
// 基础工具：GameRound 重放 / NN argmax 续打
// ---------------------------------------------------------------------------

function roundFromHands(deal: TuneDeal, hands: Record<AbsSeat, readonly Card[]>): GameRound {
  return new GameRound({
    level: deal.level,
    roundNumber: 1,
    hands: {
      north: [...hands.north],
      east: [...hands.east],
      south: [...hands.south],
      west: [...hands.west],
    },
    firstLead: deal.firstLead,
  });
}

function applyRecord(round: GameRound, record: PlayRecord): void {
  const abs = engineSeatOf(record.seat, 'north');
  if (record.combo === null) round.pass(abs);
  else round.play(abs, record.combo.cards);
}

interface RolloutCtx {
  readonly model: DuelAssets['model'];
  readonly config: AIConfig;
  readonly useMinusOneForPassOnly: boolean;
}

/** 四家各按自己可见信息 NN argmax 续打到终局；返回决策者队伍的带符号升级分（±1/2/3） */
function playOutArgmax(round: GameRound, deciderAbs: AbsSeat, ctx: RolloutCtx): number {
  const fresh = (): Agent =>
    new DanZeroAgent({
      model: ctx.model,
      config: ctx.config,
      useMinusOneForPassOnly: ctx.useMinusOneForPassOnly,
      name: 'gate-rollout-argmax',
    });
  const agents: Record<Seat, Agent> = { 0: fresh(), 1: fresh(), 2: fresh(), 3: fresh() };
  const deciderTeam = teamOf(deciderAbs);
  let actions = 0;
  while (!round.isFinished) {
    actions += 1;
    if (actions > MAX_PLAYOUT_ACTIONS) throw new Error('rolloutGate: 续打动作数超限');
    const abs = round.currentTurn;
    const rel = relativeSeatOf(abs, 'north');
    const observation = observeRound(round, abs);
    const legal = legalActions(observation);
    const action: AgentAction = agents[rel].chooseAction(observation, legal.combos, legal.canPass);
    if (action === 'pass') round.pass(abs);
    else round.play(abs, action.cards);
  }
  const result = round.result;
  if (!result) throw new Error('rolloutGate: 续打未终局');
  return result.winningTeam === deciderTeam ? result.upgrade : -result.upgrade;
}

// ---------------------------------------------------------------------------
// 关键局面取样：「残局关键局面」= 搜索（balanced/tactical、nodeBudget=11、确定性预算）
// 在某局里真正走 full 且四家总余牌 ≤ 阈值的决策点
// ---------------------------------------------------------------------------

/** 每副最多扫描的关键局面数（跳过根候选塌缩成 1 个的点后仍能凑够每副样本） */
const MAX_SCAN_POINTS_PER_DEAL = 12;

function collectSearchDecisionPoints(
  deal: TuneDeal,
  assets: DuelAssets,
  config: RolloutGateConfig,
): { records: readonly PlayRecord[]; points: DecisionPoint[] } {
  const points: DecisionPoint[] = [];
  const seq = { count: 0 };
  const params: DanZeroSearchParameters = {
    ...searchParametersForTier('balanced'),
    budgetMs: 1_000_000_000,
    nodeBudget: 11,
    // 保持 5.5 门复现：显式关闭 6.5 行预算与 7 rollout 层（只按 nodeBudget + budgetMs 的确定性口径）
    rowBudget: undefined,
    rolloutTotalCards: undefined,
  };
  const make = (seat: Seat): Agent => {
    const inner = new DanZeroSearchAgent({
      model: assets.model,
      config: assets.duelConfig,
      tier: 'balanced',
      triggerMode: 'tactical',
      params,
      useMinusOneForPassOnly: config.useMinusOneForPassOnly,
      name: `gate-collect-${seat}`,
    });
    return {
      name: inner.name,
      chooseAction(observation, legal, canPass): AgentAction {
        const total =
          observation.hand.length +
          observation.handCounts[1] +
          observation.handCounts[2] +
          observation.handCounts[3];
        const index = seq.count;
        const action = inner.chooseAction(observation, legal, canPass);
        seq.count += 1;
        const decision = inner.lastDecision;
        if (
          decision !== null &&
          decision.mode === 'full' &&
          total <= config.endgameTotalCards &&
          points.length < MAX_SCAN_POINTS_PER_DEAL
        ) {
          points.push({ recordIndex: index, totalBefore: total });
        }
        return action;
      },
      chooseTribute(observation, options) {
        return inner.chooseTribute(observation, options);
      },
      chooseReturn(observation, options) {
        return inner.chooseReturn(observation, options);
      },
    };
  };
  const game = playRound(
    { level: deal.level, roundNumber: 1, hands: deal.hands, firstLead: deal.firstLead },
    { 0: make(0), 1: make(1), 2: make(2), 3: make(3) },
  );
  return { records: game.playHistory, points };
}

// ---------------------------------------------------------------------------
// 单个决策点：采样世界 → Top 根候选 rollout 重排 → 改判裁判打分
// ---------------------------------------------------------------------------

function beliefAtDecision(
  deal: TuneDeal,
  records: readonly PlayRecord[],
  prefix: number,
  deciderAbs: AbsSeat,
  config: AIConfig,
): { belief: Belief; observation: Observation } {
  const belief = new Belief(config);
  const round = roundFromHands(deal, deal.hands as unknown as Record<AbsSeat, readonly Card[]>);
  for (let i = 0; i < prefix; i += 1) {
    if (round.currentTurn === deciderAbs) belief.update(observeRound(round, deciderAbs));
    applyRecord(round, records[i]);
  }
  const observation = observeRound(round, deciderAbs);
  belief.update(observation);
  return { belief, observation };
}

function evaluatePoint(
  deal: TuneDeal,
  dealIndex: number,
  records: readonly PlayRecord[],
  point: DecisionPoint,
  assets: DuelAssets,
  config: RolloutGateConfig,
  params: DanZeroSearchParameters,
): RolloutGateSample | null {
  const prefix = point.recordIndex;
  const deciderRel = records[prefix].seat;
  const deciderAbs = engineSeatOf(deciderRel, 'north');

  const { belief, observation } = beliefAtDecision(deal, records, prefix, deciderAbs, assets.duelConfig);

  // 采样世界（决策者视角；种子由 Observation 指纹派生，可复现）
  const rng = mulberry32(seedForObservation(observation, params.baseSeed));
  const worlds: HiddenHands[] = [];
  for (let s = 0; s < Math.max(1, config.worlds); s += 1) worlds.push(belief.sampleHiddenHands(rng));

  const options: DanZeroSearchOptions = { useMinusOneForPassOnly: config.useMinusOneForPassOnly };
  const rootInfo = rootCandidateInfo(assets.model, observation, worlds[0], params, options);
  const nnTop1 = rootInfo.nnTop1Action;
  if (nnTop1 === null || rootInfo.actions.length === 0) return null;
  const nnTop1Key = stableActionKey(nnTop1);

  // Top 根候选：nnTop1 在前，其余按 NN 剪枝顺序补足
  const candidates: (Combo | 'pass')[] = [nnTop1];
  for (const action of rootInfo.actions) {
    if (candidates.length >= Math.max(2, config.topK)) break;
    if (stableActionKey(action) !== nnTop1Key) candidates.push(action);
  }
  if (candidates.length < 2) return null; // 没有可选替代 → 无改判空间

  // 反推世界初始手牌：初始 = 当前剩余 + 该座位在前缀里已出的牌
  const playedByAbs: Record<AbsSeat, Card[]> = { north: [], east: [], south: [], west: [] };
  for (let i = 0; i < prefix; i += 1) {
    const rec = records[i];
    if (rec.combo === null) continue;
    playedByAbs[engineSeatOf(rec.seat, 'north')].push(...rec.combo.cards);
  }
  const initialHandsFor = (world: HiddenHands): Record<AbsSeat, Card[]> => {
    const hands: Record<AbsSeat, Card[]> = { north: [], east: [], south: [], west: [] };
    for (const abs of ABS_SEATS) {
      const rel = relativeSeatOf(abs, deciderAbs);
      const remaining = rel === 0 ? observation.hand : world[rel as 1 | 2 | 3];
      hands[abs] = [...remaining, ...playedByAbs[abs]];
    }
    return hands;
  };

  const ctx: RolloutCtx = {
    model: assets.model,
    config: assets.duelConfig,
    useMinusOneForPassOnly: config.useMinusOneForPassOnly,
  };
  const startedAt = performance.now();
  const sums = new Array<number>(candidates.length).fill(0);
  const counts = new Array<number>(candidates.length).fill(0);
  for (const world of worlds) {
    const hands = initialHandsFor(world);
    if (ABS_SEATS.some((abs) => hands[abs].length !== INITIAL_HAND_SIZE)) continue; // 还原失败的世界丢弃
    for (let ci = 0; ci < candidates.length; ci += 1) {
      try {
        const round = roundFromHands(deal, hands);
        for (let i = 0; i < prefix; i += 1) applyRecord(round, records[i]);
        if (round.currentTurn !== deciderAbs) continue;
        const candidate = candidates[ci];
        if (candidate === 'pass') round.pass(deciderAbs);
        else round.play(deciderAbs, candidate.cards);
        sums[ci] += playOutArgmax(round, deciderAbs, ctx);
        counts[ci] += 1;
      } catch {
        // 该世界下该候选不可用（理论上不会发生）→ 跳过
      }
    }
  }
  const rolloutMs = performance.now() - startedAt;

  const means = sums.map((sum, i) => (counts[i] > 0 ? sum / counts[i] : Number.NaN));
  let bestIdx = 0;
  let bestMean = means[0];
  for (let i = 1; i < means.length; i += 1) {
    if (!Number.isFinite(means[i])) continue;
    if (!Number.isFinite(bestMean) || means[i] > bestMean + 1e-9) {
      bestIdx = i;
      bestMean = means[i];
    }
  }
  const chosen = candidates[bestIdx];
  const chosenKey = stableActionKey(chosen);
  const changed = chosenKey !== nnTop1Key;

  let refDelta: number | null = 0;
  if (changed) {
    const refCtx: RefereeContext = {
      model: assets.model,
      config: assets.duelConfig,
      armSeats: [deciderRel],
      useMinusOneForPassOnly: config.useMinusOneForPassOnly,
    };
    const fork: RefereeFork = { recordIndex: prefix, chosen, nnTop1 };
    refDelta = judgeFork(deal, records, fork, refCtx);
  }

  return {
    dealIndex,
    recordIndex: prefix,
    seat: deciderRel,
    totalBefore: point.totalBefore,
    candidates: candidates.length,
    completedWorlds: counts,
    rolloutMeans: means,
    nnTop1Key,
    chosenKey,
    changed,
    refDelta,
    rolloutMs,
  };
}

/** 对若干副（worker 可只跑自己的子集）取样 + 评估；各副独立 → 并行结果与串行一致 */
export function runRolloutGateDeals(
  dealIndices: readonly number[],
  config: RolloutGateConfig,
  assets: DuelAssets,
): RolloutGateSample[] {
  const deals = makeDeals(config.dealCount, config.seedBase);
  const params: DanZeroSearchParameters = {
    ...searchParametersForTier('balanced'),
    topM: Math.max(3, config.topK),
    rowBudget: undefined,
    rolloutTotalCards: undefined,
  };
  const samples: RolloutGateSample[] = [];
  const target = Math.max(1, config.maxPointsPerDeal);
  for (const dealIndex of dealIndices) {
    const deal = deals[dealIndex];
    if (!deal) continue;
    let collected: ReturnType<typeof collectSearchDecisionPoints>;
    try {
      collected = collectSearchDecisionPoints(deal, assets, config);
    } catch {
      continue; // 采集对局异常（罕见）跳过该副
    }
    const records = collected.records;
    let accepted = 0;
    for (const point of collected.points) {
      if (accepted >= target) break;
      const sample = evaluatePoint(deal, dealIndex, records, point, assets, config, params);
      if (sample) {
        samples.push(sample);
        accepted += 1;
      }
    }
  }
  return samples;
}

// ---------------------------------------------------------------------------
// 汇总（按副聚类的改判裁判 CI + 门判定）
// ---------------------------------------------------------------------------

export interface RolloutGateSummary {
  readonly deals: number;
  readonly samples: number;
  readonly changed: number;
  readonly changedRate: number;
  readonly referee: RefereeSummary;
  readonly rolloutMsMean: number;
  readonly worldsMean: number;
}

export function summarizeRolloutGate(samples: readonly RolloutGateSample[]): RolloutGateSummary {
  const byDeal = new Map<number, number[]>();
  const dealSet = new Set<number>();
  let changed = 0;
  let msTotal = 0;
  let worldsTotal = 0;
  for (const sample of samples) {
    dealSet.add(sample.dealIndex);
    msTotal += sample.rolloutMs;
    worldsTotal += sample.completedWorlds.length > 0 ? Math.max(...sample.completedWorlds) : 0;
    if (sample.changed) {
      changed += 1;
      if (sample.refDelta !== null) {
        const list = byDeal.get(sample.dealIndex) ?? [];
        list.push(sample.refDelta);
        byDeal.set(sample.dealIndex, list);
      }
    }
  }
  const n = Math.max(1, samples.length);
  return {
    deals: dealSet.size,
    samples: samples.length,
    changed,
    changedRate: changed / n,
    referee: summarizeReferee([...byDeal.values()]),
    rolloutMsMean: msTotal / n,
    worldsMean: worldsTotal / n,
  };
}
