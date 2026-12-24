/// <reference types="node" />
/**
 * 改判裁判（E2，基准侧专用；读取真实牌局只在基准侧，D2 允许）：
 *
 * 在「新大师改判（选中动作 ≠ NN top1）」的决策点用**真实牌局分叉**：
 * - 分支 A：执行搜索选中的动作；分支 B：执行 NN top1；
 * - 之后四家都只按各自可见信息走确定性 argmax（DanZeroAgent），一直打到终局；
 * - 记 `refDelta = value(A) − value(B)`（新大师队伍视角的带符号升级分 ±1/2/3）。
 *
 * 说明：改判点的前缀用真实对局 playHistory 重放（GameRound 确定性）；分支动作来自原
 * 决策时的合法集合，重放到同一状态后必然合法。续打时每个座位都用**全新** Agent 实例，
 * 避免 Belief 跨分支污染；也避免「用搜索策略继续打」带来的循环验证。
 */

import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import type { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { GameRound } from '../../src/core/GameRound';
import { teamOf } from '../../src/core/Deck';
import { legalActions, observeRound } from '../../src/core/ai_v2/adapter';
import { engineSeatOf, relativeSeatOf } from '../../src/core/ai_v2/seats';
import type { Agent, Card, Combo, PlayRecord, Seat } from '../../src/core/ai_v2/types';
import type { TuneDeal } from '../ai-v2/m6Tuner';

/** 一个待裁判的改判点 */
export interface RefereeFork {
  /** 该决策在 playHistory 中的下标（前缀长度；= 此前已发生的动作数） */
  readonly recordIndex: number;
  readonly chosen: Combo | 'pass';
  readonly nnTop1: Combo | 'pass';
}

export interface RefereeContext {
  readonly model: DanZeroModel;
  readonly config: AIConfig;
  /** 参与改判比较的“新大师”相对座位（如 [0,2] / [1,3]），用于取队伍符号 */
  readonly armSeats: readonly Seat[];
  /** 续打 argmax 的编码口径（undefined = 跟随全局开关） */
  readonly useMinusOneForPassOnly?: boolean;
}

const MAX_REFEREE_ACTIONS = 2000;

function cloneHands(deal: TuneDeal): Record<'north' | 'east' | 'south' | 'west', Card[]> {
  return {
    north: [...deal.hands.north],
    east: [...deal.hands.east],
    south: [...deal.hands.south],
    west: [...deal.hands.west],
  };
}

/** 从初始发牌重放 playHistory 的前 prefix 条动作，得到改判点状态 */
function replayPrefix(deal: TuneDeal, records: readonly PlayRecord[], prefix: number): GameRound {
  const round = new GameRound({
    level: deal.level,
    roundNumber: 1,
    hands: cloneHands(deal),
    firstLead: deal.firstLead,
  });
  for (let i = 0; i < prefix; i += 1) {
    const record = records[i];
    const abs = engineSeatOf(record.seat, 'north');
    if (record.combo === null) round.pass(abs);
    else round.play(abs, record.combo.cards);
  }
  return round;
}

function applyBranch(round: GameRound, action: Combo | 'pass'): void {
  const abs = round.currentTurn;
  if (action === 'pass') round.pass(abs);
  else round.play(abs, action.cards);
}

/** 四家各自只用自己可见信息的确定性 argmax，续打到终局；返回新大师队伍的带符号升级分 */
function playOutArgmax(round: GameRound, ctx: RefereeContext): number {
  const freshAgent = (): Agent =>
    new DanZeroAgent({
      model: ctx.model,
      config: ctx.config,
      useMinusOneForPassOnly: ctx.useMinusOneForPassOnly,
      name: 'referee-argmax',
    });
  const agents: Record<Seat, Agent> = {
    0: freshAgent(),
    1: freshAgent(),
    2: freshAgent(),
    3: freshAgent(),
  };
  let actions = 0;
  while (!round.isFinished) {
    actions += 1;
    if (actions > MAX_REFEREE_ACTIONS) throw new Error('referee: 续打动作数超限');
    const abs = round.currentTurn;
    const rel = relativeSeatOf(abs, 'north');
    const observation = observeRound(round, abs);
    const legal = legalActions(observation);
    const action = agents[rel].chooseAction(observation, legal.combos, legal.canPass);
    if (action === 'pass') round.pass(abs);
    else round.play(abs, action.cards);
  }
  const result = round.result;
  if (!result) throw new Error('referee: 续打未终局');
  const armTeam = teamOf(engineSeatOf(ctx.armSeats[0], 'north'));
  return result.winningTeam === armTeam ? result.upgrade : -result.upgrade;
}

/**
 * 对一个改判点做分叉裁判，返回 `value(chosen) − value(nnTop1)`；
 * 任一分支重放/续打异常时返回 null（调用方丢弃该样本并计数）。
 */
export function judgeFork(
  deal: TuneDeal,
  records: readonly PlayRecord[],
  fork: RefereeFork,
  ctx: RefereeContext,
): number | null {
  try {
    const roundA = replayPrefix(deal, records, fork.recordIndex);
    applyBranch(roundA, fork.chosen);
    const valueA = playOutArgmax(roundA, ctx);
    const roundB = replayPrefix(deal, records, fork.recordIndex);
    applyBranch(roundB, fork.nnTop1);
    const valueB = playOutArgmax(roundB, ctx);
    return valueA - valueB;
  } catch {
    return null;
  }
}

/** 裁判结果聚合：按牌局聚类的均值 + 95% CI（cluster-robust）与改判正确率 */
export interface RefereeSummary {
  readonly samples: number;
  readonly invalid: number;
  readonly meanDelta: number;
  readonly ciLow: number;
  readonly ciHigh: number;
  readonly positive: number;
  readonly negative: number;
  readonly zero: number;
  readonly correctRate: number;
}

/**
 * deltasByDeal：外层按“副”（deal）聚类，每个元素是该副（两局）里全部改判点的 refDelta。
 * 均值为总体平均；CI 用 cluster-robust 方差（按副聚类）：Var = G/(G-1)·Σ_c (S_c − n_c·mean)² / N²。
 */
export function summarizeReferee(deltasByDeal: readonly (readonly number[])[]): RefereeSummary {
  let samples = 0;
  let sum = 0;
  let positive = 0;
  let negative = 0;
  let zero = 0;
  let invalid = 0;
  const clusters: number[][] = [];
  for (const deltas of deltasByDeal) {
    if (!deltas || deltas.length === 0) continue;
    const valid: number[] = [];
    for (const delta of deltas) {
      if (!Number.isFinite(delta)) {
        invalid += 1;
        continue;
      }
      valid.push(delta);
      samples += 1;
      sum += delta;
      if (delta > 0) positive += 1;
      else if (delta < 0) negative += 1;
      else zero += 1;
    }
    if (valid.length > 0) clusters.push(valid);
  }
  if (samples === 0) {
    return {
      samples: 0,
      invalid,
      meanDelta: 0,
      ciLow: 0,
      ciHigh: 0,
      positive: 0,
      negative: 0,
      zero: 0,
      correctRate: 0,
    };
  }
  const mean = sum / samples;
  let acc = 0;
  for (const cluster of clusters) {
    const n = cluster.length;
    const s = cluster.reduce((a, b) => a + b, 0);
    const diff = s - n * mean;
    acc += diff * diff;
  }
  const clusterCount = clusters.length;
  const correction = clusterCount > 1 ? clusterCount / (clusterCount - 1) : 1;
  const variance = (correction * acc) / (samples * samples);
  const halfWidth = 1.96 * Math.sqrt(Math.max(0, variance));
  return {
    samples,
    invalid,
    meanDelta: mean,
    ciLow: mean - halfWidth,
    ciHigh: mean + halfWidth,
    positive,
    negative,
    zero,
    correctRate: positive / samples,
  };
}

