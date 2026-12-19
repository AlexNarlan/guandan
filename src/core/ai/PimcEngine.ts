/**
 * 共享 PIMC 搜索引擎（中级浅层 / 高级深层统一底层）
 *
 * 设计要点：
 * 1. 只读取严格合规的 AIPlayerObservation（自己手牌 + 公开信息），
 *    未知牌池 = 完整牌库 − 自己手牌 − 场上已出明牌；
 * 2. 中级档（浅层）：16 组世界、40ms 预算、关闭 Pass 负向推理（均匀采样）、
 *    候选池仅取前 2~3 个常规代表走法；
 * 3. 高级档（深层）：60 组世界、160ms 预算（硬上限 250ms）、开启 Pass 负向推理、
 *    扩充战略候选池（最多 5~6 个覆盖不同维度的候选）、无保守切换阈值，
 *    直接按多世界模拟的胜率与净收益选出最优走法；
 * 4. 中级与高级共享同一套推演（Rollout）与计分逻辑，仅在算力梯度与推理维度上区分；
 * 5. 推演内部领出遵循 HandDecomposer 基本牌型结构：不把三张拆成对子出、
 *    不把红心逢人配当普通单张 15 乱出、不在残局前无意义地开局甩高阶炸弹。
 */

import { BIG_JOKER_VALUE, BOMB_TIER, NORMAL_RANKS, SMALL_JOKER_VALUE, SUITS } from '../types';
import type {
  BombTierValue,
  Card,
  EvaluatedHand,
  Level,
  NormalRank,
  PatternKind,
  Rank,
} from '../types';
import { canBeat, effectiveRankValue, evaluateAll, isWildCard } from '../CardEvaluator';
import { SEATS, createDeck, mulberry32, nextSeat, partnerOf, teamOf } from '../Deck';
import type { Seat, Team } from '../Deck';
import { decomposeHand } from './HandDecomposer';
import {
  bombBeats,
  bombCandidates,
  candidateBeats,
  candidateKey,
  nonBombCandidatesOfKind,
  profileHand,
} from './candidates';
import type { HandProfile, PlayCandidate } from './candidates';
import type { AIDecision, AIPlayerObservation } from './types';

export const PIMC_HARD_CAP_MS = 250;
export const ROLLOUT_MAX_MOVES = 240;

export type PimcTier = 'medium' | 'expert';

export interface PimcSearchConfig {
  readonly tier: PimcTier;
  /** 采样世界数 */
  readonly samples: number;
  /** 单步时间预算（毫秒） */
  readonly timeBudgetMs: number;
  /** 单步硬上限（毫秒） */
  readonly hardCapMs: number;
  /** 是否启用 Pass 负向推理采样 */
  readonly usePassInference: boolean;
  /** 候选池上限 */
  readonly maxCandidates: number;
  /** 渐进剪枝：前若干组世界全候选评估后保留的候选数量（缺省不剪枝） */
  readonly pruneAfterSamples?: number;
  readonly pruneKeep?: number;
}

/** 中级档（浅层 PIMC）：16 组世界 / 40ms / 均匀采样 / 前 2~3 个常规候选 */
export const MEDIUM_PIMC_CONFIG: PimcSearchConfig = Object.freeze({
  tier: 'medium',
  samples: 16,
  timeBudgetMs: 40,
  hardCapMs: PIMC_HARD_CAP_MS,
  usePassInference: false,
  maxCandidates: 3,
});

/** 高级档（深层完全体 PIMC）：60 组世界 / 160ms（硬上限 250ms）/ 负向推理 / 最多 6 候选 */
export const EXPERT_PIMC_CONFIG: PimcSearchConfig = Object.freeze({
  tier: 'expert',
  samples: 60,
  timeBudgetMs: 160,
  hardCapMs: PIMC_HARD_CAP_MS,
  usePassInference: true,
  maxCandidates: 6,
});

export interface PimcRuntimeOptions {
  /** 覆盖采样世界数（测试 / 调参用） */
  readonly samples?: number;
  /** 覆盖时间预算（毫秒，仍受硬上限约束） */
  readonly timeBudgetMs?: number;
  /** 覆盖硬上限（毫秒） */
  readonly hardCapMs?: number;
  /** 覆盖 Pass 负向推理开关 */
  readonly usePassInference?: boolean;
  /** 随机数源（测试可注入确定性 RNG） */
  readonly rng?: () => number;
}

function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/** 用公开观测做一个稳定的 32 位种子：默认采样可复现，且不同牌面会得到不同随机世界 */
export function observationSeed(observation: AIPlayerObservation): number {
  let hash = 2166136261;
  const mix = (text: string): void => {
    for (let index = 0; index < text.length; index += 1) {
      hash ^= text.charCodeAt(index);
      hash = Math.imul(hash, 16777619);
    }
  };
  mix(observation.level);
  mix(observation.self);
  mix(String(observation.consecutivePasses));
  for (const seat of SEATS) mix(`${seat}:${observation.handCounts[seat] ?? 0}`);
  for (const card of observation.hand) mix(card.id);
  mix(String(observation.playedCards.length));
  mix(String(observation.passHistory.length));
  if (observation.lastPlay) {
    mix(observation.lastPlay.kind);
    mix(String(observation.lastPlay.value));
    mix(String(observation.lastPlay.length));
    for (const card of observation.lastPlay.cards) mix(card.id);
  }
  mix(observation.lastMoveBy ?? '-');
  return hash >>> 0;
}

// ---------------------------------------------------------------------------
// 记牌器倒推与未知牌池采样
// ---------------------------------------------------------------------------

/**
 * 记牌器倒推：完整牌库 − 自己手牌 − 场上已打出的明牌 = 未知牌池。
 * 只使用公开信息与自己的手牌，绝不接触其他玩家真实手牌。
 */
export function computeUnknownPool(observation: AIPlayerObservation): Card[] {
  const seen = new Set<string>();
  for (const card of observation.playedCards) seen.add(card.id);
  for (const card of observation.hand) seen.add(card.id);
  return createDeck().filter((card) => !seen.has(card.id));
}

/** 某座位基于公开 Pass 历史得到的牌力否定约束 */
interface PassConstraint {
  /** 面对单张阈值：更低权重持有“有效点数更大”的牌 */
  singleThreshold: number | null;
  /** 面对对子阈值：更低权重持有更大点数的牌（对子概率惩罚） */
  pairThreshold: number | null;
}

function buildPassConstraints(
  observation: AIPlayerObservation,
): Partial<Record<Seat, PassConstraint>> {
  const constraints: Partial<Record<Seat, PassConstraint>> = {};
  for (const record of observation.passHistory) {
    const seat = record.player;
    if (seat === observation.self) continue;
    if (record.facedBy === null) continue;
    // 面对队友出牌时的 Pass 属于 2v2 默契让路，不泄露牌力
    if (record.facedBy === partnerOf(seat)) continue;
    const value = record.faced.value;
    const existing = constraints[seat] ?? { singleThreshold: null, pairThreshold: null };
    if (record.faced.kind === 'single') {
      if (existing.singleThreshold === null || value > existing.singleThreshold) {
        constraints[seat] = { ...existing, singleThreshold: value };
      }
    } else if (record.faced.kind === 'pair') {
      if (existing.pairThreshold === null || value > existing.pairThreshold) {
        constraints[seat] = { ...existing, pairThreshold: value };
      }
    }
  }
  return constraints;
}

function weightForConstraint(
  card: Card,
  level: Level,
  constraint: PassConstraint | undefined,
): number {
  if (!constraint) return 1;
  const value = effectiveRankValue(card.rank, level);
  let weight = 1;
  if (constraint.singleThreshold !== null && value > constraint.singleThreshold) {
    // 面对单张 A 等大单主动 Pass：持有更大单牌的权重显著降低
    weight *= 0.15;
  }
  if (constraint.pairThreshold !== null && value > constraint.pairThreshold) {
    // 面对对 K 等大对主动 Pass：高点数牌权重适度降低（组成更大对子概率下降）
    weight *= 0.35;
  }
  return Math.max(weight, 0.01);
}

function drawWeightedCard(
  remaining: Card[],
  level: Level,
  constraint: PassConstraint | undefined,
  rng: () => number,
): Card {
  if (!constraint || remaining.length === 1) {
    const index = Math.min(remaining.length - 1, Math.floor(rng() * remaining.length));
    return remaining.splice(index, 1)[0];
  }
  const weights = new Array<number>(remaining.length);
  let total = 0;
  for (let index = 0; index < remaining.length; index += 1) {
    const weight = weightForConstraint(remaining[index], level, constraint);
    weights[index] = weight;
    total += weight;
  }
  let roll = rng() * total;
  let chosen = remaining.length - 1;
  for (let index = 0; index < remaining.length; index += 1) {
    roll -= weights[index];
    if (roll <= 0) {
      chosen = index;
      break;
    }
  }
  return remaining.splice(chosen, 1)[0];
}

function sampleHandsWithConstraints(
  observation: AIPlayerObservation,
  pool: readonly Card[],
  rng: () => number,
  constraints: Partial<Record<Seat, PassConstraint>>,
): Record<Seat, Card[]> | null {
  const others = SEATS.filter((seat) => seat !== observation.self);
  const totalNeeded = others.reduce(
    (sum, seat) => sum + Math.max(0, observation.handCounts[seat] ?? 0),
    0,
  );
  if (pool.length === 0 && totalNeeded > 0) return null;

  // 优先处理带 Pass 约束的座位（先满足约束，剩余牌再分给无约束座位）
  const ordered = [...others].sort((a, b) => {
    const aConstrained = constraints[a] ? 1 : 0;
    const bConstrained = constraints[b] ? 1 : 0;
    if (aConstrained !== bConstrained) return bConstrained - aConstrained;
    return (observation.handCounts[a] ?? 0) - (observation.handCounts[b] ?? 0);
  });

  const remaining = [...pool];
  const hands: Record<Seat, Card[]> = { north: [], south: [], east: [], west: [] };
  let duplicateCounter = 0;
  for (const seat of ordered) {
    const count = Math.max(0, observation.handCounts[seat] ?? 0);
    const constraint = constraints[seat];
    for (let index = 0; index < count; index += 1) {
      if (remaining.length > 0) {
        hands[seat].push(drawWeightedCard(remaining, observation.level, constraint, rng));
      } else {
        const base = pool[duplicateCounter % pool.length];
        duplicateCounter += 1;
        hands[seat].push({ ...base, id: `${base.id}#sampled-${duplicateCounter}` });
      }
    }
  }
  return hands;
}

/**
 * 从未知牌池按各家剩余张数采样一组假想对手手牌。
 * 启用 Pass 负向推理时，根据公开 Pass 历史对高牌分配施加权重惩罚。
 */
export function sampleOpponentHands(
  observation: AIPlayerObservation,
  pool: readonly Card[],
  rng: () => number,
  usePassInference = true,
): Record<Seat, Card[]> | null {
  const constraints = usePassInference ? buildPassConstraints(observation) : {};
  return sampleHandsWithConstraints(observation, pool, rng, constraints);
}

// ---------------------------------------------------------------------------
// 候选池（共享生成工具：中级前 2~3 个常规代表 / 高级多维度战略候选）
// ---------------------------------------------------------------------------

function removeCards(hand: readonly Card[], cards: readonly Card[]): Card[] {
  const ids = new Set(cards.map((card) => card.id));
  return hand.filter((card) => !ids.has(card.id));
}

/** 打出某组牌后，剩余手牌的最优拆牌手数 */
export function remainingHandCount(
  hand: readonly Card[],
  cards: readonly Card[],
  level: Level,
): number {
  return decomposeHand(removeCards(hand, cards), level).handCount;
}

/** 整手牌能否一次性打出并压过桌面 */
export function findWholeHandFinish(observation: AIPlayerObservation): PlayCandidate | null {
  const hand = observation.hand;
  if (hand.length === 0 || hand.length > 8) return null;
  const lastPlay = observation.lastPlay;
  const interpretations = evaluateAll(hand, observation.level);
  if (interpretations.length === 0) return null;
  let chosen: EvaluatedHand;
  if (lastPlay) {
    const winners = interpretations.filter((candidate) => canBeat(candidate, lastPlay));
    if (winners.length === 0) return null;
    chosen = winners[0];
  } else {
    chosen = interpretations[0];
  }
  return {
    cards: hand,
    kind: chosen.kind,
    length: chosen.length,
    value: chosen.value,
    bombTier: chosen.bombTier,
    wildsUsed: hand.filter((card) => isWildCard(card, observation.level)).length,
    mainRank: chosen.mainRank,
  };
}

/** 是否为“把红心逢人配当普通单张乱出”的候选 */
function isWildSingleCandidate(candidate: PlayCandidate, level: Level): boolean {
  return (
    candidate.kind === 'single' &&
    candidate.cards.length === 1 &&
    isWildCard(candidate.cards[0], level)
  );
}

/** 领出候选：来自最优拆牌的各牌组（保证候选彼此不重叠、决策连贯） */
export function collectLeadChoices(observation: AIPlayerObservation): PlayCandidate[] {
  const decomposition = decomposeHand(observation.hand, observation.level);
  const candidates: PlayCandidate[] = decomposition.groups.map((group) => ({
    cards: group.cards,
    kind: group.kind,
    length: group.cards.length,
    value: group.value,
    bombTier: group.bombTier,
    wildsUsed: group.wildsUsed,
    mainRank: group.hand.mainRank,
  }));
  return rankLeadChoices(candidates);
}

/** 领出候选的排序：优先低价值孤立小单 / 小对，保留控制牌、逢人配与炸弹 */
export function rankLeadChoices(candidates: readonly PlayCandidate[]): PlayCandidate[] {
  const kindWeight = (candidate: PlayCandidate): number => {
    switch (candidate.kind) {
      case 'single':
        return 0;
      case 'pair':
        return 1;
      case 'straight':
      case 'consecutivePairs':
      case 'steelPlate':
      case 'triple':
        return 2;
      case 'fullHouse':
        return 3;
      default:
        return 9;
    }
  };
  return [...candidates].sort((a, b) => {
    const aControl = a.bombTier > BOMB_TIER.NONE || a.value >= 14 ? 1 : 0;
    const bControl = b.bombTier > BOMB_TIER.NONE || b.value >= 14 ? 1 : 0;
    if (aControl !== bControl) return aControl - bControl;
    if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
    if (a.value !== b.value) return a.value - b.value;
    const kindDiff = kindWeight(a) - kindWeight(b);
    if (kindDiff !== 0) return kindDiff;
    return b.length - a.length;
  });
}

export interface FollowChoices {
  readonly sameKind: PlayCandidate[];
  readonly bombs: PlayCandidate[];
}

/** 跟牌候选：同牌型可压过的牌 + 可压过的炸弹 */
export function collectFollowChoices(observation: AIPlayerObservation): FollowChoices | null {
  const lastPlay = observation.lastPlay;
  if (!lastPlay) return null;
  const profile = profileHand(observation.hand, observation.level);
  if (lastPlay.bombTier > BOMB_TIER.NONE) {
    return {
      sameKind: [],
      bombs: bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb)),
    };
  }
  const sameKind = nonBombCandidatesOfKind(lastPlay.kind, profile).filter(
    (candidate) => candidate.length === lastPlay.length && candidate.value > lastPlay.value,
  );
  const bombs = bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb));
  return { sameKind, bombs };
}

/** 供测试 / 兜底使用的合法候选汇总（不含 Pass） */
export function collectLegalCandidates(observation: AIPlayerObservation): PlayCandidate[] {
  if (!observation.lastPlay) return collectLeadChoices(observation);
  const choices = collectFollowChoices(observation);
  if (!choices) return [];
  const lastPlay = observation.lastPlay;
  const nonBomb = choices.sameKind.filter((candidate) => candidateBeats(candidate, lastPlay));
  const seen = new Set<string>();
  const result: PlayCandidate[] = [];
  for (const candidate of [...nonBomb, ...choices.bombs]) {
    const key = candidateKey(candidate);
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(candidate);
  }
  return result;
}

/** 候选是否破坏了手里已有的炸弹 / 关键结构 */
function structureBreakPenalty(
  candidate: PlayCandidate,
  decomposition: ReturnType<typeof decomposeHand>,
): number {
  const ids = new Set(candidate.cards.map((card) => card.id));
  let breaksBomb = false;
  let breaksStructure = false;
  for (const group of decomposition.groups) {
    const overlap = group.cards.filter((card) => ids.has(card.id)).length;
    if (overlap === 0) continue;
    if (
      overlap === group.cards.length &&
      candidate.cards.length === group.cards.length &&
      candidate.kind === group.kind
    ) {
      continue;
    }
    if (group.isBomb) breaksBomb = true;
    else if (
      group.kind === 'straight' ||
      group.kind === 'consecutivePairs' ||
      group.kind === 'steelPlate' ||
      group.kind === 'fullHouse'
    ) {
      breaksStructure = true;
    }
  }
  if (breaksBomb) return 2;
  if (breaksStructure) return 1;
  return 0;
}

function bombSortKey(a: PlayCandidate, b: PlayCandidate): number {
  if (a.bombTier !== b.bombTier) return a.bombTier - b.bombTier;
  if (a.value !== b.value) return a.value - b.value;
  if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
  return a.length - b.length;
}

function opponentSeats(observation: AIPlayerObservation): Seat[] {
  return SEATS.filter((seat) => seat !== observation.self && seat !== observation.partner);
}

function smallestOpponentRemaining(observation: AIPlayerObservation): number {
  let min = Number.POSITIVE_INFINITY;
  for (const seat of opponentSeats(observation)) {
    const count = observation.handCounts[seat] ?? 0;
    if (count > 0 && count < min) min = count;
  }
  return min === Number.POSITIVE_INFINITY ? 0 : min;
}

/** 当前是否处于“抢关键控制或两手内必胜冲刺”的紧急场合 */
function bombIsUrgent(observation: AIPlayerObservation, candidate: PlayCandidate): boolean {
  if (candidate.cards.length === observation.hand.length) return true;
  const opponentMin = smallestOpponentRemaining(observation);
  if (opponentMin > 0 && opponentMin <= 2) return true;
  const remaining = removeCards(observation.hand, candidate.cards);
  if (remaining.length === 0) return true;
  return decomposeHand(remaining, observation.level).handCount <= 1;
}

// ---------------------------------------------------------------------------
// PIMC 候选选项（含 Pass）与各档位候选池构造
// ---------------------------------------------------------------------------

export interface PimcOption {
  readonly key: string;
  readonly candidate: PlayCandidate | null;
  readonly decision: AIDecision;
  readonly isBomb: boolean;
  /** 候选来源顺序（越小越优先，用于同分时的稳定决策） */
  readonly order: number;
}

class OptionCollector {
  private readonly options: PimcOption[] = [];
  private readonly seen = new Set<string>();
  private readonly limit: number;

  constructor(limit: number) {
    this.limit = limit;
  }

  get size(): number {
    return this.options.length;
  }

  get isFull(): boolean {
    return this.options.length >= this.limit;
  }

  add(candidate: PlayCandidate): void {
    if (this.isFull) return;
    const key = candidateKey(candidate);
    if (this.seen.has(key)) return;
    this.seen.add(key);
    this.options.push({
      key,
      candidate,
      decision: { type: 'play', cards: candidate.cards, kind: candidate.kind },
      isBomb: candidate.bombTier > BOMB_TIER.NONE,
      order: this.options.length,
    });
  }

  addPass(): void {
    if (this.isFull) return;
    if (this.seen.has('pass')) return;
    this.seen.add('pass');
    this.options.push({
      key: 'pass',
      candidate: null,
      decision: { type: 'pass' },
      isBomb: false,
      order: this.options.length,
    });
  }

  toArray(): PimcOption[] {
    return this.options;
  }
}

/**
 * 仅调整候选的“同分优先级顺序”（order），不增删候选：
 * PIMC 评分相同时按更自然的战术顺序打破平局，避免大牌 / 炸弹仅因插入顺序靠前而被误选。
 */
function reorderOptions(
  options: readonly PimcOption[],
  comparator: (a: PimcOption, b: PimcOption) => number,
): PimcOption[] {
  const sorted = [...options].sort((a, b) => {
    const diff = comparator(a, b);
    return diff !== 0 ? diff : a.order - b.order;
  });
  return sorted.map((option, index) => ({ ...option, order: index }));
}

function sortedSameKind(
  candidates: readonly PlayCandidate[],
  danger: boolean,
  decomposition: ReturnType<typeof decomposeHand>,
): PlayCandidate[] {
  const list = [...candidates];
  if (danger) {
    list.sort((a, b) => {
      const pDiff = structureBreakPenalty(a, decomposition) - structureBreakPenalty(b, decomposition);
      if (pDiff !== 0) return pDiff;
      if (b.value !== a.value) return b.value - a.value;
      if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
      return a.length - b.length;
    });
    return list;
  }
  list.sort((a, b) => {
    const pDiff = structureBreakPenalty(a, decomposition) - structureBreakPenalty(b, decomposition);
    if (pDiff !== 0) return pDiff;
    if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
    if (a.value !== b.value) return a.value - b.value;
    return a.length - b.length;
  });
  return list;
}

/** 同分平局时的领出优先顺序：整手走完 > 低价值常规牌 > 大牌/控制牌 > 炸弹 */
function compareLeadOptionPriority(
  a: PimcOption,
  b: PimcOption,
  finishKey: string,
): number {
  if (a.key === finishKey && b.key !== finishKey) return -1;
  if (b.key === finishKey && a.key !== finishKey) return 1;
  const ac = a.candidate;
  const bc = b.candidate;
  if (!ac || !bc) return a.order - b.order;
  const aControl = ac.bombTier > BOMB_TIER.NONE || ac.value >= 14 ? 1 : 0;
  const bControl = bc.bombTier > BOMB_TIER.NONE || bc.value >= 14 ? 1 : 0;
  if (aControl !== bControl) return aControl - bControl;
  if (ac.wildsUsed !== bc.wildsUsed) return ac.wildsUsed - bc.wildsUsed;
  if (ac.value !== bc.value) return ac.value - bc.value;
  const kindDiff = leadKindWeight(ac.kind) - leadKindWeight(bc.kind);
  if (kindDiff !== 0) return kindDiff;
  return bc.length - ac.length;
}

/** 同分平局时的跟牌优先顺序：整手走完 > 结构完整的同牌型 > 非紧急 Pass > 炸弹 */
function compareFollowOptionPriority(
  a: PimcOption,
  b: PimcOption,
  finishKey: string,
  danger5: boolean,
  urgentBomb: boolean,
  decomposition: ReturnType<typeof decomposeHand>,
): number {
  if (a.key === finishKey && b.key !== finishKey) return -1;
  if (b.key === finishKey && a.key !== finishKey) return 1;
  const category = (option: PimcOption): number => {
    if (option.candidate === null) return urgentBomb ? 3 : 2;
    if (option.isBomb) return urgentBomb ? 2 : 3;
    return 1;
  };
  const aCat = category(a);
  const bCat = category(b);
  if (aCat !== bCat) return aCat - bCat;
  if (aCat === 1 && a.candidate && b.candidate) {
    const pDiff =
      structureBreakPenalty(a.candidate, decomposition) -
      structureBreakPenalty(b.candidate, decomposition);
    if (pDiff !== 0) return pDiff;
    if (danger5) {
      if (a.candidate.value !== b.candidate.value) return b.candidate.value - a.candidate.value;
      if (a.candidate.wildsUsed !== b.candidate.wildsUsed) {
        return a.candidate.wildsUsed - b.candidate.wildsUsed;
      }
      return a.candidate.length - b.candidate.length;
    }
    if (a.candidate.wildsUsed !== b.candidate.wildsUsed) {
      return a.candidate.wildsUsed - b.candidate.wildsUsed;
    }
    if (a.candidate.value !== b.candidate.value) return a.candidate.value - b.candidate.value;
    return a.candidate.length - b.candidate.length;
  }
  if (aCat !== 2 && aCat !== 3) return a.order - b.order;
  if (a.candidate && b.candidate) return bombSortKey(a.candidate, b.candidate);
  return a.order - b.order;
}

function smallestSingleCandidate(
  hand: readonly Card[],
  level: Level,
): PlayCandidate | null {
  const wilds = hand.filter((card) => isWildCard(card, level));
  const normal = hand.filter((card) => !isWildCard(card, level));
  const pool = normal.length > 0 ? normal : wilds;
  if (pool.length === 0) return null;
  let best = pool[0];
  let bestValue = effectiveRankValue(best.rank, level);
  for (let index = 1; index < pool.length; index += 1) {
    const value = effectiveRankValue(pool[index].rank, level);
    if (value < bestValue) {
      best = pool[index];
      bestValue = value;
    }
  }
  return {
    cards: [best],
    kind: 'single',
    length: 1,
    value: bestValue,
    bombTier: BOMB_TIER.NONE,
    wildsUsed: isWildCard(best, level) ? 1 : 0,
    mainRank: best.rank,
  };
}

/** 中级档（浅层 PIMC）候选池：前 2~3 个常规代表走法 */
export function buildMediumOptions(observation: AIPlayerObservation): PimcOption[] {
  const collector = new OptionCollector(MEDIUM_PIMC_CONFIG.maxCandidates);
  const level = observation.level;
  const lastPlay = observation.lastPlay;
  const wholeFinish = findWholeHandFinish(observation);
  const finishKey = wholeFinish ? candidateKey(wholeFinish) : '';

  if (!lastPlay) {
    if (wholeFinish) collector.add(wholeFinish);
    const allChoices = collectLeadChoices(observation);
    const nonWildChoices = allChoices.filter(
      (candidate) => !isWildSingleCandidate(candidate, level),
    );
    const simpleChoices = nonWildChoices.filter(
      (candidate) =>
        candidate.kind === 'single' ||
        candidate.kind === 'pair' ||
        candidate.kind === 'triple',
    );
    const choices = simpleChoices.length > 0 ? simpleChoices : nonWildChoices;
    const nonBomb = choices.filter((candidate) => candidate.bombTier === BOMB_TIER.NONE);
    const ordered = nonBomb.length > 0 ? nonBomb : choices;
    for (const choice of ordered) {
      if (collector.isFull) break;
      collector.add(choice);
    }
    if (collector.size === 0) {
      const fallback = smallestSingleCandidate(observation.hand, level);
      if (fallback) collector.add(fallback);
    }
    return reorderOptions(collector.toArray(), (a, b) =>
      compareLeadOptionPriority(a, b, finishKey),
    );
  }

  const decomposition = decomposeHand(observation.hand, level);
  const oppMin = smallestOpponentRemaining(observation);
  const danger5 = oppMin > 0 && oppMin <= 5;
  const danger6 = oppMin > 0 && oppMin <= 6;
  // 留出 1 个候选位给 Pass：跟牌阶段 Pass 始终是合法选项
  const playLimit = MEDIUM_PIMC_CONFIG.maxCandidates - 1;
  let urgentBomb = false;

  if (wholeFinish) collector.add(wholeFinish);
  const choices = collectFollowChoices(observation);
  if (choices) {
    const sameKind = sortedSameKind(choices.sameKind, danger5, decomposition);
    const bombs = [...choices.bombs].sort(bombSortKey);
    urgentBomb =
      bombs.length > 0 &&
      (danger6 || bombs.some((bomb) => bombIsUrgent(observation, bomb)));
    if (sameKind.length > 0) {
      collector.add(sameKind[0]);
      if (collector.size < playLimit) {
        const second = sameKind[1];
        if (second) collector.add(second);
        else if (bombs.length > 0) {
          const bomb = bombs[0];
          const sprint = remainingHandCount(observation.hand, bomb.cards, level) <= 1;
          if (danger6 || sprint) collector.add(bomb);
        }
      }
    } else if (bombs.length > 0) {
      // 无同牌型可跟：让 PIMC 在“炸弹卡死 / Pass 留炸”之间凭胜率选择
      collector.add(bombs[0]);
    }
  }
  collector.addPass();
  return reorderOptions(collector.toArray(), (a, b) =>
    compareFollowOptionPriority(a, b, finishKey, danger5, urgentBomb, decomposition),
  );
}

function candidateOfGroup(group: ReturnType<typeof decomposeHand>['groups'][number]): PlayCandidate {
  return {
    cards: group.cards,
    kind: group.kind,
    length: group.cards.length,
    value: group.value,
    bombTier: group.bombTier,
    wildsUsed: group.wildsUsed,
    mainRank: group.hand.mainRank,
  };
}

function kindLeadOrder(kind: PatternKind): number {
  switch (kind) {
    case 'single':
      return 0;
    case 'pair':
      return 1;
    case 'triple':
    case 'straight':
    case 'consecutivePairs':
    case 'steelPlate':
      return 2;
    case 'fullHouse':
      return 3;
    default:
      return 9;
  }
}

function sortStrategicGroups(groups: readonly PlayCandidate[]): PlayCandidate[] {
  return [...groups].sort((a, b) => {
    if (a.value !== b.value) return a.value - b.value;
    if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
    const kindDiff = kindLeadOrder(a.kind) - kindLeadOrder(b.kind);
    if (kindDiff !== 0) return kindDiff;
    return b.length - a.length;
  });
}

/** 高级档（深层 PIMC）候选池：覆盖多维度战略候选，最多 6 个 */
export function buildExpertOptions(observation: AIPlayerObservation): PimcOption[] {
  const config = EXPERT_PIMC_CONFIG;
  const collector = new OptionCollector(config.maxCandidates);
  const level = observation.level;
  const lastPlay = observation.lastPlay;
  const decomposition = decomposeHand(observation.hand, level);
  const allGroups = decomposition.groups.map(candidateOfGroup);
  const wholeFinish = findWholeHandFinish(observation);
  const finishKey = wholeFinish ? candidateKey(wholeFinish) : '';
  const mediumOptions = buildMediumOptions(observation);
  const mediumPlays = mediumOptions
    .map((option) => option.candidate)
    .filter((candidate): candidate is PlayCandidate => candidate !== null);

  if (!lastPlay) {
    if (wholeFinish) collector.add(wholeFinish);
    if (mediumPlays[0]) collector.add(mediumPlays[0]);
    const nonBombGroups = allGroups.filter(
      (group) =>
        group.bombTier === BOMB_TIER.NONE && !isWildSingleCandidate(group, level),
    );
    const bombGroups = allGroups
      .filter((group) => group.bombTier > BOMB_TIER.NONE)
      .sort(bombSortKey);
    const singles = nonBombGroups
      .filter(
        (group) =>
          group.kind === 'single' &&
          !(group.cards.length === 1 && isWildCard(group.cards[0], level)),
      )
      .sort((a, b) => a.value - b.value);
    const pairs = sortStrategicGroups(nonBombGroups.filter((group) => group.kind === 'pair'));
    const combos = sortStrategicGroups(
      nonBombGroups.filter(
        (group) =>
          group.kind === 'triple' ||
          group.kind === 'fullHouse' ||
          group.kind === 'straight' ||
          group.kind === 'consecutivePairs' ||
          group.kind === 'steelPlate',
      ),
    );

    // 维度 1/2：最小单、大单（不含红心逢人配单张）
    if (singles.length > 0) {
      collector.add(singles[0]);
      const bigSingle = singles[singles.length - 1];
      if (bigSingle) collector.add(bigSingle);
    }
    // 维度 3：对子
    if (pairs.length > 0) collector.add(pairs[0]);
    // 维度 4：组合（顺子 / 钢板 / 连对 / 三带二 / 三张）
    if (combos.length > 0) collector.add(combos[0]);

    // 先补齐不同维度的非炸弹结构牌，再放入炸弹维度（炸弹永远排在候选末尾，
    // 避免开局第一手无意义地把高阶炸弹直接扔掉；紧急冲刺时 PIMC 仍可按胜率选中它）
    const fillLimit = bombGroups.length > 0 ? config.maxCandidates - 1 : config.maxCandidates;
    for (const candidate of mediumPlays.slice(1)) {
      if (collector.size >= fillLimit) break;
      collector.add(candidate);
    }
    for (const group of sortStrategicGroups(nonBombGroups)) {
      if (collector.size >= fillLimit) break;
      collector.add(group);
    }
    if (bombGroups.length > 0) collector.add(bombGroups[0]);

    if (collector.size === 0) {
      const fallback = smallestSingleCandidate(observation.hand, level);
      if (fallback) collector.add(fallback);
    }
    // 仅调整同分平局顺序：低价值结构牌优先，大单 / 炸弹靠后
    return reorderOptions(collector.toArray(), (a, b) =>
      compareLeadOptionPriority(a, b, finishKey),
    );
  }

  // 跟牌：先覆盖同牌型的最小 / 最大代表，再按紧急程度决定 Pass 与炸弹的优先顺序
  const oppMin = smallestOpponentRemaining(observation);
  const danger5 = oppMin > 0 && oppMin <= 5;
  const danger6 = oppMin > 0 && oppMin <= 6;
  if (wholeFinish) collector.add(wholeFinish);

  const choices = collectFollowChoices(observation);
  if (!choices) {
    collector.addPass();
    return reorderOptions(collector.toArray(), (a, b) =>
      compareFollowOptionPriority(a, b, finishKey, danger5, false, decomposition),
    );
  }
  const sameKind = sortedSameKind(choices.sameKind, danger5, decomposition);
  const bombs = [...choices.bombs].sort(bombSortKey);
  const urgentBomb =
    bombs.length > 0 &&
    (danger6 || bombs.some((bomb) => bombIsUrgent(observation, bomb)));
  const nonBombBudget = Math.max(
    0,
    config.maxCandidates - (wholeFinish ? 1 : 0) - 1 - (bombs.length > 0 ? 1 : 0),
  );
  let nonBombAdded = 0;
  const addNonBomb = (candidate: PlayCandidate): void => {
    if (candidate.bombTier > BOMB_TIER.NONE) return;
    if (nonBombAdded >= nonBombBudget) return;
    const before = collector.size;
    collector.add(candidate);
    if (collector.size > before) nonBombAdded += 1;
  };
  // 先纳入中级基线的跟牌代表，再补充同牌型的最小 / 最大 / 结构代表
  for (const candidate of mediumPlays) addNonBomb(candidate);

  const samePicks: PlayCandidate[] = [];
  const addSame = (candidate: PlayCandidate): void => {
    if (samePicks.some((item) => candidateKey(item) === candidateKey(candidate))) return;
    samePicks.push(candidate);
  };
  if (sameKind.length > 0) {
    addSame(sameKind[0]);
    const byValue = [...sameKind].sort(
      (a, b) => a.value - b.value || a.wildsUsed - b.wildsUsed || a.length - b.length,
    );
    addSame(byValue[0]);
    addSame(byValue[byValue.length - 1]);
    for (const candidate of sameKind) {
      if (samePicks.length >= 3) break;
      addSame(candidate);
    }
  }
  for (const candidate of samePicks) addNonBomb(candidate);

  // 炸弹维度保证进入候选池；同分时由 compareFollowOptionPriority 按紧急程度排序
  if (bombs.length > 0) collector.add(bombs[0]);
  collector.addPass();
  if (bombs.length > 1 && !collector.isFull) {
    const strongest = bombs[bombs.length - 1];
    if (strongest && candidateKey(strongest) !== candidateKey(bombs[0])) collector.add(strongest);
  }
  return reorderOptions(collector.toArray(), (a, b) =>
    compareFollowOptionPriority(a, b, finishKey, danger5, urgentBomb, decomposition),
  );
}

/** 按档位构造候选池 */
export function buildPimcOptions(
  observation: AIPlayerObservation,
  tier: PimcTier,
): PimcOption[] {
  return tier === 'medium' ? buildMediumOptions(observation) : buildExpertOptions(observation);
}

// ---------------------------------------------------------------------------
// 轻量推演（Rollout）：共享于中级 / 高级两档
// ---------------------------------------------------------------------------

interface SimState {
  hands: Record<Seat, Card[]>;
  profiles: Partial<Record<Seat, HandProfile>>;
  bombs: Partial<Record<Seat, PlayCandidate[]>>;
  turn: Seat;
  lastPlay: EvaluatedHand | null;
  lastMoveBy: Seat | null;
  passes: number;
}

export interface RolloutOutcome {
  readonly winnerTeam: Team;
  readonly selfRemaining: number;
  readonly oppRemaining: number;
}

export interface RolloutOptions {
  /** 硬截止时间（毫秒时间戳）；超时中止推演并返回 null（由上层丢弃该样本） */
  readonly deadlineMs?: number;
  /** 单次推演最大步数（默认 ROLLOUT_MAX_MOVES = 240） */
  readonly maxMoves?: number;
  /** 可选调试回调：每一步推演动作（仅测试调试用） */
  readonly onStep?: (line: string) => void;
}

interface RolloutChoice {
  readonly cards: Card[];
  readonly hand: EvaluatedHand;
}

function bombTierOfSize(size: number) {
  switch (size) {
    case 4:
      return BOMB_TIER.FOUR;
    case 5:
      return BOMB_TIER.FIVE;
    case 6:
      return BOMB_TIER.SIX;
    case 7:
      return BOMB_TIER.SEVEN;
    default:
      return BOMB_TIER.EIGHT;
  }
}

function quickHand(
  kind: EvaluatedHand['kind'],
  cards: readonly Card[],
  value: number,
  bombTier: EvaluatedHand['bombTier'],
  mainRank: Rank,
): EvaluatedHand {
  return {
    kind,
    cards: [...cards],
    length: cards.length,
    mainRank,
    value,
    bombTier,
    wildAssignments: [],
  };
}

function quickSingle(card: Card, level: Level): EvaluatedHand {
  return quickHand('single', [card], effectiveRankValue(card.rank, level), BOMB_TIER.NONE, card.rank);
}

function quickFromCandidate(candidate: PlayCandidate): EvaluatedHand {
  return quickHand(
    candidate.kind,
    candidate.cards,
    candidate.value,
    candidate.bombTier,
    candidate.mainRank,
  );
}

function getProfile(state: SimState, seat: Seat, level: Level): HandProfile {
  const cached = state.profiles[seat];
  if (cached) return cached;
  const profile = profileHand(state.hands[seat], level);
  state.profiles[seat] = profile;
  return profile;
}

function getBombs(state: SimState, seat: Seat, level: Level): PlayCandidate[] {
  const cached = state.bombs[seat];
  if (cached) return cached;
  const profile = getProfile(state, seat, level);
  const bombs = bombCandidates(profile);
  state.bombs[seat] = bombs;
  return bombs;
}

function nextActiveSeat(state: SimState, from: Seat): Seat {
  let seat = nextSeat(from);
  for (let guard = 0; guard < 4; guard += 1) {
    if (state.hands[seat].length > 0) return seat;
    seat = nextSeat(seat);
  }
  return from;
}

function applyPlayToState(
  state: SimState,
  seat: Seat,
  cards: readonly Card[],
  hand: EvaluatedHand,
): void {
  const list = state.hands[seat];
  for (const card of cards) {
    const index = list.findIndex((item) => item.id === card.id);
    if (index >= 0) list.splice(index, 1);
  }
  state.profiles[seat] = undefined;
  state.bombs[seat] = undefined;
  state.lastPlay = hand;
  state.lastMoveBy = seat;
  state.passes = 0;
  state.turn = nextActiveSeat(state, seat);
}

function applyPassToState(state: SimState, seat: Seat): void {
  state.passes += 1;
  const activeCount = SEATS.filter((item) => state.hands[item].length > 0).length;
  const lastBy = state.lastMoveBy;
  if (lastBy === null) {
    state.turn = nextActiveSeat(state, seat);
    return;
  }
  const winnerFinished = state.hands[lastBy].length === 0;
  const passesNeeded = winnerFinished ? activeCount : activeCount - 1;
  if (state.passes >= passesNeeded) {
    let leader: Seat;
    if (winnerFinished) {
      const partner = partnerOf(lastBy);
      leader = state.hands[partner].length > 0 ? partner : nextActiveSeat(state, lastBy);
    } else {
      leader = lastBy;
    }
    state.lastPlay = null;
    state.lastMoveBy = null;
    state.passes = 0;
    state.turn = leader;
  } else {
    state.turn = nextActiveSeat(state, seat);
  }
}

/** 仅统计两名真实对手（非自己、非对家）的剩余手牌数之和 */
export function remainingOfOpponents(
  hands: Readonly<Record<Seat, readonly Card[]>>,
  self: Seat,
): number {
  const partner = partnerOf(self);
  let total = 0;
  for (const seat of SEATS) {
    if (seat === self || seat === partner) continue;
    total += hands[seat].length;
  }
  return total;
}

/** 推演 240 步超时未分胜负时的判定：己方剩牌多则判敌方获胜 */
export function decideRolloutTimeoutWinner(
  selfTeamRemaining: number,
  opponentTeamRemaining: number,
  selfTeam: Team,
): Team {
  if (selfTeamRemaining > opponentTeamRemaining) {
    return selfTeam === 'northSouth' ? 'eastWest' : 'northSouth';
  }
  return selfTeam;
}

// ---------------------------------------------------------------------------
// 推演内部领出：遵循 HandDecomposer 基本牌型结构
//   - 三张整组按三张出，绝不拆成对子；
//   - 红心逢人配保留为控制牌，绝不当普通单张 15 乱出；
//   - 有普通结构牌可领时，绝不把高阶炸弹当开局第一手直接扔掉。
// ---------------------------------------------------------------------------

interface LeadStructureOption {
  readonly cards: Card[];
  readonly kind: PatternKind;
  readonly value: number;
  readonly mainRank: Rank;
  readonly bombTier: BombTierValue;
  readonly isBomb: boolean;
  readonly kindWeight: number;
}

function seqRankOf(value: number): NormalRank {
  if (value === 1 || value === 14) return 'A';
  return NORMAL_RANKS[value - 2];
}

function leadKindWeight(kind: PatternKind): number {
  switch (kind) {
    case 'single':
      return 0;
    case 'pair':
      return 1;
    case 'triple':
    case 'straight':
    case 'consecutivePairs':
    case 'steelPlate':
      return 2;
    case 'fullHouse':
      return 3;
    default:
      return 9;
  }
}

function toRolloutChoice(option: LeadStructureOption): RolloutChoice {
  return {
    cards: option.cards,
    hand: quickHand(option.kind, option.cards, option.value, option.bombTier, option.mainRank),
  };
}

function takeFromWorking(
  working: Map<NormalRank, Card[]>,
  rank: NormalRank,
  count: number,
): Card[] {
  const list = working.get(rank);
  if (!list || list.length < count) return [];
  const picked = list.splice(0, count);
  if (list.length === 0) working.delete(rank);
  return picked;
}

function countFromWorking(working: Map<NormalRank, Card[]>, rank: NormalRank): number {
  return working.get(rank)?.length ?? 0;
}

function extractNaturalStraightFlushLead(
  working: Map<NormalRank, Card[]>,
  bombs: LeadStructureOption[],
): void {
  let found = true;
  while (found) {
    found = false;
    for (const suit of SUITS) {
      for (let start = 10; start >= 1; start -= 1) {
        const chosen: Card[] = [];
        let complete = true;
        for (let value = start; value < start + 5; value += 1) {
          const rank = seqRankOf(value);
          const card = (working.get(rank) ?? []).find((item) => item.suit === suit);
          if (!card) {
            complete = false;
            break;
          }
          chosen.push(card);
        }
        if (!complete) continue;
        for (const card of chosen) {
          const rank = card.rank as NormalRank;
          const list = working.get(rank) ?? [];
          const index = list.findIndex((item) => item.id === card.id);
          if (index >= 0) list.splice(index, 1);
          if (list.length === 0) working.delete(rank);
        }
        const end = start + 4;
        bombs.push({
          cards: chosen,
          kind: 'straightFlush',
          value: end,
          mainRank: seqRankOf(end),
          bombTier: BOMB_TIER.STRAIGHT_FLUSH,
          isBomb: true,
          kindWeight: 9,
        });
        found = true;
        break;
      }
      if (found) break;
    }
  }
}

function extractNaturalSequenceLead(
  working: Map<NormalRank, Card[]>,
  kind: 'steelPlate' | 'consecutivePairs' | 'straight',
  options: LeadStructureOption[],
): boolean {
  if (kind === 'steelPlate') {
    for (let start = 1; start <= 13; start += 1) {
      const r1 = seqRankOf(start);
      const r2 = seqRankOf(start + 1);
      if (r1 === r2) continue;
      if (countFromWorking(working, r1) < 3 || countFromWorking(working, r2) < 3) continue;
      const cards = [...takeFromWorking(working, r1, 3), ...takeFromWorking(working, r2, 3)];
      options.push({
        cards,
        kind: 'steelPlate',
        value: start + 1,
        mainRank: r2,
        bombTier: BOMB_TIER.NONE,
        isBomb: false,
        kindWeight: leadKindWeight('steelPlate'),
      });
      return true;
    }
    return false;
  }
  if (kind === 'consecutivePairs') {
    for (let start = 1; start <= 12; start += 1) {
      const ranks = [seqRankOf(start), seqRankOf(start + 1), seqRankOf(start + 2)];
      if (new Set(ranks).size !== ranks.length) continue;
      if (ranks.some((rank) => countFromWorking(working, rank) < 2)) continue;
      const cards = ranks.flatMap((rank) => takeFromWorking(working, rank, 2));
      options.push({
        cards,
        kind: 'consecutivePairs',
        value: start + 2,
        mainRank: ranks[2],
        bombTier: BOMB_TIER.NONE,
        isBomb: false,
        kindWeight: leadKindWeight('consecutivePairs'),
      });
      return true;
    }
    return false;
  }
  for (let start = 1; start <= 10; start += 1) {
    const ranks = [0, 1, 2, 3, 4].map((offset) => seqRankOf(start + offset));
    if (new Set(ranks).size !== ranks.length) continue;
    if (ranks.some((rank) => countFromWorking(working, rank) < 1)) continue;
    const cards = ranks.flatMap((rank) => takeFromWorking(working, rank, 1));
    options.push({
      cards,
      kind: 'straight',
      value: start + 4,
      mainRank: ranks[4],
      bombTier: BOMB_TIER.NONE,
      isBomb: false,
      kindWeight: leadKindWeight('straight'),
    });
    return true;
  }
  return false;
}

interface WildLeadSequencePlan {
  readonly kind: 'steelPlate' | 'consecutivePairs' | 'straight';
  readonly start: number;
  readonly missing: number;
  readonly picks: readonly { readonly rank: NormalRank; readonly count: number }[];
}

function findWildSequenceLeadPlan(
  working: Map<NormalRank, Card[]>,
  kind: 'steelPlate' | 'consecutivePairs' | 'straight',
  wildCount: number,
): WildLeadSequencePlan | null {
  const windowLength = kind === 'straight' ? 5 : kind === 'consecutivePairs' ? 3 : 2;
  const copies = kind === 'straight' ? 1 : kind === 'consecutivePairs' ? 2 : 3;
  const minNaturals = kind === 'straight' ? 3 : 4;
  const maxStart = 15 - windowLength;
  let best: WildLeadSequencePlan | null = null;
  for (let start = 1; start <= maxStart; start += 1) {
    const picks: { rank: NormalRank; count: number }[] = [];
    let missing = 0;
    let naturals = 0;
    for (let value = start; value < start + windowLength; value += 1) {
      const rank = seqRankOf(value);
      const have = Math.min(copies, countFromWorking(working, rank));
      missing += copies - have;
      naturals += have;
      if (have > 0) picks.push({ rank, count: have });
    }
    if (missing <= 0 || missing > wildCount) continue;
    if (naturals < minNaturals) continue;
    if (kind === 'straight') {
      // 自然牌全部同花色 + 逢人配会构成同花顺，交由炸弹逻辑处理
      const suits = picks.map((pick) => working.get(pick.rank)?.[0]?.suit ?? null);
      if (suits.length > 0 && suits.every((suit) => suit !== null && suit === suits[0])) continue;
    }
    if (!best || missing < best.missing) best = { kind, start, missing, picks };
  }
  return best;
}

function exhaustWildSequencesLead(
  working: Map<NormalRank, Card[]>,
  wildPool: Card[],
  options: LeadStructureOption[],
): void {
  const order: Array<'steelPlate' | 'consecutivePairs' | 'straight'> = [
    'steelPlate',
    'consecutivePairs',
    'straight',
  ];
  while (wildPool.length > 0) {
    let plan: WildLeadSequencePlan | null = null;
    for (const kind of order) {
      const candidate = findWildSequenceLeadPlan(working, kind, wildPool.length);
      if (!candidate) continue;
      if (!plan || candidate.missing < plan.missing) plan = candidate;
    }
    if (!plan) break;
    const cards: Card[] = [];
    for (const pick of plan.picks) cards.push(...takeFromWorking(working, pick.rank, pick.count));
    for (let index = 0; index < plan.missing; index += 1) {
      const wild = wildPool.shift();
      if (wild) cards.push(wild);
    }
    const endValue =
      plan.start + (plan.kind === 'straight' ? 4 : plan.kind === 'consecutivePairs' ? 2 : 1);
    options.push({
      cards,
      kind: plan.kind,
      value: endValue,
      mainRank: seqRankOf(endValue),
      bombTier: BOMB_TIER.NONE,
      isBomb: false,
      kindWeight: leadKindWeight(plan.kind),
    });
  }
}

/**
 * 推演内部领出策略：返回最符合 HandDecomposer 基本结构的领出牌组。
 * 只使用传入手牌与级数，不读取任何隐藏信息。
 */
export function pickRolloutLead(
  hand: readonly Card[],
  level: Level,
  opponentMin = 0,
): RolloutChoice {
  const profile = profileHand(hand, level);
  const wilds = [...profile.wilds];
  const working = new Map<NormalRank, Card[]>();
  for (const [rank, list] of profile.byRank) working.set(rank, [...list]);
  const smallJokers = [...profile.smallJokers];
  const bigJokers = [...profile.bigJokers];

  const bombOptions: LeadStructureOption[] = [];

  // 1. 天王炸优先识别
  if (smallJokers.length >= 2 && bigJokers.length >= 2) {
    const cards = [...smallJokers.splice(0, 2), ...bigJokers.splice(0, 2)];
    bombOptions.push({
      cards,
      kind: 'jokerBomb',
      value: BIG_JOKER_VALUE,
      mainRank: 'bigJoker',
      bombTier: BOMB_TIER.JOKER,
      isBomb: true,
      kindWeight: 9,
    });
  }
  // 2. 纯自然同花顺（与 HandDecomposer 默认的“同花顺优先”一致）
  extractNaturalStraightFlushLead(working, bombOptions);
  // 3. 自然同点数炸弹（4 张及以上整组保留，绝不拆散）
  for (const rank of NORMAL_RANKS) {
    const list = working.get(rank);
    if (!list || list.length < 4) continue;
    const cards = list.splice(0, list.length);
    working.delete(rank);
    bombOptions.push({
      cards,
      kind: 'bomb',
      value: effectiveRankValue(rank, level),
      mainRank: rank,
      bombTier: bombTierOfSize(cards.length),
      isBomb: true,
      kindWeight: 9,
    });
  }

  // 4. 基本结构牌：钢板 → 三连对 → 顺子（循环提取直到不能成组）
  const structureOptions: LeadStructureOption[] = [];
  const sequenceOrder: Array<'steelPlate' | 'consecutivePairs' | 'straight'> = [
    'steelPlate',
    'consecutivePairs',
    'straight',
  ];
  let sequenceFound = true;
  while (sequenceFound) {
    sequenceFound = false;
    for (const kind of sequenceOrder) {
      if (extractNaturalSequenceLead(working, kind, structureOptions)) {
        sequenceFound = true;
        break;
      }
    }
  }
  // 逢人配补顺子 / 连对 / 钢板（与 HandDecomposer 一致，避免把逢人配当普通单张浪费）
  if (wilds.length > 0) exhaustWildSequencesLead(working, wilds, structureOptions);

  // 5. 剩余牌按点数整组：三张按三张出（绝不拆成对子），对子、单张依次保留
  for (const rank of NORMAL_RANKS) {
    const list = working.get(rank);
    if (!list || list.length === 0) continue;
    const cards = list.splice(0, list.length);
    const value = effectiveRankValue(rank, level);
    if (cards.length >= 4) {
      bombOptions.push({
        cards,
        kind: 'bomb',
        value,
        mainRank: rank,
        bombTier: bombTierOfSize(cards.length),
        isBomb: true,
        kindWeight: 9,
      });
    } else if (cards.length === 3) {
      if (wilds.length > 0) {
        // 三张 + 逢人配升级成炸弹（减少手数、保留控制力）
        const bombCards = [...cards, ...wilds.splice(0, 1)];
        bombOptions.push({
          cards: bombCards,
          kind: 'bomb',
          value,
          mainRank: rank,
          bombTier: bombTierOfSize(bombCards.length),
          isBomb: true,
          kindWeight: 9,
        });
      } else {
        structureOptions.push({
          cards,
          kind: 'triple',
          value,
          mainRank: rank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('triple'),
        });
      }
    } else if (cards.length === 2) {
      if (wilds.length > 0 && value >= 11) {
        const tripleCards = [...cards, ...wilds.splice(0, 1)];
        structureOptions.push({
          cards: tripleCards,
          kind: 'triple',
          value,
          mainRank: rank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('triple'),
        });
      } else {
        structureOptions.push({
          cards,
          kind: 'pair',
          value,
          mainRank: rank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('pair'),
        });
      }
    } else {
      if (wilds.length > 0 && value >= 11) {
        const pairCards = [...cards, ...wilds.splice(0, 1)];
        structureOptions.push({
          cards: pairCards,
          kind: 'pair',
          value,
          mainRank: rank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('pair'),
        });
      } else {
        structureOptions.push({
          cards,
          kind: 'single',
          value,
          mainRank: rank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('single'),
        });
      }
    }
  }

  // 三张 + 普通对子合并成三带二（减少手数；王对子保持独立）
  let mergedFullHouse = true;
  while (mergedFullHouse) {
    mergedFullHouse = false;
    outer: for (let i = 0; i < structureOptions.length; i += 1) {
      const triple = structureOptions[i];
      if (triple.kind !== 'triple') continue;
      for (let j = structureOptions.length - 1; j >= 0; j -= 1) {
        if (j === i) continue;
        const pair = structureOptions[j];
        if (pair.kind !== 'pair') continue;
        if (pair.mainRank === triple.mainRank) continue;
        if (pair.mainRank === 'smallJoker' || pair.mainRank === 'bigJoker') continue;
        const cards = [...triple.cards, ...pair.cards];
        structureOptions[i] = {
          cards,
          kind: 'fullHouse',
          value: triple.value,
          mainRank: triple.mainRank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('fullHouse'),
        };
        structureOptions.splice(j, 1);
        mergedFullHouse = true;
        break outer;
      }
    }
  }

  const pushJokers = (list: Card[], rank: Rank, value: number): void => {
    if (list.length >= 2) {
      structureOptions.push({
        cards: list.slice(0, 2),
        kind: 'pair',
        value,
        mainRank: rank,
        bombTier: BOMB_TIER.NONE,
        isBomb: false,
        kindWeight: leadKindWeight('pair'),
      });
      if (list.length % 2 === 1) {
        structureOptions.push({
          cards: [list[list.length - 1]],
          kind: 'single',
          value,
          mainRank: rank,
          bombTier: BOMB_TIER.NONE,
          isBomb: false,
          kindWeight: leadKindWeight('single'),
        });
      }
    } else if (list.length === 1) {
      structureOptions.push({
        cards: [list[0]],
        kind: 'single',
        value,
        mainRank: rank,
        bombTier: BOMB_TIER.NONE,
        isBomb: false,
        kindWeight: leadKindWeight('single'),
      });
    }
  };
  pushJokers(smallJokers, 'smallJoker', SMALL_JOKER_VALUE);
  pushJokers(bigJokers, 'bigJoker', BIG_JOKER_VALUE);

  // 6. 有普通结构牌可领时优先领普通结构牌，避免开局直接甩炸弹
  if (structureOptions.length > 0) {
    const opponentNearOut = opponentMin > 0 && opponentMin <= 2;
    const nonSingles = structureOptions.filter((option) => option.kind !== 'single');
    if (opponentNearOut && nonSingles.length > 0) {
      // 对手报单 / 少牌时优先领对子 / 组合，避免把低单送给对手压牌
      nonSingles.sort((a, b) => {
        const aControl = a.value >= 14 ? 1 : 0;
        const bControl = b.value >= 14 ? 1 : 0;
        if (aControl !== bControl) return aControl - bControl;
        if (a.value !== b.value) return a.value - b.value;
        if (a.kindWeight !== b.kindWeight) return a.kindWeight - b.kindWeight;
        return b.cards.length - a.cards.length;
      });
      return toRolloutChoice(nonSingles[0]);
    }
    if (opponentNearOut && nonSingles.length === 0) {
      // 只剩单张时用最大单张卡死，避免把低单送给对手直接走完
      structureOptions.sort((a, b) => b.value - a.value);
      return toRolloutChoice(structureOptions[0]);
    }
    structureOptions.sort((a, b) => {
      const aControl = a.value >= 14 ? 1 : 0;
      const bControl = b.value >= 14 ? 1 : 0;
      if (aControl !== bControl) return aControl - bControl;
      if (a.value !== b.value) return a.value - b.value;
      if (a.kindWeight !== b.kindWeight) return a.kindWeight - b.kindWeight;
      return b.cards.length - a.cards.length;
    });
    return toRolloutChoice(structureOptions[0]);
  }

  // 7. 只剩逢人配与炸弹：两张逢人配可作一对（绝非普通单张 15）；否则才动最小炸弹
  if (wilds.length >= 2) {
    const pairCards = [wilds[0], wilds[1]];
    return {
      cards: pairCards,
      hand: quickHand(
        'pair',
        pairCards,
        effectiveRankValue(level, level),
        BOMB_TIER.NONE,
        level,
      ),
    };
  }
  if (bombOptions.length > 0) {
    bombOptions.sort((a, b) => {
      if (a.bombTier !== b.bombTier) return a.bombTier - b.bombTier;
      if (a.value !== b.value) return a.value - b.value;
      return a.cards.length - b.cards.length;
    });
    return toRolloutChoice(bombOptions[0]);
  }
  const wild = wilds[0] ?? hand[0];
  return { cards: [wild], hand: quickSingle(wild, level) };
}

/** 推演内部跟牌：不压队友、最小消耗、必要时才动炸弹 */
function pickRolloutFollow(state: SimState, seat: Seat, level: Level): RolloutChoice | null {
  const lastPlay = state.lastPlay;
  if (!lastPlay) return null;
  const profile = getProfile(state, seat, level);
  const partner = partnerOf(seat);

  // 队友出牌：原则上 Pass 让路；只有自己整手牌能一次走完才出手
  if (state.lastMoveBy === partner) {
    if (profile.hand.length <= 8) {
      const interpretations = evaluateAll(profile.hand, level);
      const winner = interpretations.find((item) => canBeat(item, lastPlay));
      if (winner) return { cards: [...profile.hand], hand: winner };
    }
    return null;
  }

  let danger5 = false;
  let danger6 = false;
  for (const other of SEATS) {
    if (other === seat || other === partner) continue;
    const count = state.hands[other].length;
    if (count > 0 && count <= 5) danger5 = true;
    if (count > 0 && count <= 6) danger6 = true;
  }

  if (lastPlay.bombTier > BOMB_TIER.NONE) {
    const bombs = getBombs(state, seat, level).filter((bomb) => bombBeats(lastPlay, bomb));
    if (bombs.length === 0) return null;
    bombs.sort(bombSortKey);
    const pick = bombs[0];
    const remaining = profile.hand.length - pick.cards.length;
    if (danger6 || remaining <= 1) {
      return { cards: [...pick.cards], hand: quickFromCandidate(pick) };
    }
    return null;
  }

  const wantHigh = danger5;

  if (lastPlay.kind === 'single') {
    // 优先用孤立单张跟牌，尽量不拆对子 / 三张，绝不拆炸弹；逢人配不当普通单张乱出
    let best: Card | null = null;
    let bestValue = 0;
    let bestPenalty = 9;
    for (const [rank, group] of profile.byRank) {
      if (group.length >= 4) continue; // 炸弹不拆，交由炸弹逻辑处理
      const value = effectiveRankValue(rank, level);
      if (value <= lastPlay.value) continue;
      const penalty = group.length === 1 ? 0 : group.length === 2 ? 1 : 2;
      const better = wantHigh
        ? !best ||
          value > bestValue ||
          (value === bestValue && penalty < bestPenalty)
        : !best ||
          penalty < bestPenalty ||
          (penalty === bestPenalty && value < bestValue);
      if (better) {
        best = group[0];
        bestValue = value;
        bestPenalty = penalty;
      }
    }
    if (best) return { cards: [best], hand: quickSingle(best, level) };
    if (profile.hand.length === 1 && isWildCard(profile.hand[0], level)) {
      const card = profile.hand[0];
      return { cards: [card], hand: quickSingle(card, level) };
    }
  }

  if (lastPlay.kind === 'pair') {
    let bestCards: Card[] | null = null;
    let bestValue = 0;
    let bestWilds = 1;
    let bestMainRank: Rank = '2';
    const consider = (cards: Card[], value: number, wildsUsed: number, mainRank: Rank): void => {
      if (value <= lastPlay.value) return;
      const better = !bestCards
        ? true
        : wantHigh
          ? value > bestValue || (value === bestValue && wildsUsed < bestWilds)
          : wildsUsed < bestWilds || (wildsUsed === bestWilds && value < bestValue);
      if (better) {
        bestCards = cards;
        bestValue = value;
        bestWilds = wildsUsed;
        bestMainRank = mainRank;
      }
    };
    for (const [rank, group] of profile.byRank) {
      // 恰好两张的同点数才作为对子；三张整组不拆、炸弹不拆
      if (group.length !== 2) continue;
      consider(group.slice(0, 2), effectiveRankValue(rank, level), 0, rank);
    }
    if (profile.wilds.length >= 1) {
      for (const [rank, group] of profile.byRank) {
        if (group.length !== 1) continue;
        consider([group[0], profile.wilds[0]], effectiveRankValue(rank, level), 1, rank);
      }
    }
    if (profile.wilds.length >= 2) {
      const value = effectiveRankValue(level, level);
      consider(profile.wilds.slice(0, 2), value, 2, level);
    }
    if (bestCards) {
      return {
        cards: bestCards,
        hand: quickHand('pair', bestCards, bestValue, BOMB_TIER.NONE, bestMainRank),
      };
    }
  }

  if (lastPlay.kind === 'triple') {
    let bestCards: Card[] | null = null;
    let bestValue = 0;
    let bestWilds = 1;
    let bestMainRank: Rank = '2';
    const consider = (cards: Card[], value: number, wildsUsed: number, mainRank: Rank): void => {
      if (value <= lastPlay.value) return;
      const better = !bestCards
        ? true
        : wantHigh
          ? value > bestValue || (value === bestValue && wildsUsed < bestWilds)
          : wildsUsed < bestWilds || (wildsUsed === bestWilds && value < bestValue);
      if (better) {
        bestCards = cards;
        bestValue = value;
        bestWilds = wildsUsed;
        bestMainRank = mainRank;
      }
    };
    for (const [rank, group] of profile.byRank) {
      if (group.length !== 3) continue; // 三张整组；炸弹不拆
      consider(group.slice(0, 3), effectiveRankValue(rank, level), 0, rank);
    }
    if (profile.wilds.length >= 1) {
      for (const [rank, group] of profile.byRank) {
        if (group.length !== 2) continue;
        consider(
          [group[0], group[1], profile.wilds[0]],
          effectiveRankValue(rank, level),
          1,
          rank,
        );
      }
    }
    if (bestCards) {
      return {
        cards: bestCards,
        hand: quickHand('triple', bestCards, bestValue, BOMB_TIER.NONE, bestMainRank),
      };
    }
  }

  if (lastPlay.kind === 'fullHouse') {
    const triples: Array<{ rank: NormalRank; cards: Card[]; value: number }> = [];
    const pairs: Array<{ rank: NormalRank; cards: Card[]; value: number }> = [];
    for (const [rank, group] of profile.byRank) {
      if (group.length === 3) {
        triples.push({ rank, cards: group.slice(0, 3), value: effectiveRankValue(rank, level) });
      } else if (group.length === 2) {
        pairs.push({ rank, cards: group.slice(0, 2), value: effectiveRankValue(rank, level) });
      }
    }
    const validTriples = triples.filter((item) => item.value > lastPlay.value);
    if (validTriples.length > 0 && pairs.length > 0) {
      validTriples.sort((a, b) => (wantHigh ? b.value - a.value : a.value - b.value));
      pairs.sort((a, b) => a.value - b.value);
      const triple = validTriples[0];
      const pair = pairs.find((item) => item.rank !== triple.rank);
      if (pair) {
        const cards = [...triple.cards, ...pair.cards];
        return {
          cards,
          hand: quickHand('fullHouse', cards, triple.value, BOMB_TIER.NONE, triple.rank),
        };
      }
    }
  }

  if (
    lastPlay.kind === 'straight' ||
    lastPlay.kind === 'consecutivePairs' ||
    lastPlay.kind === 'steelPlate'
  ) {
    const generated = nonBombCandidatesOfKind(lastPlay.kind, profile).filter(
      (candidate) =>
        candidate.kind === lastPlay.kind &&
        candidate.length === lastPlay.length &&
        candidate.bombTier === BOMB_TIER.NONE &&
        candidate.value > lastPlay.value,
    );
    if (generated.length > 0) {
      generated.sort((a, b) => {
        if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
        return wantHigh ? b.value - a.value : a.value - b.value;
      });
      const pick = generated[0];
      return { cards: [...pick.cards], hand: quickFromCandidate(pick) };
    }
  }

  const bombs = getBombs(state, seat, level).filter((bomb) => bombBeats(lastPlay, bomb));
  if (bombs.length > 0) {
    bombs.sort(bombSortKey);
    const pick = bombs[0];
    const remaining = profile.hand.length - pick.cards.length;
    if (danger6 || remaining <= 1) {
      return { cards: [...pick.cards], hand: quickFromCandidate(pick) };
    }
  }
  return null;
}

export function simulateFromCandidate(
  observation: AIPlayerObservation,
  sample: Readonly<Record<Seat, readonly Card[]>>,
  candidate: PlayCandidate | null,
  level: Level = observation.level,
  options: RolloutOptions = {},
): RolloutOutcome | null {
  const self = observation.self;
  const hands: Record<Seat, Card[]> = {
    north: [...sample.north],
    east: [...sample.east],
    south: [...sample.south],
    west: [...sample.west],
  };
  hands[self] = [...observation.hand];

  const state: SimState = {
    hands,
    profiles: {},
    bombs: {},
    turn: self,
    lastPlay: observation.lastPlay,
    lastMoveBy: observation.lastMoveBy,
    // 严格继承当前真实牌局的连续 Pass 次数，绝不固定清零
    passes: Math.max(0, observation.consecutivePasses),
  };

  if (candidate === null) {
    if (observation.lastPlay === null) return null;
    applyPassToState(state, self);
  } else {
    applyPlayToState(state, self, candidate.cards, quickFromCandidate(candidate));
    if (state.hands[self].length === 0) {
      return {
        winnerTeam: teamOf(self),
        selfRemaining: 0,
        oppRemaining: remainingOfOpponents(state.hands, self),
      };
    }
  }

  const maxMoves = options.maxMoves ?? ROLLOUT_MAX_MOVES;
  const deadlineMs = options.deadlineMs;
  let moves = 0;
  while (moves < maxMoves) {
    if (deadlineMs !== undefined && (moves & 7) === 0 && nowMs() >= deadlineMs) {
      return null;
    }
    moves += 1;
    const turn = state.turn;
    if (state.hands[turn].length === 0) {
      state.turn = nextActiveSeat(state, turn);
      continue;
    }
    if (state.lastPlay === null) {
      let opponentMin = Number.POSITIVE_INFINITY;
      const partner = partnerOf(turn);
      for (const other of SEATS) {
        if (other === turn || other === partner) continue;
        const count = state.hands[other].length;
        if (count > 0 && count < opponentMin) opponentMin = count;
      }
      const choice = pickRolloutLead(
        state.hands[turn],
        level,
        Number.isFinite(opponentMin) ? opponentMin : 0,
      );
      if (options.onStep) {
        options.onStep(`#${moves} ${turn} LEAD ${choice.hand.kind} ${choice.hand.value} [${choice.cards.map((c) => c.rank).join(',')}] left ${state.hands[turn].length - choice.cards.length}`);
      }
      applyPlayToState(state, turn, choice.cards, choice.hand);
    } else {
      const choice = pickRolloutFollow(state, turn, level);
      if (choice) {
        if (options.onStep) {
          options.onStep(`#${moves} ${turn} FOLLOW ${choice.hand.kind} ${choice.hand.value} [${choice.cards.map((c) => c.rank).join(',')}] left ${state.hands[turn].length - choice.cards.length}`);
        }
        applyPlayToState(state, turn, choice.cards, choice.hand);
      } else {
        if (options.onStep) {
          options.onStep(`#${moves} ${turn} PASS (last ${state.lastPlay.kind} ${state.lastPlay.value} by ${state.lastMoveBy})`);
        }
        applyPassToState(state, turn);
      }
    }
    if (state.hands[turn].length === 0) {
      return {
        winnerTeam: teamOf(turn),
        selfRemaining: state.hands[self].length,
        oppRemaining: remainingOfOpponents(state.hands, self),
      };
    }
  }

  // 240 步超时未分胜负：己方剩牌多于敌方则判敌方队伍获胜
  const selfTeam = teamOf(self);
  let selfTeamRemaining = 0;
  let oppTeamRemaining = 0;
  for (const seat of SEATS) {
    if (teamOf(seat) === selfTeam) selfTeamRemaining += state.hands[seat].length;
    else oppTeamRemaining += state.hands[seat].length;
  }
  return {
    winnerTeam: decideRolloutTimeoutWinner(selfTeamRemaining, oppTeamRemaining, selfTeam),
    selfRemaining: state.hands[self].length,
    oppRemaining: remainingOfOpponents(state.hands, self),
  };
}

/** 推演收益：胜率为主，同时体现净收益（自己剩牌越少、对手剩牌越多越好） */
export function rolloutPayoff(observation: AIPlayerObservation, outcome: RolloutOutcome): number {
  const win = outcome.winnerTeam === teamOf(observation.self);
  return (win ? 10000 : 0) - 10 * outcome.selfRemaining + outcome.oppRemaining;
}

// ---------------------------------------------------------------------------
// PIMC 搜索引擎：采样世界 → 逐候选推演 → 胜率与净收益选优
// ---------------------------------------------------------------------------

interface CandidateStat {
  count: number;
  wins: number;
  totalPayoff: number;
}

function resolveConfig(base: PimcSearchConfig, options: PimcRuntimeOptions): PimcSearchConfig {
  const hardCap = Math.max(
    1,
    Math.min(PIMC_HARD_CAP_MS, Math.floor(options.hardCapMs ?? base.hardCapMs)),
  );
  const samples = Math.max(1, Math.floor(options.samples ?? base.samples));
  const timeBudget = Math.max(
    1,
    Math.min(hardCap, Math.floor(options.timeBudgetMs ?? base.timeBudgetMs)),
  );
  return {
    ...base,
    samples,
    timeBudgetMs: timeBudget,
    hardCapMs: hardCap,
    usePassInference: options.usePassInference ?? base.usePassInference,
  };
}

function optionScore(stat: CandidateStat): { winRate: number; avgPayoff: number } {
  if (stat.count === 0) {
    return { winRate: Number.NEGATIVE_INFINITY, avgPayoff: Number.NEGATIVE_INFINITY };
  }
  return {
    winRate: stat.wins / stat.count,
    avgPayoff: stat.totalPayoff / stat.count,
  };
}



function pruneCandidates(
  active: readonly number[],
  stats: readonly CandidateStat[],
  keep: number,
): number[] {
  if (active.length <= keep) return [...active];
  const sorted = [...active].sort((a, b) => {
    const sa = optionScore(stats[a]);
    const sb = optionScore(stats[b]);
    if (sb.winRate !== sa.winRate) return sb.winRate - sa.winRate;
    if (sb.avgPayoff !== sa.avgPayoff) return sb.avgPayoff - sa.avgPayoff;
    return a - b;
  });
  return sorted.slice(0, keep).sort((a, b) => a - b);
}

/**
 * 共享 PIMC 决策入口：
 * - 只负责“选走法”，不做任何跨级退回或经验短路的硬编码特例；
 * - 仅当场上只有唯一候选动作、或队友出牌且自己无法一手走完时直接返回。
 */
export function runPimcDecision(
  observation: AIPlayerObservation,
  baseConfig: PimcSearchConfig,
  options: PimcRuntimeOptions = {},
): AIDecision {
  if (observation.hand.length === 0) return { type: 'pass' };
  // 单步计时从候选构造与采样前开始，确保候选构造 + 采样 + 推演总耗时受硬上限约束
  const startMs = nowMs();

  // 例外 1：队友出牌且自己无法一手走完 → 默契 Pass，不做无谓推演
  if (observation.lastPlay && observation.lastMoveBy === observation.partner) {
    const finish = findWholeHandFinish(observation);
    if (!finish) return { type: 'pass' };
  }

  const pimcOptions = buildPimcOptions(observation, baseConfig.tier);
  if (pimcOptions.length === 0) {
    if (observation.lastPlay) return { type: 'pass' };
    const fallback = smallestSingleCandidate(observation.hand, observation.level);
    return fallback
      ? { type: 'play', cards: fallback.cards, kind: fallback.kind }
      : { type: 'pass' };
  }
  // 例外 2：场上只有唯一合法动作（无需选择）
  if (pimcOptions.length === 1) return pimcOptions[0].decision;

  const config = resolveConfig(baseConfig, options);
  const rng = options.rng ?? mulberry32(observationSeed(observation));
  const pool = computeUnknownPool(observation);
  const constraints = config.usePassInference ? buildPassConstraints(observation) : {};
  const samples: Array<Record<Seat, Card[]>> = [];
  for (let index = 0; index < config.samples; index += 1) {
    const sample = sampleHandsWithConstraints(observation, pool, rng, constraints);
    if (!sample) break;
    samples.push(sample);
  }
  if (samples.length === 0) return pimcOptions[0].decision;

  const budgetMs = Math.min(config.timeBudgetMs, config.hardCapMs);
  const deadlineMs = startMs + budgetMs;
  // 推演内部截止线略早于硬上限，确保单步耗时绝不突破硬上限
  const rolloutDeadlineMs = startMs + Math.min(budgetMs, Math.max(1, config.hardCapMs - 2));

  const stats: CandidateStat[] = pimcOptions.map(() => ({
    count: 0,
    wins: 0,
    totalPayoff: 0,
  }));
  let active = pimcOptions.map((_, index) => index);
  let evaluatedSamples = 0;
  let pruned = false;
  const selfTeam = teamOf(observation.self);

  for (let sampleIndex = 0; sampleIndex < samples.length; sampleIndex += 1) {
    if (nowMs() >= deadlineMs) break;
    const sample = samples[sampleIndex];
    const pending: Array<{ index: number; result: RolloutOutcome }> = [];
    let aborted = false;
    for (const index of active) {
      if (nowMs() >= deadlineMs) {
        aborted = true;
        break;
      }
      const outcome = simulateFromCandidate(
        observation,
        sample,
        pimcOptions[index].candidate,
        observation.level,
        { deadlineMs: rolloutDeadlineMs },
      );
      if (outcome === null) {
        aborted = true;
        break;
      }
      pending.push({ index, result: outcome });
    }
    // 未完整评估完所有活跃候选的样本整体丢弃，保证各候选面对完全相同的世界数
    if (aborted || pending.length !== active.length) break;

    for (const item of pending) {
      const stat = stats[item.index];
      stat.count += 1;
      stat.totalPayoff += rolloutPayoff(observation, item.result);
      if (item.result.winnerTeam === selfTeam) stat.wins += 1;
    }
    evaluatedSamples += 1;

    if (
      !pruned &&
      config.pruneAfterSamples !== undefined &&
      config.pruneKeep !== undefined &&
      evaluatedSamples === config.pruneAfterSamples &&
      active.length > config.pruneKeep
    ) {
      active = pruneCandidates(active, stats, config.pruneKeep);
      pruned = true;
    }
  }

  const candidatesWithStats = active.filter((index) => stats[index].count > 0);
  if (candidatesWithStats.length === 0) {
    // 一个完整样本都没跑完（极端超时）：退回候选顺序第一位
    return pimcOptions[0].decision;
  }

  let bestIndex = candidatesWithStats[0];
  let bestScore = optionScore(stats[bestIndex]);
  for (const index of candidatesWithStats) {
    const score = optionScore(stats[index]);
    if (
      score.winRate > bestScore.winRate + 1e-9 ||
      (Math.abs(score.winRate - bestScore.winRate) <= 1e-9 &&
        score.avgPayoff > bestScore.avgPayoff + 1e-9)
    ) {
      bestIndex = index;
      bestScore = score;
    }
  }
  return pimcOptions[bestIndex].decision;
}













