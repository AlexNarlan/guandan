/**
 * 模块 A：记牌与信息推断（规格第 2 节）
 *
 * Belief 维护三项状态（均只由 Observation 推导，绝不访问其他玩家手牌）：
 * - unseen：108 张牌里，除去自己手牌、已打出的牌、已知进还贡牌后剩下的牌（按具体牌记录）；
 * - count[seat]：各家剩余张数（取自 Observation.handCounts）；
 * - known[seat]：已确知在某人手里的牌（进贡 / 还贡牌的接收者）。
 *
 * 提供：update(obs) 增量更新、nBeat / pWin / isMaster / pOppBomb / sampleHiddenHands(rng)。
 *
 * 约定：
 * - update(obs) 【原地修改】自身并返回 this；
 * - sampleHiddenHands 必须外部传入 rng，固定种子下采样可复现；
 * - 软信息（对手对小牌 pass）只调低该玩家持有“最小压牌”的采样权重，不作为硬约束。
 */

import {
  BIG_JOKER_VALUE,
  BOMB_TIER,
  LEVEL_CARD_VALUE,
  NORMAL_RANKS,
  SMALL_JOKER_VALUE,
  SUITS,
} from '../types';
import type { BombTierValue, Card, Level, NormalRank, Rank, Suit } from '../types';
import { MAX_BOMB_SIZE, effectiveRankValue, isWildCard } from '../CardEvaluator';
import { createDeck, shuffle } from '../Deck';
import type { Rng } from '../Deck';
import { bombTierOf, comboBombTier, comboPointOf, isBombClass } from './adapter';
import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import { isOpponentSeat } from './seats';
import { SEATS } from './types';
import type { Combo, Observation, PlayRecord, Seat, TributeObservation } from './types';

const STRAIGHT_WINDOW = 5;
const CONSECUTIVE_PAIRS_WINDOW = 3;
const STEEL_PLATE_WINDOW = 2;
const BOMB_MIN_COPIES = 4;

/** 除自己之外的三个座位（unseen 的归属座位） */
export type OtherSeat = 1 | 2 | 3;
export const OTHER_SEATS: readonly OtherSeat[] = [1, 2, 3];

/** sampleHiddenHands 的采样结果：三家隐藏手牌（相对座位 1/2/3） */
export type HiddenHands = Readonly<Record<OtherSeat, readonly Card[]>>;

/** 由已知状态直接构造 Belief 的快照（用于残局搜索 / 单元测试构造假设局面） */
export interface BeliefSnapshot {
  readonly level: Level;
  readonly unseen: readonly Card[];
  readonly count: Readonly<Record<Seat, number>>;
  readonly known?: Readonly<Record<Seat, readonly Card[]>>;
}

// ---------------------------------------------------------------------------
// unseen 画像与可行性判定
// ---------------------------------------------------------------------------

function slotKeyOf(card: { readonly suit: Suit | null; readonly rank: Rank }): string {
  return card.suit === null ? card.rank : `${card.suit}-${card.rank}`;
}

/** 序列位置（1..14，1 与 14 都是 A）→ 点数 */
function seqRankOfValue(value: number): NormalRank {
  return value === 1 || value === 14 ? 'A' : NORMAL_RANKS[value - 2];
}

/** 有效点数 → 点数（15 = 级牌，16/17 = 大小王） */
function rankForPointValue(value: number, level: Level): Rank {
  if (value === BIG_JOKER_VALUE) return 'bigJoker';
  if (value === SMALL_JOKER_VALUE) return 'smallJoker';
  if (value === LEVEL_CARD_VALUE) return level;
  if (value >= 2 && value <= 14) return NORMAL_RANKS[value - 2];
  return level;
}

interface UnseenProfile {
  readonly total: number;
  /** 逢人配（红桃级牌）张数：可替代除大小王外的任意牌 */
  readonly wilds: number;
  readonly smallJokers: number;
  readonly bigJokers: number;
  /** 各点数总张数（含王；级牌包含红桃级牌） */
  readonly byRank: ReadonlyMap<Rank, number>;
  /** 非逢人配的自然牌张数（级牌只算非红桃的） */
  readonly naturalByRank: ReadonlyMap<NormalRank, number>;
  /** 不含逢人配的 (花色-点数) 张数：同花顺可行性用 */
  readonly naturalBySlot: ReadonlyMap<string, number>;
  /** 含逢人配的 (花色-点数 / 王) 张数：unseen 计数查询用 */
  readonly bySlot: ReadonlyMap<string, number>;
}

function buildProfile(cards: Iterable<Card>, level: Level): UnseenProfile {
  let total = 0;
  let wilds = 0;
  let smallJokers = 0;
  let bigJokers = 0;
  const byRank = new Map<Rank, number>();
  const naturalByRank = new Map<NormalRank, number>();
  const naturalBySlot = new Map<string, number>();
  const bySlot = new Map<string, number>();

  for (const card of cards) {
    total += 1;
    byRank.set(card.rank, (byRank.get(card.rank) ?? 0) + 1);
    const slot = slotKeyOf(card);
    bySlot.set(slot, (bySlot.get(slot) ?? 0) + 1);
    if (card.rank === 'smallJoker') {
      smallJokers += 1;
      continue;
    }
    if (card.rank === 'bigJoker') {
      bigJokers += 1;
      continue;
    }
    if (isWildCard(card, level)) {
      wilds += 1;
      continue;
    }
    naturalByRank.set(card.rank, (naturalByRank.get(card.rank) ?? 0) + 1);
    naturalBySlot.set(slot, (naturalBySlot.get(slot) ?? 0) + 1);
  }

  return { total, wilds, smallJokers, bigJokers, byRank, naturalByRank, naturalBySlot, bySlot };
}

/** 凑出 need 张 rank 牌还缺几张（缺口由逢人配补） */
function rankDeficit(profile: UnseenProfile, rank: NormalRank, need: number): number {
  const have = profile.naturalByRank.get(rank) ?? 0;
  return Math.max(0, need - have);
}

function canFormRank(profile: UnseenProfile, rank: NormalRank, need: number): boolean {
  return rankDeficit(profile, rank, need) <= profile.wilds;
}

/**
 * 同点数牌型（单张 / 对子 / 三张）在 unseen 里仍可凑出的、点数大于 abovePoint 的有效点数列表。
 * 逢人配可补位（但不能替代大小王）；同一点数只出现一次（按组合键计数，不按张数）。
 */
function achievableSameRankValues(
  profile: UnseenProfile,
  level: Level,
  need: number,
  abovePoint: number,
): number[] {
  const values: number[] = [];
  for (let value = abovePoint + 1; value <= BIG_JOKER_VALUE; value += 1) {
    if (value === SMALL_JOKER_VALUE) {
      if (need <= 2 && profile.smallJokers >= need) values.push(value);
      continue;
    }
    if (value === BIG_JOKER_VALUE) {
      if (need <= 2 && profile.bigJokers >= need) values.push(value);
      continue;
    }
    if (value === LEVEL_CARD_VALUE) {
      if (canFormRank(profile, level, need)) values.push(value);
      continue;
    }
    if (value < 2) continue;
    const rank = NORMAL_RANKS[value - 2];
    if (rank === level) continue; // 级牌的有效点数为 15，不落在自然点数上
    if (canFormRank(profile, rank, need)) values.push(value);
  }
  return values;
}

/** 三张为 tripleRank 的三带二是否可凑出（对子可来自任意其他点数，或两张真王） */
function canFormFullHouse(profile: UnseenProfile, tripleRank: NormalRank): boolean {
  const tripleDeficit = rankDeficit(profile, tripleRank, 3);
  if (tripleDeficit > profile.wilds) return false;
  const wildsLeft = profile.wilds - tripleDeficit;
  // 逢人配不能当王：王对子必须由两张真王组成
  if (profile.smallJokers >= 2 || profile.bigJokers >= 2) return true;
  for (const pairRank of NORMAL_RANKS) {
    if (pairRank === tripleRank) continue;
    if (rankDeficit(profile, pairRank, 2) <= wildsLeft) return true;
  }
  return false;
}

/** 可凑出的、三张点数大于 abovePoint 的三带二个数（按组合键：同三张点数只算 1 种） */
function countFullHouseValues(profile: UnseenProfile, level: Level, abovePoint: number): number {
  let count = 0;
  for (let value = Math.max(abovePoint + 1, 2); value <= LEVEL_CARD_VALUE; value += 1) {
    let tripleRank: NormalRank;
    if (value === LEVEL_CARD_VALUE) {
      tripleRank = level;
    } else {
      tripleRank = NORMAL_RANKS[value - 2];
      if (tripleRank === level) continue; // 级牌的有效点数为 15
    }
    if (canFormFullHouse(profile, tripleRank)) count += 1;
  }
  return count;
}

/** 连续牌型（顺子 / 木板 / 钢板）窗口 [end-window+1, end] 是否可凑出（每点 copiesPerRank 张） */
function canFormWindow(
  profile: UnseenProfile,
  endValue: number,
  windowLength: number,
  copiesPerRank: number,
): boolean {
  const start = endValue - windowLength + 1;
  if (start < 1 || endValue > 14) return false;
  const demand = new Map<NormalRank, number>();
  for (let value = start; value <= endValue; value += 1) {
    const rank = seqRankOfValue(value);
    demand.set(rank, (demand.get(rank) ?? 0) + copiesPerRank);
  }
  let deficit = 0;
  for (const [rank, need] of demand) deficit += rankDeficit(profile, rank, need);
  return deficit <= profile.wilds;
}

/** 可凑出的、最大点数大于 abovePoint 的连续牌型个数（按终点计 1 种） */
function countSequenceValues(
  profile: UnseenProfile,
  windowLength: number,
  copiesPerRank: number,
  abovePoint: number,
): number {
  let count = 0;
  for (let end = Math.max(abovePoint + 1, 2); end <= 14; end += 1) {
    if (canFormWindow(profile, end, windowLength, copiesPerRank)) count += 1;
  }
  return count;
}

/** 同花顺（顶为 endValue）是否可凑出：任一花色凑齐 5 张连牌，缺口用逢人配补 */
function canFormStraightFlush(profile: UnseenProfile, endValue: number): boolean {
  const start = endValue - STRAIGHT_WINDOW + 1;
  if (start < 1 || endValue > 14) return false;
  for (const suit of SUITS) {
    let missing = 0;
    for (let value = start; value <= endValue; value += 1) {
      const slot = `${suit}-${seqRankOfValue(value)}`;
      if ((profile.naturalBySlot.get(slot) ?? 0) < 1) missing += 1;
    }
    if (missing <= profile.wilds) return true;
  }
  return false;
}

function bombBeats(
  tier: BombTierValue,
  point: number,
  myTier: BombTierValue,
  myPoint: number,
): boolean {
  if (tier !== myTier) return tier > myTier;
  return point > myPoint;
}

/** unseen 里能凑出的、压过 (myTier, myPoint) 的炸弹类组合数（按组合键计数） */
function countLargerBombs(
  profile: UnseenProfile,
  level: Level,
  myTier: BombTierValue,
  myPoint: number,
): number {
  let count = 0;
  for (let size = BOMB_MIN_COPIES; size <= MAX_BOMB_SIZE; size += 1) {
    const tier = bombTierOf('bomb', size);
    for (const rank of NORMAL_RANKS) {
      const point = effectiveRankValue(rank, level);
      if (!bombBeats(tier, point, myTier, myPoint)) continue;
      if (canFormRank(profile, rank, size)) count += 1;
    }
  }
  for (let end = STRAIGHT_WINDOW; end <= 14; end += 1) {
    if (!bombBeats(BOMB_TIER.STRAIGHT_FLUSH, end, myTier, myPoint)) continue;
    if (canFormStraightFlush(profile, end)) count += 1;
  }
  if (bombBeats(BOMB_TIER.JOKER, BIG_JOKER_VALUE, myTier, myPoint)) {
    if (profile.smallJokers >= 2 && profile.bigJokers >= 2) count += 1;
  }
  return count;
}

/**
 * nBeat 主分发：
 * - 非炸弹：只统计同牌型、点数更大的可凑出组合（炸弹不计入，炸弹风险由 pOppBomb 单独处理）；
 * - 炸弹类：统计能凑出的更大炸弹个数（pWin 的炸弹公式需要这个数）。
 */
function countBeatingCombos(profile: UnseenProfile, level: Level, combo: Combo): number {
  if (isBombClass(combo)) {
    return countLargerBombs(profile, level, comboBombTier(combo), comboPointOf(combo));
  }
  const point = comboPointOf(combo);
  switch (combo.type) {
    case 'single':
      return achievableSameRankValues(profile, level, 1, point).length;
    case 'pair':
      return achievableSameRankValues(profile, level, 2, point).length;
    case 'triple':
      return achievableSameRankValues(profile, level, 3, point).length;
    case 'fullHouse':
      return countFullHouseValues(profile, level, point);
    case 'straight':
      return countSequenceValues(profile, STRAIGHT_WINDOW, 1, point);
    case 'consecutivePairs':
      return countSequenceValues(profile, CONSECUTIVE_PAIRS_WINDOW, 2, point);
    case 'steelPlate':
      return countSequenceValues(profile, STEEL_PLATE_WINDOW, 3, point);
    case 'bomb':
    case 'straightFlush':
    case 'jokerBomb':
      return 0; // 炸弹类已在 isBombClass 分支处理
  }
}

// ---------------------------------------------------------------------------
// 超几何分布（pOppBomb 用）
// ---------------------------------------------------------------------------

function binomial(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  const kk = Math.min(k, n - k);
  let result = 1;
  for (let i = 1; i <= kk; i += 1) {
    result = (result * (n - kk + i)) / i;
  }
  return result;
}

/** 从 pool 张里抽 draws 张、其中某点数共 copies 张，抽到至少 atLeast 张该点数的概率 */
function hypergeometricAtLeast(
  copies: number,
  pool: number,
  draws: number,
  atLeast: number,
): number {
  if (draws <= 0 || copies < atLeast) return 0;
  const denom = binomial(pool, draws);
  if (denom === 0) return 0;
  let probability = 0;
  const maxJ = Math.min(copies, draws);
  for (let j = atLeast; j <= maxJ; j += 1) {
    const rest = draws - j;
    if (rest > pool - copies) continue;
    probability += (binomial(copies, j) * binomial(pool - copies, rest)) / denom;
  }
  return Math.min(1, Math.max(0, probability));
}

// ---------------------------------------------------------------------------
// Belief
// ---------------------------------------------------------------------------

/**
 * 记牌与信息推断。
 *
 * 状态只来自 Observation（自己的手牌 + 公开信息）。
 * update() 为【原地修改】并返回 this：
 * - 第一次调用初始化：unseen = 108 张牌库 − 自己手牌 − 已知进还贡牌（给别人的） − 已打出的牌；
 * - 之后每次调用只处理 playHistory 里新增的记录（出牌 / pass），并同步各家剩余张数。
 */
export class Belief {
  private readonly config: AIConfig;
  private levelValue: Level = '2';
  private unseen = new Map<string, Card>();
  private readonly known: Record<Seat, Map<string, Card>> = {
    0: new Map(),
    1: new Map(),
    2: new Map(),
    3: new Map(),
  };
  private readonly count: Record<Seat, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
  private readonly softPenalty: Record<Seat, Map<Rank, number>> = {
    0: new Map(),
    1: new Map(),
    2: new Map(),
    3: new Map(),
  };
  private processedRecords = 0;
  private initialized = false;
  private tributeApplied = false;
  private tableCombo: Combo | null = null;
  private profileCache: UnseenProfile | null = null;
  private stateKeyCache: string | null = null;
  private readonly nBeatCache = new Map<number, number>();

  constructor(config: AIConfig = DEFAULT_AI_CONFIG) {
    this.config = config;
  }

  /** 直接用已知状态构造（残局搜索 / 单元测试构造假设局面；不要再与真实对局混用） */
  static fromSnapshot(snapshot: BeliefSnapshot, config: AIConfig = DEFAULT_AI_CONFIG): Belief {
    const belief = new Belief(config);
    belief.levelValue = snapshot.level;
    for (const card of snapshot.unseen) belief.unseen.set(card.id, card);
    for (const seat of SEATS) {
      belief.count[seat] = snapshot.count[seat];
      const knownCards = snapshot.known?.[seat] ?? [];
      for (const card of knownCards) belief.known[seat].set(card.id, card);
    }
    belief.initialized = true;
    belief.tributeApplied = true;
    belief.processedRecords = 0;
    belief.invalidate();
    return belief;
  }

  // ---- 只读视图 ----

  get level(): Level {
    return this.levelValue;
  }

  /** unseen 张数（未知归属、尚未打出的牌） */
  get unseenSize(): number {
    return this.unseen.size;
  }

  /** unseen 中与 card 同花色同点数的张数（王只按点数计） */
  unseenCount(card: { readonly suit: Suit | null; readonly rank: Rank }): number {
    return this.profile().bySlot.get(slotKeyOf(card)) ?? 0;
  }

  /** unseen 的具体牌（只读副本） */
  unseenCards(): readonly Card[] {
    return Object.freeze([...this.unseen.values()]);
  }

  /** 已确知在 seat 手里的牌（进贡 / 还贡牌的接收者，且尚未打出） */
  knownOf(seat: Seat): readonly Card[] {
    return Object.freeze([...this.known[seat].values()]);
  }

  /** 各家剩余张数 */
  countOf(seat: Seat): number {
    return this.count[seat];
  }

  /** 软信息权重：seat 持有 rank 牌的权重（默认 1；对小牌 pass 后乘 passSoftenWeight） */
  softWeightOf(seat: Seat, rank: Rank): number {
    return this.softPenalty[seat].get(rank) ?? 1;
  }

  // ---- 增量更新 ----

  /**
   * 原地更新并返回 this。
   * 处理出牌（移出 unseen / 从 known 移除已打出的贡牌）、pass（软信息）、进还贡（计入 known）。
   */
  update(observation: Observation): this {
    this.levelValue = observation.level;
    if (!this.config.counting) {
      // 不记牌模式（简单档）：不跟踪出牌历史 / 进还贡 / 软信息，
      // unseen 只按「牌库 − 自己当前手牌」粗略重建（对手已打出的牌仍被当作“可能还在外面”）。
      this.unseen = new Map(createDeck().map((card) => [card.id, card]));
      for (const card of observation.hand) this.unseen.delete(card.id);
      for (const seat of OTHER_SEATS) {
        this.known[seat].clear();
        this.softPenalty[seat].clear();
      }
      this.processedRecords = observation.playHistory.length;
      this.tableCombo = null;
      this.tributeApplied = true;
      this.initialized = true;
      for (const seat of SEATS) this.count[seat] = observation.handCounts[seat];
      this.invalidate();
      return this;
    }
    const history = observation.playHistory;
    const isInitializing = !this.initialized;

    if (isInitializing) {
      this.unseen = new Map(createDeck().map((card) => [card.id, card]));
      for (const card of observation.hand) this.unseen.delete(card.id);
      this.processedRecords = 0;
      this.tableCombo = null;
      this.tributeApplied = false;
      this.initialized = true;
    }

    if (observation.tribute && !this.tributeApplied) {
      this.applyTribute(observation.tribute);
      this.tributeApplied = true;
    }

    for (let i = this.processedRecords; i < history.length; i += 1) {
      this.applyRecord(history[i], isInitializing);
    }
    this.processedRecords = history.length;

    for (const seat of SEATS) this.count[seat] = observation.handCounts[seat];
    this.invalidate();
    return this;
  }

  /** 进还贡：贡牌牌面公开，接收者确定 → 从 unseen 移到 known；自己收到的牌已在自己手牌里 */
  private applyTribute(tribute: TributeObservation): void {
    for (const exchange of tribute.exchanges) {
      if (exchange.to === 0) continue;
      this.unseen.delete(exchange.card.id);
      this.known[exchange.to].set(exchange.card.id, exchange.card);
    }
    this.invalidate();
  }

  /**
   * 应用一条出牌 / pass 记录。
   * replayingHistoryAtInit：初始化回放时要扣掉自己早先打出的牌（当时按“牌库 − 当前手牌”建池）；
   * 增量阶段自己刚打出的牌本来就来自手牌，初始化时已不在 unseen 里。
   */
  private applyRecord(record: PlayRecord, replayingHistoryAtInit: boolean): void {
    if (record.combo === null) {
      if (isOpponentSeat(record.seat)) this.applyPassSoftInfo(record.seat);
      return;
    }
    this.tableCombo = record.combo;
    for (const card of record.combo.cards) {
      const knownSeat = this.knownSeatOf(card.id);
      if (knownSeat !== null) {
        // 已知贡牌被打出：从 known 移除（它此前已从 unseen 扣除，不能重复扣）
        this.known[knownSeat].delete(card.id);
        continue;
      }
      if (record.seat === 0 && !replayingHistoryAtInit) continue;
      this.unseen.delete(card.id);
    }
    this.invalidate();
  }

  private knownSeatOf(cardId: string): Seat | null {
    for (const seat of OTHER_SEATS) {
      if (this.known[seat].has(cardId)) return seat;
    }
    return null;
  }

  /**
   * 软信息：对手对很容易压的小牌选择 pass → 其持有“最小压牌”的权重乘 passSoftenWeight。
   * 只调整采样权重，不作为硬约束（玩家可以主动放弃）。
   * 仅处理单张 / 对子（最小压牌对应一个明确点数），且桌面点数不超过 softPassMaxPoint。
   */
  private applyPassSoftInfo(seat: Seat): void {
    const faced = this.tableCombo;
    if (!faced || isBombClass(faced)) return;
    if (faced.type !== 'single' && faced.type !== 'pair') return;
    const facedPoint = comboPointOf(faced);
    if (facedPoint > this.config.softPassMaxPoint) return;
    const need = faced.type === 'single' ? 1 : 2;
    const values = achievableSameRankValues(this.profile(), this.levelValue, need, facedPoint);
    if (values.length === 0) return;
    const rank = rankForPointValue(values[0], this.levelValue);
    const previous = this.softPenalty[seat].get(rank) ?? 1;
    this.softPenalty[seat].set(rank, previous * this.config.passSoftenWeight);
  }

  private profile(): UnseenProfile {
    if (this.profileCache === null) {
      this.profileCache = buildProfile(this.unseen.values(), this.levelValue);
    }
    return this.profileCache;
  }

  private invalidate(): void {
    this.profileCache = null;
    this.stateKeyCache = null;
    this.nBeatCache.clear();
  }

  /**
   * 状态指纹（unseen / known 张数 / count / level / γ 与 master 阈值）。
   * 用于拆牌缓存键：HandScore 依赖 isMaster（随 unseen 与 belief 配置变化），
   * 只用“手牌签名 + 级牌”会命中过期结果，因此把状态指纹并入缓存键。
   */
  stateKey(): string {
    if (this.stateKeyCache === null) {
      const ids = [...this.unseen.keys()].sort();
      let hash = 0;
      for (const id of ids) {
        for (let i = 0; i < id.length; i += 1) hash = (hash * 31 + id.charCodeAt(i)) | 0;
        hash = (hash * 31 + 7) | 0;
      }
      const knownCounts = OTHER_SEATS.map((seat) => this.known[seat].size);
      this.stateKeyCache = [
        this.levelValue,
        this.unseen.size,
        knownCounts.join(','),
        `${this.count[1]},${this.count[2]},${this.count[3]}`,
        `${this.config.gamma},${this.config.masterThreshold},${this.config.counting ? 1 : 0}`,
        hash,
      ].join('|');
    }
    return this.stateKeyCache;
  }

  // ---- 信息推断（规格 2.1 ~ 2.5） ----

  /**
   * 能压过 combo 的、unseen 里仍可凑出的不同同类型更大组合个数。
   * - 按组合键（牌型 + 点数）计数，不按张数：同一点数的多张牌只算 1 种；
   * - unseen 里的红桃级牌（逢人配）可补位，但不能替代大小王；
   * - 非炸弹组合：只统计同牌型的更大组合（炸弹不计入，炸弹风险由 pOppBomb 单独处理）；
   * - 炸弹类组合：统计能凑出的更大炸弹（4炸<5炸<同花顺<6炸<7炸<8炸<天王炸，同级比点数）。
   */
  nBeat(combo: Combo): number {
    const cached = this.nBeatCache.get(combo.key);
    if (cached !== undefined) return cached;
    const value = countBeatingCombos(this.profile(), this.levelValue, combo);
    this.nBeatCache.set(combo.key, value);
    return value;
  }

  /** pWin(c) = γ^nBeat(c)；炸弹类 = bombWinBase × γ^(更大炸弹数) */
  pWin(combo: Combo): number {
    const power = Math.pow(this.config.gamma, this.nBeat(combo));
    return isBombClass(combo) ? this.config.bombWinBase * power : power;
  }

  /** isMaster(c)：pWin(c) ≥ masterThreshold */
  isMaster(combo: Combo): boolean {
    return this.pWin(combo) >= this.config.masterThreshold;
  }

  /**
   * seat 手里至少有一个炸弹的概率估计（超几何分布）：
   * 对每个点数 r，用 unseen 中该点数的 copies 张、池子 pool 张、seat 的未知张数 draws，
   * 求抽到 ≥4 张的概率 P_r；再把各点数按"独立"近似合并：1 − Π(1 − P_r)。
   * 说明：只按点数张数估计，未计入逢人配的补位；0 号位（自己）返回 0。
   */
  pOppBomb(seat: Seat): number {
    if (seat === 0) return 0;
    const profile = this.profile();
    const hidden = this.count[seat] - this.known[seat].size;
    if (profile.total <= 0 || hidden <= 0) return 0;
    const draws = Math.min(hidden, profile.total);
    let noBomb = 1;
    for (const rank of NORMAL_RANKS) {
      const copies = profile.byRank.get(rank) ?? 0;
      if (copies < BOMB_MIN_COPIES) continue;
      noBomb *= 1 - hypergeometricAtLeast(copies, profile.total, draws, BOMB_MIN_COPIES);
    }
    return Math.min(1, Math.max(0, 1 - noBomb));
  }

  /**
   * 按 unseen 与各家剩余张数随机分配隐藏手牌（供残局搜索使用）。
   * 硬约束：三家张数分别为 count[seat]；known[seat] 的牌一定在 seat 手里；
   * 只从 unseen ∪ known 里分配（绝不包含自己手牌或已打出的牌）。
   * 软约束：软信息权重只影响分配概率（按"空位数 × 点数权重"加权抽取）。
   * 随机源必须外部传入（固定种子可复现）。
   */
  sampleHiddenHands(rng: Rng): HiddenHands {
    const slots: Record<OtherSeat, number> = {
      1: this.count[1] - this.known[1].size,
      2: this.count[2] - this.known[2].size,
      3: this.count[3] - this.known[3].size,
    };
    for (const seat of OTHER_SEATS) {
      if (slots[seat] < 0) {
        throw new Error(`Belief.sampleHiddenHands: 座位 ${seat} 的已知牌多于剩余张数`);
      }
    }
    const pool = [...this.unseen.values()];
    const totalSlots = slots[1] + slots[2] + slots[3];
    if (totalSlots !== pool.length) {
      throw new Error(
        `Belief.sampleHiddenHands: unseen 张数 ${pool.length} 与待分配槽位 ${totalSlots} 不一致`,
      );
    }

    const hands: Record<OtherSeat, Card[]> = {
      1: [...this.known[1].values()],
      2: [...this.known[2].values()],
      3: [...this.known[3].values()],
    };
    const remaining: Record<OtherSeat, number> = { ...slots };

    for (const card of shuffle(pool, rng)) {
      let totalWeight = 0;
      for (const seat of OTHER_SEATS) {
        if (remaining[seat] > 0) totalWeight += remaining[seat] * this.softWeightOf(seat, card.rank);
      }
      if (totalWeight <= 0) throw new Error('Belief.sampleHiddenHands: 待分配槽位不足');
      const target = rng() * totalWeight;
      let cumulative = 0;
      let chosen: OtherSeat | null = null;
      for (const seat of OTHER_SEATS) {
        if (remaining[seat] <= 0) continue;
        chosen = seat;
        cumulative += remaining[seat] * this.softWeightOf(seat, card.rank);
        if (target < cumulative) break;
      }
      if (chosen === null) throw new Error('Belief.sampleHiddenHands: 无可用槽位');
      hands[chosen].push(card);
      remaining[chosen] -= 1;
    }

    return Object.freeze({
      1: Object.freeze(hands[1]),
      2: Object.freeze(hands[2]),
      3: Object.freeze(hands[3]),
    });
  }
}
