/**
 * AI v2 适配层：把现有规则引擎（CardEvaluator / GameRound / HintEngine / TributeManager）
 * 的能力映射为新规格要求的 Combo、legalActions、beats 与 Observation。
 *
 * 原则：
 * - 本层只做“翻译”，不重写任何规则：牌型合法性、大小比较、合法动作枚举全部调用引擎；
 * - Observation 只承载公开信息与观察者自己的手牌，其余玩家手牌绝不出现；
 * - Combo.key 是 AI 层内部编码（类别基数 × 32 + 点数），仅用于同类型比较与组合去重，
 *   “能否压过”始终由引擎 compareHands 判定。
 */

import { BOMB_TIER, NORMAL_RANKS } from '../types';
import type { BombTierValue, Card, EvaluatedHand, Level, Rank } from '../types';
import { compareHands, effectiveRankValue, evaluateAll, isWildCard } from '../CardEvaluator';
import { collectHintPlays } from '../HintEngine';
import { selectTributeCard } from '../GameRound';
import type { GameRound } from '../GameRound';
import { returnableCards } from '../TributeManager';
import { teamOf } from '../Deck';
import type { Seat as EngineSeat } from '../Deck';
import { ENGINE_SEAT_ORDER, engineSeatOf, relativeSeatOf } from './seats';
import type {
  Combo,
  ComboType,
  Observation,
  ObservationTeamLevels,
  PlayRecord,
  Seat,
  TributeObservation,
} from './types';

// ---------------------------------------------------------------------------
// Combo 组合键
// ---------------------------------------------------------------------------

/** 组合键步长：低 5 位（0-31）放点数（引擎有效点数值 ≤ 17），高位放类别基数 */
export const COMBO_KEY_STRIDE = 32;

const NORMAL_BOMB_TIER_BY_SIZE: Readonly<Record<number, BombTierValue>> = {
  4: BOMB_TIER.FOUR,
  5: BOMB_TIER.FIVE,
  6: BOMB_TIER.SIX,
  7: BOMB_TIER.SEVEN,
  8: BOMB_TIER.EIGHT,
  9: BOMB_TIER.NINE,
  10: BOMB_TIER.TEN,
};

/** 炸弹类牌型（炸弹 / 同花顺 / 天王炸） */
export type BombClassComboType = 'bomb' | 'straightFlush' | 'jokerBomb';

type NonBombComboType = Exclude<ComboType, BombClassComboType>;

/** 非炸弹牌型的类别基数（越小越“轻”） */
const NON_BOMB_BASE: Readonly<Record<NonBombComboType, number>> = {
  single: 1,
  pair: 2,
  triple: 3,
  fullHouse: 4,
  straight: 5,
  consecutivePairs: 6,
  steelPlate: 7,
};

/** 是否为炸弹类牌型（炸弹 / 同花顺 / 天王炸） */
export function isBombClassType(type: ComboType): type is BombClassComboType {
  return type === 'bomb' || type === 'straightFlush' || type === 'jokerBomb';
}

/** 牌型 + 张数对应的炸弹等级（非炸弹为 NONE） */
export function bombTierOf(type: ComboType, size: number): BombTierValue {
  if (type === 'straightFlush') return BOMB_TIER.STRAIGHT_FLUSH;
  if (type === 'jokerBomb') return BOMB_TIER.JOKER;
  if (type === 'bomb') return NORMAL_BOMB_TIER_BY_SIZE[size] ?? BOMB_TIER.NONE;
  return BOMB_TIER.NONE;
}

/**
 * 组合键的类别基数：
 * 非炸弹 single..steelPlate = 1..7；炸弹类按牌力档 = 7 + 炸弹等级，
 * 即 4 张炸 8 < 5 张炸 9 < 同花顺 10 < 6 张炸 11 < 7 张炸 12 < 8 张炸 13 < 9 张炸 14 < 10 张炸 15 < 天王炸 16。
 */
export function comboClassBase(type: ComboType, size: number): number {
  if (isBombClassType(type)) return 7 + bombTierOf(type, size);
  return NON_BOMB_BASE[type];
}

/** 组合键 = 类别基数 × 32 + 比较用点数；同一 key 代表同一种“牌型（含炸弹档）+ 点数”组合 */
export function comboKey(type: ComboType, size: number, pointValue: number): number {
  return comboClassBase(type, size) * COMBO_KEY_STRIDE + pointValue;
}

/** 组合键的类别基数部分 */
export function comboBaseOf(combo: Combo): number {
  return Math.floor(combo.key / COMBO_KEY_STRIDE);
}

/** 组合键的点数部分（与 EvaluatedHand.value 一致） */
export function comboPointOf(combo: Combo): number {
  return combo.key % COMBO_KEY_STRIDE;
}

/** 是否为炸弹类组合（炸弹 / 同花顺 / 天王炸） */
export function isBombClass(combo: Combo): boolean {
  return isBombClassType(combo.type);
}

/** 组合对应的炸弹等级（非炸弹为 BOMB_TIER.NONE） */
export function comboBombTier(combo: Combo): BombTierValue {
  const base = comboBaseOf(combo);
  return base >= 8 ? ((base - 7) as BombTierValue) : BOMB_TIER.NONE;
}

// ---------------------------------------------------------------------------
// EvaluatedHand ↔ Combo
// ---------------------------------------------------------------------------

/** Combo → 引擎解释的缓存（同一 Combo 只登记一次；避免 AI 层重复求值） */
const HAND_OF_COMBO = new WeakMap<Combo, EvaluatedHand>();

/** 由引擎的牌型解释生成 AI 层的 Combo（并登记解释，供 beats / legalActions 复用） */
export function comboFromHand(hand: EvaluatedHand, level: Level): Combo {
  const cards = Object.freeze([...hand.cards]);
  const wildUsed = cards.reduce((count, card) => count + (isWildCard(card, level) ? 1 : 0), 0);
  const combo: Combo = Object.freeze({
    type: hand.kind,
    cards,
    key: comboKey(hand.kind, hand.length, hand.value),
    size: hand.length,
    wildUsed,
  });
  HAND_OF_COMBO.set(combo, hand);
  return combo;
}

/** 组合键点数部分 → 占位点数（mainRank 不参与牌力比较，仅用于兼容 EvaluatedHand 结构） */
function rankFromPointValue(value: number): Rank {
  if (value === 17) return 'bigJoker';
  if (value === 16) return 'smallJoker';
  if (value === 1 || value === 15 || value < 1 || value > 17) return 'A';
  return NORMAL_RANKS[value - 2];
}

/**
 * 取 Combo 对应的引擎解释：
 * 1. 优先读适配层登记的解释（由 comboFromHand 创建）；
 * 2. 否则若给了 level，用引擎 evaluateAll 匹配出同牌型、同张数、同点数的解释；
 * 3. 最后按组合键重建（只保证比较字段正确，mainRank 为占位）。
 */
export function evaluatedHandOf(combo: Combo, level?: Level): EvaluatedHand {
  const cached = HAND_OF_COMBO.get(combo);
  if (cached) return cached;
  const value = comboPointOf(combo);
  if (level !== undefined) {
    const matched = evaluateAll(combo.cards, level).find(
      (hand) => hand.kind === combo.type && hand.length === combo.size && hand.value === value,
    );
    if (matched) {
      HAND_OF_COMBO.set(combo, matched);
      return matched;
    }
  }
  return {
    kind: combo.type,
    cards: combo.cards,
    length: combo.size,
    mainRank: rankFromPointValue(value),
    value,
    bombTier: comboBombTier(combo),
    wildAssignments: [],
  };
}

/**
 * candidate 能否压过 previous（完全委托引擎 compareHands）：
 * - 炸弹类可压任意非炸弹，同类炸弹按“炸弹等级 + 点数”比较；
 * - 非炸弹必须同牌型、同张数且点数更大。
 */
export function beats(candidate: Combo, previous: Combo): boolean {
  return compareHands(evaluatedHandOf(candidate), evaluatedHandOf(previous)) === 1;
}

// ---------------------------------------------------------------------------
// 合法动作
// ---------------------------------------------------------------------------

export interface LegalActions {
  readonly combos: readonly Combo[];
  /** 是否允许 pass（桌面有牌可跟时为 true；轮到自己领出时为 false） */
  readonly canPass: boolean;
}

/**
 * 由手牌 / 级牌 / 桌面最大牌直接生成全部合法动作（不构造 Observation，供模拟器与搜索使用）：
 * - 候选由引擎 HintEngine.collectHintPlays 穷举（含逢人配补齐、炸弹 / 同花顺 / 天王炸）；
 * - lastPlay 为 null 时枚举全部可领出的牌型组合，且 canPass = false。
 */
export function legalCombos(
  hand: readonly Card[],
  level: Level,
  lastPlay: Combo | null,
): LegalActions {
  const previous = lastPlay ? evaluatedHandOf(lastPlay, level) : null;
  const hints = collectHintPlays(hand, level, previous);
  const combos = Object.freeze(hints.map((hint) => comboFromHand(hint.hand, level)));
  return Object.freeze({ combos, canPass: lastPlay !== null });
}

/** 生成当前观察下的全部合法动作（等价于 legalCombos(obs.hand, obs.level, obs.lastPlay)） */
export function legalActions(observation: Observation): LegalActions {
  return legalCombos(observation.hand, observation.level, observation.lastPlay);
}

// ---------------------------------------------------------------------------
// Observation 构建
// ---------------------------------------------------------------------------

export interface ObserveOptions {
  /** 本局进还贡信息；无进贡 / 首局传 null */
  readonly tribute?: TributeObservation | null;
  /**
   * 已累积的出牌记录（对局驱动可增量维护以避免每回合重放事件日志）。
   * 其中 seat 必须已经是以【观察者本人】为相对 0 号位的座号；
   * 不传时由引擎事件日志重放得到，二者语义一致。
   */
  readonly playHistory?: readonly PlayRecord[];
}

/** 由引擎事件日志重放得到完整出牌记录（含 pass 时的剩余张数），座号以 viewer 为 0 号位 */
function derivePlayHistory(round: GameRound, viewer: EngineSeat): PlayRecord[] {
  // 由“当前剩余 + 已打出张数”还原各家起手张数，再顺序重放
  const remaining: Record<EngineSeat, number> = { north: 0, east: 0, south: 0, west: 0 };
  for (const seat of ENGINE_SEAT_ORDER) remaining[seat] = round.handSizeOf(seat);
  for (const event of round.events) {
    if (event.type === 'play') remaining[event.player] += event.cards.length;
  }

  const records: PlayRecord[] = [];
  for (const event of round.events) {
    if (event.type === 'play') {
      remaining[event.player] = event.remaining;
      records.push(
        Object.freeze({
          seat: relativeSeatOf(event.player, viewer),
          combo: comboFromHand(event.hand, round.level),
          remaining: event.remaining,
          leading: event.leading,
        }),
      );
    } else if (event.type === 'pass') {
      records.push(
        Object.freeze({
          seat: relativeSeatOf(event.player, viewer),
          combo: null,
          remaining: remaining[event.player],
          leading: false,
        }),
      );
    }
  }
  return records;
}

/**
 * 为指定座位构建只读 Observation。
 * 只暴露公开信息与 viewer 自己的手牌；其余玩家的手牌不会出现在返回值中。
 * Observation 中所有座号恒以 viewer 为相对 0 号位（0=我、1=下家、2=对家、3=上家）。
 */
export function observeRound(
  round: GameRound,
  viewer: EngineSeat,
  options: ObserveOptions = {},
): Observation {
  const handCounts: Record<Seat, number> = {
    0: round.handSizeOf(engineSeatOf(0, viewer)),
    1: round.handSizeOf(engineSeatOf(1, viewer)),
    2: round.handSizeOf(engineSeatOf(2, viewer)),
    3: round.handSizeOf(engineSeatOf(3, viewer)),
  };

  const hand = Object.freeze([...round.handOf(viewer)]);
  const playHistory = options.playHistory ?? derivePlayHistory(round, viewer);

  const lastPlay = round.lastValidMove
    ? comboFromHand(round.lastValidMove, round.level)
    : null;
  const lastPlayBy = round.lastMoveBy;
  const lastPlaySeat =
    lastPlay !== null && lastPlayBy !== null ? relativeSeatOf(lastPlayBy, viewer) : null;

  const finishedOrder = Object.freeze(
    round.finishedOrder.map((seat) => relativeSeatOf(seat, viewer)),
  );

  // 双队独立级数（公开信息）：直接透传 GameRound 上真实的南北队 / 东西队级数，
  // 并按观察者所在队伍标记 selfTeam（供 DanZero 编码器自动填入己方 / 敌方级数）。
  const teamLevels: ObservationTeamLevels = Object.freeze({
    northSouth: round.teamLevels.northSouth,
    eastWest: round.teamLevels.eastWest,
    selfTeam: teamOf(viewer),
  });

  const observation: Observation = Object.freeze({
    hand,
    handCounts: Object.freeze(handCounts),
    playHistory: Object.freeze([...playHistory]),
    lastPlay,
    lastPlaySeat,
    finishedOrder,
    level: round.level,
    teamLevels,
    tribute: options.tribute ?? null,
  });
  return observation;
}

/**
 * 进还贡阶段（新一局尚未组成 GameRound）的只读 Observation：
 * - 只包含自己的手牌 + 公开级牌 + 各家剩余张数（缺省按发牌后每家 27 张、自己取当前手牌数；
 *   传入 handCounts 时以传入的公开张数为准，且观察者自身张数强制为 hand.length）；
 * - 不包含任何其他玩家手牌 / 牌局对象，供 ai_v2 的 chooseReturn / chooseTribute 决策使用。
 */
export function observeTributeChoice(
  hand: readonly Card[],
  level: Level,
  viewer: EngineSeat = 'north',
  handCounts?: Readonly<Partial<Record<EngineSeat, number>>>,
): Observation {
  const rawCounts: Record<EngineSeat, number> = { north: 27, east: 27, south: 27, west: 27 };
  for (const seat of ENGINE_SEAT_ORDER) {
    const override = handCounts?.[seat];
    if (override !== undefined) rawCounts[seat] = override;
  }
  rawCounts[viewer] = hand.length;
  const counts: Record<Seat, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
  for (const rel of [0, 1, 2, 3] as const) {
    counts[rel] = rawCounts[engineSeatOf(rel, viewer)];
  }
  const observation: Observation = Object.freeze({
    hand: Object.freeze([...hand]),
    handCounts: Object.freeze(counts),
    playHistory: Object.freeze([]),
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: Object.freeze([]),
    level,
    // 进还贡阶段尚未组成新一局 GameRound：无双方级数信息，编码器退化为 level
    teamLevels: null,
    tribute: null,
  });
  return observation;
}

// ---------------------------------------------------------------------------
// 进还贡合法集合（TributeManager 映射）
// ---------------------------------------------------------------------------

/**
 * 规则指定必须进贡的牌：除逢人配（红桃级牌）外点数最大者。
 * 同点数可能有多张（两副牌），全部返回供 Agent 选择。
 */
export function tributeCardOptions(hand: readonly Card[], level: Level): readonly Card[] {
  const top = selectTributeCard(hand, level);
  if (!top) return Object.freeze([]);
  const topValue = effectiveRankValue(top.rank, level);
  return Object.freeze(
    hand.filter(
      (card) =>
        !isWildCard(card, level) && effectiveRankValue(card.rank, level) === topValue,
    ),
  );
}

/** 可还贡的牌集合（点数不大于 10 且非逢人配；极端兜底规则由 TributeManager.returnableCards 决定） */
export function returnCardOptions(hand: readonly Card[], level: Level): readonly Card[] {
  return Object.freeze(returnableCards(hand, level));
}
