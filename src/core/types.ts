/**
 * 掼蛋核心类型定义（第一阶段：纯规则引擎，不依赖任何 UI / 运行时框架）
 *
 * 术语约定：
 * - 级牌（Level）：当前“打几”的点数，如打 2、打 5。级牌在单张 / 对子 / 三张 / 三带二 / 炸弹中
 *   大小仅次于王；但在顺子 / 连对 / 钢板等“连续牌型”中按自然点数计算。
 * - 逢人配（Wild）：红桃级牌（如打 5 时的红桃 5），可以当作除大小王以外的任意牌使用。
 */

/** 花色：黑桃、红桃、梅花、方块 */
export const SUITS = ['spades', 'hearts', 'clubs', 'diamonds'] as const;
export type Suit = (typeof SUITS)[number];

/** 普通点数（2 - A），按自然大小升序排列。级牌只能取普通点数 */
export const NORMAL_RANKS = [
  '2',
  '3',
  '4',
  '5',
  '6',
  '7',
  '8',
  '9',
  '10',
  'J',
  'Q',
  'K',
  'A',
] as const;
export type NormalRank = (typeof NORMAL_RANKS)[number];

/** 王牌点数：小王、大王 */
export type JokerRank = 'smallJoker' | 'bigJoker';

/** 全部点数 */
export type Rank = NormalRank | JokerRank;

/** 当前级数（打几），如 '2'、'5'、'K'、'A' */
export type Level = NormalRank;

/** 逢人配（百搭）固定为红桃级牌 */
export const WILD_SUIT: Suit = 'hearts';

/** 一张具体的牌。王没有花色（suit 为 null） */
export interface Card {
  /** 唯一标识（两副牌中相同花色点数的牌也能区分） */
  readonly id: string;
  /** 花色；大小王为 null */
  readonly suit: Suit | null;
  readonly rank: Rank;
}

/**
 * 掼蛋全部合法牌型：
 * - single          单张
 * - pair            对子
 * - triple          三张
 * - fullHouse       三带二
 * - straight        顺子（恰好 5 张连牌，A 可作 1 或 14）
 * - consecutivePairs 连对 / 木板（恰好 3 连对，6 张）
 * - steelPlate      钢板（恰好 2 连三张，6 张）
 * - bomb            普通炸弹（4 - 10 张同点数：8 张自然牌 + 2 张逢人配）
 * - straightFlush   同花顺炸弹（5 张同花连牌）
 * - jokerBomb       天王炸（4 张王：2 小王 + 2 大王）
 */
export const PATTERN_KINDS = [
  'single',
  'pair',
  'triple',
  'fullHouse',
  'straight',
  'consecutivePairs',
  'steelPlate',
  'bomb',
  'straightFlush',
  'jokerBomb',
] as const;
export type PatternKind = (typeof PATTERN_KINDS)[number];

/**
 * 炸弹等级（非炸弹为 NONE）。
 * 大小顺序：4 张炸 < 5 张炸 < 同花顺 < 6 张炸 < 7 张炸 < 8 张炸 < 9 张炸 < 10 张炸 < 天王炸
 */
export const BOMB_TIER = {
  NONE: 0,
  FOUR: 1,
  FIVE: 2,
  STRAIGHT_FLUSH: 3,
  SIX: 4,
  SEVEN: 5,
  EIGHT: 6,
  NINE: 7,
  TEN: 8,
  JOKER: 9,
} as const;
export type BombTierValue = (typeof BOMB_TIER)[keyof typeof BOMB_TIER];

/** 比较用点数值：2-14 对应 2-A 的自然大小，级牌为 15，小王 16，大王 17 */
export const LEVEL_CARD_VALUE = 15;
export const SMALL_JOKER_VALUE = 16;
export const BIG_JOKER_VALUE = 17;

/** 逢人配的一张牌被解释成了什么牌 */
export interface WildAssignment {
  /** 被当作百搭使用的红桃级牌 */
  readonly card: Card;
  /** 解释成的点数（不能是王） */
  readonly asRank: NormalRank;
  /** 仅同花顺时指定的花色；其他牌型为 null */
  readonly asSuit: Suit | null;
}

/** 一组牌的合法牌型判定结果 */
export interface EvaluatedHand {
  readonly kind: PatternKind;
  /** 原始出牌 */
  readonly cards: readonly Card[];
  /** 张数 */
  readonly length: number;
  /** 牌型主点数：点数类牌型为所占点数；连续牌型为序列最大点数 */
  readonly mainRank: Rank;
  /**
   * 比较用有效点数：
   * - 点数类牌型（单张/对子/三张/三带二/普通炸弹）：见 LEVEL_CARD_VALUE 等约定，
   *   级牌 15 > A 14 > ... > 2 2，小王 16、大王 17；三带二取“三张”的点数；
   * - 连续牌型（顺子/连对/钢板/同花顺）：序列最大牌的自然点数（A 作 1 的 A2345 记为 5，
   *   10JQKA 记为 14），级牌按自然点数参与比较。
   */
  readonly value: number;
  /** 炸弹等级，非炸弹为 BOMB_TIER.NONE */
  readonly bombTier: BombTierValue;
  /** 逢人配的使用方式（未使用百搭时为空数组） */
  readonly wildAssignments: readonly WildAssignment[];
}
