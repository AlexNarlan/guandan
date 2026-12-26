/**
 * 掼蛋牌型识别与大小比较引擎
 *
 * 设计要点：
 * 1. 逢人配（红桃级牌）在判定时枚举所有合法解释，例如打 5 时的红桃 5 既可以当黑桃 10 补齐
 *    同花顺，也可以当 6 补齐连对 / 钢板 / 炸弹。evaluateAll() 返回合法解释（按牌力从强到弱排序；
 *    若存在炸弹类解释则只保留炸弹类解释），evaluate() 返回其中最强的一个；evaluateAs() 可指定牌型解释。
 * 2. 逢人配永远不能当作大小王：因此 4 张王的天王炸必须由 2 小王 + 2 大王组成，百搭无法补齐；
 *    对子可以是两张相同的王，但百搭不能参与王的对子 / 三张。
 * 3. 牌型大小：
 *    - 非炸弹：同牌型同张数比较有效点数（级牌 15 > A 14 > ... > 2）；
 *    - 连续牌型（顺子 / 连对 / 钢板 / 同花顺）：比较序列最大牌的自然点数，
 *      A 可作 1（A2345、AA2233、AAA222 为最小）或作 14（10JQKA、QQKKAA、KKKAAA 为最大），
 *      级牌在连续牌型中按自然点数参与比较；
 *    - 炸弹：4 张炸 < 5 张炸 < 同花顺 < 6 张炸 < 7 张炸 < 8 张炸 < 9 张炸 < 10 张炸 < 天王炸，
 *      同级炸弹再比较点数（同花顺比较序列最大牌）。
 * 4. 禁止炸弹降级：只要一组牌存在炸弹 / 同花顺 / 天王炸解释（bombTier > 0），
 *    evaluateAll 只保留炸弹类解释，绝不允许再把同一组牌降级解释为普通非炸弹牌型
 *    （例如 ♠10 ♠J ♠Q ♠K ♥2 永远只能是同花顺炸弹，不能作为普通顺子打出）。
 * 5. 同牌型多种逢人配替换时永远向上取最大有效点数（evaluateAll 已按牌力从强到弱排序，
 *    取第一个即最大解释）。
 */

import {
  BIG_JOKER_VALUE,
  BOMB_TIER,
  LEVEL_CARD_VALUE,
  NORMAL_RANKS,
  SMALL_JOKER_VALUE,
  WILD_SUIT,
} from './types';
import type {
  BombTierValue,
  Card,
  EvaluatedHand,
  JokerRank,
  Level,
  NormalRank,
  PatternKind,
  Rank,
  Suit,
  WildAssignment,
} from './types';

/** 普通炸弹张数范围（8 张自然牌 + 2 张逢人配 = 10 张） */
export const MIN_BOMB_SIZE = 4;
export const MAX_BOMB_SIZE = 10;
/** 一手合法牌的最大张数（10 张炸弹）；超过的一律非法 */
export const MAX_HAND_SIZE = MAX_BOMB_SIZE;

/** 顺子固定 5 张；A 可作 1（A2345）或 14（10JQKA） */
const STRAIGHT_WINDOW = 5;
/** 连对（木板）固定 3 连对 */
const CONSECUTIVE_PAIRS_WINDOW = 3;
/** 钢板固定 2 连三张 */
const STEEL_PLATE_WINDOW = 2;

/** 序列位置范围：1 表示 A 作 1，14 表示 A 作 14，其余同自然点数 */
const SEQ_MIN_VALUE = 1;
const SEQ_MAX_VALUE = 14;

// ---------------------------------------------------------------------------
// 基础工具函数
// ---------------------------------------------------------------------------

export function isJokerRank(rank: Rank): rank is JokerRank {
  return rank === 'smallJoker' || rank === 'bigJoker';
}

export function isJokerCard(card: Card): boolean {
  return card.suit === null || isJokerRank(card.rank);
}

/** 是否为逢人配（红桃级牌，且不能是王） */
export function isWildCard(card: Card, level: Level): boolean {
  return card.suit === WILD_SUIT && card.rank === level && !isJokerRank(card.rank);
}

/** 自然点数：2 → 2，...，10 → 10，J → 11，Q → 12，K → 13，A → 14 */
export function naturalValue(rank: NormalRank): number {
  return NORMAL_RANKS.indexOf(rank) + 2;
}

/**
 * 点数类牌型的比较值：级牌 15（高于 A），小王 16，大王 17，其余取自然点数
 */
export function effectiveRankValue(rank: Rank, level: Level): number {
  if (rank === 'smallJoker') return SMALL_JOKER_VALUE;
  if (rank === 'bigJoker') return BIG_JOKER_VALUE;
  if (rank === level) return LEVEL_CARD_VALUE;
  return naturalValue(rank);
}

/** 序列位置 → 点数（1 与 14 都表示 A） */
function seqValueToRank(value: number): NormalRank {
  if (value === SEQ_MIN_VALUE || value === SEQ_MAX_VALUE) return 'A';
  return NORMAL_RANKS[value - 2];
}

/** 点数在连续牌型中可占据的序列位置（只有 A 有两个位置：1 与 14） */
function sequenceCandidates(rank: NormalRank): number[] {
  if (rank === 'A') return [SEQ_MIN_VALUE, SEQ_MAX_VALUE];
  return [naturalValue(rank)];
}

function countRanks(cards: readonly Card[]): Map<Rank, number> {
  const counts = new Map<Rank, number>();
  for (const card of cards) {
    counts.set(card.rank, (counts.get(card.rank) ?? 0) + 1);
  }
  return counts;
}

interface WildNeed {
  readonly rank: NormalRank;
  readonly count: number;
  readonly suit: Suit | null;
}

/**
 * 按顺序把逢人配分配到各个缺口。
 * 调用方保证 wilds.length 恰好等于所有 need.count 之和。
 */
function distributeWilds(wilds: readonly Card[], needs: readonly WildNeed[]): WildAssignment[] {
  const assignments: WildAssignment[] = [];
  let index = 0;
  for (const need of needs) {
    for (let i = 0; i < need.count; i += 1) {
      assignments.push({ card: wilds[index], asRank: need.rank, asSuit: need.suit });
      index += 1;
    }
  }
  return assignments;
}

function bombTierForSize(length: number): BombTierValue {
  switch (length) {
    case 4:
      return BOMB_TIER.FOUR;
    case 5:
      return BOMB_TIER.FIVE;
    case 6:
      return BOMB_TIER.SIX;
    case 7:
      return BOMB_TIER.SEVEN;
    case 8:
      return BOMB_TIER.EIGHT;
    case 9:
      return BOMB_TIER.NINE;
    case 10:
      return BOMB_TIER.TEN;
    default:
      return BOMB_TIER.NONE;
  }
}

// ---------------------------------------------------------------------------
// 各类牌型判定
// ---------------------------------------------------------------------------

/** 单张：任何一张牌都是合法单张（含逢人配本身、大小王） */
function evaluateSingle(card: Card, level: Level): EvaluatedHand {
  return {
    kind: 'single',
    cards: [card],
    length: 1,
    mainRank: card.rank,
    value: effectiveRankValue(card.rank, level),
    bombTier: BOMB_TIER.NONE,
    wildAssignments: [],
  };
}

/**
 * 同点数牌型：对子（2 张）、三张（3 张）、普通炸弹（4 - 10 张）。
 *
 * 规则：
 * - 非百搭牌必须全部同点数；若有王参与，则只能是不含百搭的两张相同王组成对子
 *   （百搭不能当作王，王也不能组成三张 / 普通炸弹）；
 * - 若全部是逢人配，则按级牌本身成牌（如打 5 时两张红桃 5 是级牌对子）。
 */
function buildSameRankHand(
  kind: 'pair' | 'triple' | 'bomb',
  cards: readonly Card[],
  others: readonly Card[],
  wilds: readonly Card[],
  level: Level,
): EvaluatedHand[] {
  const length = cards.length;
  const bombTier: BombTierValue = kind === 'bomb' ? bombTierForSize(length) : BOMB_TIER.NONE;

  const make = (
    mainRank: Rank,
    value: number,
    wildAssignments: readonly WildAssignment[],
  ): EvaluatedHand => ({
    kind,
    cards: [...cards],
    length,
    mainRank,
    value,
    bombTier,
    wildAssignments,
  });

  if (others.length === 0) {
    // 全部是红桃级牌：本身即级牌对子 / 三张 / 炸弹
    return [make(level, LEVEL_CARD_VALUE, [])];
  }

  const firstRank = others[0].rank;
  if (!others.every((card) => card.rank === firstRank)) return [];

  if (isJokerRank(firstRank)) {
    // 王只能在不使用百搭时组成“相同的两张王”的对子
    if (kind !== 'pair' || wilds.length > 0) return [];
    return [make(firstRank, effectiveRankValue(firstRank, level), [])];
  }

  return [
    make(
      firstRank,
      effectiveRankValue(firstRank, level),
      distributeWilds(wilds, [{ rank: firstRank, count: wilds.length, suit: null }]),
    ),
  ];
}

/**
 * 三带二（恰好 5 张）：三张 + 一对，比较“三张”的点数。
 * 对子可以是两张相同的王，但逢人配不能当作王。
 */
function evaluateFullHouse(
  cards: readonly Card[],
  others: readonly Card[],
  wilds: readonly Card[],
  level: Level,
): EvaluatedHand[] {
  const counts = countRanks(others);
  const wildCount = wilds.length;
  const pairRanks: Rank[] = ['smallJoker', 'bigJoker', ...NORMAL_RANKS];
  const results: EvaluatedHand[] = [];

  for (const tripleRank of NORMAL_RANKS) {
    for (const pairRank of pairRanks) {
      if (tripleRank === pairRank) continue; // 同点数 5 张属于炸弹，不是三带二

      let valid = true;
      for (const rank of counts.keys()) {
        if (rank !== tripleRank && rank !== pairRank) {
          valid = false;
          break;
        }
      }
      if (!valid) continue;

      const tripleHave = counts.get(tripleRank) ?? 0;
      const pairHave = counts.get(pairRank) ?? 0;
      if (tripleHave > 3 || pairHave > 2) continue;

      // 对子必须有“原型”：由真实牌构成，或由百搭按自身级牌补成（如 333 + 两张红桃 5 = 333 带 55）。
      // 避免“对子可以任意指定点数”产生大量等价解释；全同点数的 5 张牌只按炸弹解释。
      if (pairHave === 0 && pairRank !== level) continue;

      const tripleNeed = 3 - tripleHave;
      const pairNeed = 2 - pairHave;

      const needs: WildNeed[] = [];
      if (tripleNeed > 0) needs.push({ rank: tripleRank, count: tripleNeed, suit: null });
      if (pairNeed > 0) {
        // 逢人配不能当作王：王对子必须由两张真王组成
        if (isJokerRank(pairRank)) continue;
        needs.push({ rank: pairRank, count: pairNeed, suit: null });
      }
      if (tripleNeed + pairNeed !== wildCount) continue;

      results.push({
        kind: 'fullHouse',
        cards: [...cards],
        length: 5,
        mainRank: tripleRank,
        value: effectiveRankValue(tripleRank, level),
        bombTier: BOMB_TIER.NONE,
        wildAssignments: distributeWilds(wilds, needs),
      });
    }
  }

  return results;
}

interface SequenceRule {
  readonly kind: 'straight' | 'consecutivePairs' | 'steelPlate' | 'straightFlush';
  /** 连续的点数个数：顺子 5、连对 3、钢板 2 */
  readonly windowLength: number;
  /** 每个点数所需张数：顺子 1、连对 2、钢板 3 */
  readonly copiesPerRank: number;
  /** 是否要求同花（仅同花顺） */
  readonly sameSuit: boolean;
  readonly bombTier: BombTierValue;
}

const STRAIGHT_RULE: SequenceRule = {
  kind: 'straight',
  windowLength: STRAIGHT_WINDOW,
  copiesPerRank: 1,
  sameSuit: false,
  bombTier: BOMB_TIER.NONE,
};

const STRAIGHT_FLUSH_RULE: SequenceRule = {
  kind: 'straightFlush',
  windowLength: STRAIGHT_WINDOW,
  copiesPerRank: 1,
  sameSuit: true,
  bombTier: BOMB_TIER.STRAIGHT_FLUSH,
};

const CONSECUTIVE_PAIRS_RULE: SequenceRule = {
  kind: 'consecutivePairs',
  windowLength: CONSECUTIVE_PAIRS_WINDOW,
  copiesPerRank: 2,
  sameSuit: false,
  bombTier: BOMB_TIER.NONE,
};

const STEEL_PLATE_RULE: SequenceRule = {
  kind: 'steelPlate',
  windowLength: STEEL_PLATE_WINDOW,
  copiesPerRank: 3,
  sameSuit: false,
  bombTier: BOMB_TIER.NONE,
};

/**
 * 连续牌型通用判定：顺子 / 连对 / 钢板 / 同花顺。
 * 枚举所有可能的连续窗口（A 可作 1 或 14），用逢人配补齐缺口。
 */
function buildSequenceHands(
  rule: SequenceRule,
  cards: readonly Card[],
  others: readonly Card[],
  wilds: readonly Card[],
  level: Level,
): EvaluatedHand[] {
  // 连续牌型不含王
  if (others.some((card) => isJokerRank(card.rank))) return [];

  const totalCards = rule.windowLength * rule.copiesPerRank;
  if (cards.length !== totalCards) return [];

  // 同花顺：所有非百搭牌必须同一花色；百搭可以补成任意花色
  let flushSuit: Suit | null = null;
  if (rule.sameSuit) {
    const suits = new Set<Suit>();
    for (const card of others) {
      if (card.suit !== null) suits.add(card.suit);
    }
    if (suits.size > 1) return [];
    flushSuit = suits.size === 1 ? [...suits][0] : WILD_SUIT;
  }

  const results: EvaluatedHand[] = [];
  const maxStart = SEQ_MAX_VALUE - rule.windowLength + 1;

  for (let start = SEQ_MIN_VALUE; start <= maxStart; start += 1) {
    const end = start + rule.windowLength - 1;
    const have = new Map<number, number>();
    let valid = true;

    for (const card of others) {
      // 王已在上面排除，此处必为普通点数
      const rank = card.rank as NormalRank;
      // 任意长度的窗口都不可能同时包含 1 和 14，故每张牌至多落在一个位置
      const candidates = sequenceCandidates(rank).filter((value) => value >= start && value <= end);
      if (candidates.length !== 1) {
        valid = false;
        break;
      }
      const value = candidates[0];
      const count = (have.get(value) ?? 0) + 1;
      if (count > rule.copiesPerRank) {
        valid = false;
        break;
      }
      have.set(value, count);
    }
    if (!valid) continue;

    const needs: WildNeed[] = [];
    let missing = 0;
    let wildPairInvalid = false;
    for (let value = start; value <= end; value += 1) {
      const deficit = rule.copiesPerRank - (have.get(value) ?? 0);
      if (deficit > 0) {
        const neededRank = seqValueToRank(value);
        // 逢人配不能凭空组成任意点数的对子：连对中某点数没有自然牌时，
        // 只有该点数本身就是当前级牌（两逢人配可组成级牌对）才合法。
        if (rule.kind === 'consecutivePairs' && deficit === 2 && neededRank !== level) {
          wildPairInvalid = true;
          break;
        }
        missing += deficit;
        needs.push({
          rank: neededRank,
          count: deficit,
          suit: rule.sameSuit ? flushSuit : null,
        });
      }
    }
    if (wildPairInvalid) continue;
    if (missing !== wilds.length) continue;

    results.push({
      kind: rule.kind,
      cards: [...cards],
      length: totalCards,
      mainRank: seqValueToRank(end),
      value: end,
      bombTier: rule.bombTier,
      wildAssignments: distributeWilds(wilds, needs),
    });
  }

  return results;
}

/**
 * 天王炸：恰好 4 张王（2 小王 + 2 大王）。
 * 逢人配不能当作王，因此带红桃级牌的组合不是天王炸。
 */
function evaluateJokerBomb(cards: readonly Card[]): EvaluatedHand[] {
  if (cards.length !== 4) return [];
  const counts = countRanks(cards);
  if (counts.size !== 2) return [];
  if (counts.get('smallJoker') !== 2 || counts.get('bigJoker') !== 2) return [];
  return [
    {
      kind: 'jokerBomb',
      cards: [...cards],
      length: 4,
      mainRank: 'bigJoker',
      value: BIG_JOKER_VALUE,
      bombTier: BOMB_TIER.JOKER,
      wildAssignments: [],
    },
  ];
}

// ---------------------------------------------------------------------------
// 牌力排序（逢人配多重解释的最优选择）
// ---------------------------------------------------------------------------

/**
 * 牌型等级（仅用于“同炸弹等级 + 同有效点数”时的稳定排序兜底）。
 * 炸弹等级仍以 BOMB_TIER 为准（4炸 < 5炸 < 同花顺 < 6炸 < 7炸 < 8炸 < 天王炸），
 * 这里只在非炸弹之间（如钢板 vs 三连对）给出与智能提示一致的牌型强弱顺序。
 */
const PATTERN_KIND_RANK: Record<PatternKind, number> = {
  single: 0,
  pair: 1,
  triple: 2,
  fullHouse: 3,
  straight: 4,
  consecutivePairs: 5,
  steelPlate: 6,
  bomb: 7,
  straightFlush: 8,
  jokerBomb: 9,
};

/**
 * 逢人配多重解释的牌力比较：
 * 1. 先比炸弹等级（牌型等级），如 同花顺 > 5 张炸 > 三带二；
 * 2. 同等级再比有效点数（如 10JQKA 顺子 > 9-K 顺子、AAA带KK > KKK带AA）；
 * 3. 炸弹等级与点数均相同时，按牌型等级兜底，保证排序结果确定且“最强解释”始终在最前。
 */
function compareEvaluatedStrength(a: EvaluatedHand, b: EvaluatedHand): number {
  if (a.bombTier !== b.bombTier) return b.bombTier - a.bombTier;
  if (a.value !== b.value) return b.value - a.value;
  return PATTERN_KIND_RANK[b.kind] - PATTERN_KIND_RANK[a.kind];
}

// ---------------------------------------------------------------------------
// 对外 API
// ---------------------------------------------------------------------------

/**
 * 判定一组牌的全部合法解释（穷举所有逢人配替换方案），按牌力从强到弱排序。
 * 每个牌型判定函数都会枚举所有可能的解释：
 * - 对子 / 三张 / 炸弹 / 三带二：确定三张与对子点数，逢人配补足缺口；
 * - 顺子 / 同花顺：枚举 A2345 ~ 10JQKA 全部 10 个窗口；
 * - 连对 / 钢板：枚举全部连续窗口（A 可作 1 或 14）。
 * 多种解释并存的典型牌例：
 * - ♠10 ♠J ♠Q ♠K + ♥2(逢人配) → 既能当 9-K 也能当 10-A，取 10JQKA 同花顺；
 * - AA + KK + 逢人配 → 既能当 AAA 带 KK 也能当 KKK 带 AA，取 AAA 带 KK；
 * - 2 3 4 5 + 逢人配 → 既能当 A2345 也能当 23456，取 23456；
 * - 同花顺与普通顺子并存时只保留同花顺炸弹解释（禁止炸弹降级）。
 * 无法组成任何合法牌型时返回空数组。
 */
export function evaluateAll(
  cards: readonly Card[],
  level: Level,
  options: { readonly keepNonBomb?: boolean } = {},
): EvaluatedHand[] {
  if (cards.length === 0 || cards.length > MAX_HAND_SIZE) return [];
  // 同一张牌不能重复使用
  if (new Set(cards.map((card) => card.id)).size !== cards.length) return [];

  const wilds = cards.filter((card) => isWildCard(card, level));
  const others = cards.filter((card) => !isWildCard(card, level));
  const results: EvaluatedHand[] = [];

  switch (cards.length) {
    case 1:
      results.push(evaluateSingle(cards[0], level));
      break;
    case 2:
      results.push(...buildSameRankHand('pair', cards, others, wilds, level));
      break;
    case 3:
      results.push(...buildSameRankHand('triple', cards, others, wilds, level));
      break;
    case 4:
      results.push(...evaluateJokerBomb(cards));
      results.push(...buildSameRankHand('bomb', cards, others, wilds, level));
      break;
    case 5:
      results.push(...buildSameRankHand('bomb', cards, others, wilds, level));
      results.push(...evaluateFullHouse(cards, others, wilds, level));
      results.push(...buildSequenceHands(STRAIGHT_RULE, cards, others, wilds, level));
      results.push(...buildSequenceHands(STRAIGHT_FLUSH_RULE, cards, others, wilds, level));
      break;
    case 6:
      results.push(...buildSameRankHand('bomb', cards, others, wilds, level));
      results.push(...buildSequenceHands(CONSECUTIVE_PAIRS_RULE, cards, others, wilds, level));
      results.push(...buildSequenceHands(STEEL_PLATE_RULE, cards, others, wilds, level));
      break;
    case 7:
    case 8:
    case 9:
    case 10:
      results.push(...buildSameRankHand('bomb', cards, others, wilds, level));
      break;
    default:
      break;
  }

  results.sort(compareEvaluatedStrength);
  // 禁止炸弹降级：只要存在炸弹 / 同花顺 / 天王炸解释，就剔除所有普通非炸弹解释。
  // keepNonBomb 仅供跨引擎兼容层（如 rlcard 允许 888+两张逢人配 同时声明为三带二）解析对端动作类型；
  // 我方核心规则（GameRound / 提示 / AI 决策）始终使用默认的严格口径。
  if (options.keepNonBomb) return results;
  const hasBombInterpretation = results.some((hand) => hand.bombTier > BOMB_TIER.NONE);
  return hasBombInterpretation
    ? results.filter((hand) => hand.bombTier > BOMB_TIER.NONE)
    : results;
}

/** 判定一组牌的最强合法牌型；非法牌型返回 null */
export function evaluate(cards: readonly Card[], level: Level): EvaluatedHand | null {
  return evaluateAll(cards, level)[0] ?? null;
}

/**
 * 按指定牌型判定一组牌（同一组牌有多种解释时，返回该牌型下最强的一种）。
 * 注意：若这组牌的最强合法解释是炸弹 / 同花顺（bombTier > 0），则普通非炸弹牌型解释
 * 已被禁止（evaluateAll 会剔除），此处返回 null，防止同花顺被降级为普通顺子。
 */
export function evaluateAs(
  cards: readonly Card[],
  level: Level,
  kind: PatternKind,
): EvaluatedHand | null {
  return evaluateAll(cards, level).find((hand) => hand.kind === kind) ?? null;
}

/**
 * 按“向上取最大、禁止炸弹降级”的核心规则，选出一组牌对桌面牌型唯一合法的解释：
 * - 最强解释是炸弹 / 同花顺 / 天王炸时，永远按该炸弹解释打出（即使桌面是普通牌型）；
 * - 领出取最强解释（同牌型多种逢人配替换始终取有效点数最大者）；
 * - 跟牌只允许同牌型且能压过桌面的解释，并在其中取有效点数最大者；
 * - 无法压过桌面 / 不属于任何合法牌型时返回 null。
 */
export function selectPlayInterpretation(
  cards: readonly Card[],
  level: Level,
  previous: EvaluatedHand | null,
): EvaluatedHand | null {
  const all = evaluateAll(cards, level);
  if (all.length === 0) return null;
  const strongest = all[0];
  if (strongest.bombTier > BOMB_TIER.NONE) {
    if (previous && !canBeat(strongest, previous)) return null;
    return strongest;
  }
  if (!previous) return strongest;
  if (previous.bombTier > BOMB_TIER.NONE) return null;
  const winners = all.filter(
    (hand) => hand.bombTier === BOMB_TIER.NONE && canBeat(hand, previous),
  );
  if (winners.length === 0) return null;
  // evaluateAll 已按牌力从强到弱排序：第一项即同牌型中有效点数最大的解释
  return winners[0];
}

/**
 * 比较两手牌的大小：
 * - 返回 1 表示 a 大于 b；-1 表示 a 小于 b；0 表示相等；
 * - 返回 null 表示两者无法比较（非炸弹但牌型或张数不同）。
 */
export function compareHands(a: EvaluatedHand, b: EvaluatedHand): -1 | 0 | 1 | null {
  if (a.bombTier !== b.bombTier) return a.bombTier > b.bombTier ? 1 : -1;
  if (a.bombTier > BOMB_TIER.NONE) {
    // 炸弹同级（含天王炸）：比较有效点数
    if (a.value === b.value) return 0;
    return a.value > b.value ? 1 : -1;
  }
  if (a.kind !== b.kind || a.length !== b.length) return null;
  if (a.value === b.value) return 0;
  return a.value > b.value ? 1 : -1;
}

/** 判断 candidate 能否压过 previous（炸弹可压任意非炸弹，天王炸最大） */
export function canBeat(candidate: EvaluatedHand, previous: EvaluatedHand): boolean {
  return compareHands(candidate, previous) === 1;
}

/**
 * 判断一组原始出牌是否存在某种合法解释可以压过上一手牌。
 * 用于跟牌校验：如上一手是三带二，这手牌即使还能解释成炸弹，只要存在更强的三带二解释即可跟牌。
 */
export function canCardsBeat(
  cards: readonly Card[],
  previous: EvaluatedHand,
  level: Level,
): boolean {
  return evaluateAll(cards, level).some((hand) => canBeat(hand, previous));
}
