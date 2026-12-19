/**
 * 极简规则 Bot（第二阶段用于全流程仿真，后续阶段可被更强 AI 替换）
 *
 * 行为规则：
 * - 领出：打出手里最小的单张或对子（同点数优先出对子；同点数同等条件下不浪费逢人配）
 * - 跟牌：在手里搜寻能大过桌面的最小合法牌型（同牌型优先，可用逢人配补齐）；
 *        若没有同牌型可压，不轻易动炸弹（只有能一手走完时才出炸弹），否则选择 Pass
 * - 上一手是炸弹时：寻找能压过的最小炸弹，没有则 Pass
 */

import {
  BIG_JOKER_VALUE,
  BOMB_TIER,
  NORMAL_RANKS,
  SMALL_JOKER_VALUE,
  SUITS,
} from './types';
import type {
  BombTierValue,
  Card,
  EvaluatedHand,
  Level,
  NormalRank,
  PatternKind,
  Rank,
} from './types';
import { MAX_BOMB_SIZE, MIN_BOMB_SIZE, effectiveRankValue, isWildCard } from './CardEvaluator';
import type { GameRound } from './GameRound';

// ---------------------------------------------------------------------------
// 决策输入输出
// ---------------------------------------------------------------------------

export interface BotContext {
  /** 自己的手牌 */
  readonly hand: readonly Card[];
  /** 当前所打级数 */
  readonly level: Level;
  /** 桌面当前最大牌型；null 表示轮到自己领出 */
  readonly lastPlay: EvaluatedHand | null;
}

export type BotDecision =
  | { readonly type: 'play'; readonly cards: readonly Card[] }
  | { readonly type: 'pass' };

const PASS_DECISION: BotDecision = { type: 'pass' };

/** 候选出牌：一组可以打出的牌及其比较用信息 */
interface Candidate {
  readonly cards: readonly Card[];
  /** 比较用有效点数（与 EvaluatedHand.value 一致） */
  readonly value: number;
  /** 炸弹等级；非炸弹为 BOMB_TIER.NONE */
  readonly tier: BombTierValue;
  /** 使用的逢人配张数 */
  readonly wildsUsed: number;
  /** 点数类牌型（对子 / 三张）的主点数，用于三带二去重 */
  readonly rank?: Rank;
}

// ---------------------------------------------------------------------------
// 手牌画像
// ---------------------------------------------------------------------------

interface HandProfile {
  readonly level: Level;
  readonly hand: readonly Card[];
  readonly wilds: Card[];
  readonly byRank: Map<NormalRank, Card[]>;
  readonly smallJokers: Card[];
  readonly bigJokers: Card[];
}

function profileHand(hand: readonly Card[], level: Level): HandProfile {
  const wilds: Card[] = [];
  const byRank = new Map<NormalRank, Card[]>();
  const smallJokers: Card[] = [];
  const bigJokers: Card[] = [];

  for (const card of hand) {
    if (isWildCard(card, level)) {
      wilds.push(card);
    } else if (card.rank === 'smallJoker') {
      smallJokers.push(card);
    } else if (card.rank === 'bigJoker') {
      bigJokers.push(card);
    } else {
      const group = byRank.get(card.rank) ?? [];
      group.push(card);
      byRank.set(card.rank, group);
    }
  }
  return { level, hand, wilds, byRank, smallJokers, bigJokers };
}

/** 序列位置 → 点数（1 与 14 为 A） */
function seqRank(value: number): NormalRank {
  if (value === 1 || value === 14) return 'A';
  return NORMAL_RANKS[value - 2];
}

function sameRankBombTier(size: number): BombTierValue {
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

// ---------------------------------------------------------------------------
// 各类牌型的候选生成
// ---------------------------------------------------------------------------

function singleCandidates(profile: HandProfile): Candidate[] {
  return profile.hand.map((card) => ({
    cards: [card],
    value: effectiveRankValue(card.rank, profile.level),
    tier: BOMB_TIER.NONE,
    wildsUsed: isWildCard(card, profile.level) ? 1 : 0,
  }));
}

function pairCandidates(profile: HandProfile): Candidate[] {
  const result: Candidate[] = [];
  const w = profile.wilds.length;
  for (const [rank, group] of profile.byRank) {
    if (group.length >= 2) {
      result.push({
        cards: group.slice(0, 2),
        value: effectiveRankValue(rank, profile.level),
        tier: BOMB_TIER.NONE,
        wildsUsed: 0,
        rank,
      });
    } else if (w >= 1) {
      result.push({
        cards: [group[0], profile.wilds[0]],
        value: effectiveRankValue(rank, profile.level),
        tier: BOMB_TIER.NONE,
        wildsUsed: 1,
        rank,
      });
    }
  }
  if (w >= 2) {
    result.push({
      cards: profile.wilds.slice(0, 2),
      value: effectiveRankValue(profile.level, profile.level),
      tier: BOMB_TIER.NONE,
      wildsUsed: 2,
      rank: profile.level,
    });
  }
  if (profile.smallJokers.length >= 2) {
    result.push({
      cards: profile.smallJokers.slice(0, 2),
      value: SMALL_JOKER_VALUE,
      tier: BOMB_TIER.NONE,
      wildsUsed: 0,
      rank: 'smallJoker',
    });
  }
  if (profile.bigJokers.length >= 2) {
    result.push({
      cards: profile.bigJokers.slice(0, 2),
      value: BIG_JOKER_VALUE,
      tier: BOMB_TIER.NONE,
      wildsUsed: 0,
      rank: 'bigJoker',
    });
  }
  return result;
}

function tripleCandidates(profile: HandProfile): Candidate[] {
  const result: Candidate[] = [];
  const w = profile.wilds.length;
  for (const [rank, group] of profile.byRank) {
    if (group.length >= 3) {
      result.push({
        cards: group.slice(0, 3),
        value: effectiveRankValue(rank, profile.level),
        tier: BOMB_TIER.NONE,
        wildsUsed: 0,
        rank,
      });
    } else {
      const need = 3 - group.length;
      if (need <= w) {
        result.push({
          cards: [...group, ...profile.wilds.slice(0, need)],
          value: effectiveRankValue(rank, profile.level),
          tier: BOMB_TIER.NONE,
          wildsUsed: need,
          rank,
        });
      }
    }
  }
  return result;
}

/** 合并两个候选（按逢人配总用量分配百搭；去除非百搭的重复引用由不同点数保证） */
function mergeCandidates(
  first: Candidate,
  second: Candidate,
  profile: HandProfile,
  value: number,
  rank?: Rank,
): Candidate {
  const naturals = [...first.cards, ...second.cards].filter(
    (card) => !isWildCard(card, profile.level),
  );
  const wildsUsed = first.wildsUsed + second.wildsUsed;
  return {
    cards: [...naturals, ...profile.wilds.slice(0, wildsUsed)],
    value,
    tier: BOMB_TIER.NONE,
    wildsUsed,
    rank,
  };
}

function fullHouseCandidates(profile: HandProfile): Candidate[] {
  const triples = tripleCandidates(profile);
  const pairs = pairCandidates(profile);
  const maxWilds = profile.wilds.length;
  const result: Candidate[] = [];
  for (const triple of triples) {
    for (const pair of pairs) {
      if (triple.rank === pair.rank) continue; // 同点数 5 张是炸弹，不是三带二
      if (triple.wildsUsed + pair.wildsUsed > maxWilds) continue;
      // 对子由两张逢人配构成时，三张 + 两张逢人配的最强解释是 5 张炸弹，禁止降级成三带二
      if (pair.wildsUsed === 2) continue;
      result.push(mergeCandidates(triple, pair, profile, triple.value, triple.rank));
    }
  }
  return result;
}

/**
 * 普通顺子候选不得输出“本身构成同花顺”的牌组：
 * 窗口内自然牌全部同花色（或自然牌 ≤ 1 张，其余由逢人配补齐）时，
 * 该组牌只能作为同花顺炸弹，不能降级成普通顺子。
 */
function formsStraightFlush(picked: readonly Card[]): boolean {
  if (picked.length <= 1) return true;
  const suit = picked[0].suit;
  if (suit === null) return false;
  return picked.every((card) => card.suit === suit);
}

function straightCandidates(profile: HandProfile): Candidate[] {
  const result: Candidate[] = [];
  const w = profile.wilds.length;
  for (let start = 1; start <= 10; start += 1) {
    const picked: Card[] = [];
    let missing = 0;
    for (let value = start; value < start + 5; value += 1) {
      const group = profile.byRank.get(seqRank(value));
      if (group && group.length > 0) picked.push(group[0]);
      else missing += 1;
    }
    if (missing <= w && !formsStraightFlush(picked)) {
      result.push({
        cards: [...picked, ...profile.wilds.slice(0, missing)],
        value: start + 4,
        tier: BOMB_TIER.NONE,
        wildsUsed: missing,
      });
    }
  }
  return result;
}

function consecutivePairsCandidates(profile: HandProfile): Candidate[] {
  const result: Candidate[] = [];
  const w = profile.wilds.length;
  for (let start = 1; start <= 12; start += 1) {
    const picked: Card[] = [];
    let missing = 0;
    for (let value = start; value < start + 3; value += 1) {
      const group = profile.byRank.get(seqRank(value)) ?? [];
      const take = Math.min(2, group.length);
      picked.push(...group.slice(0, take));
      missing += 2 - take;
    }
    if (missing <= w) {
      result.push({
        cards: [...picked, ...profile.wilds.slice(0, missing)],
        value: start + 2,
        tier: BOMB_TIER.NONE,
        wildsUsed: missing,
      });
    }
  }
  return result;
}

function steelPlateCandidates(profile: HandProfile): Candidate[] {
  const result: Candidate[] = [];
  const w = profile.wilds.length;
  for (let start = 1; start <= 13; start += 1) {
    const picked: Card[] = [];
    let missing = 0;
    for (let value = start; value < start + 2; value += 1) {
      const group = profile.byRank.get(seqRank(value)) ?? [];
      const take = Math.min(3, group.length);
      picked.push(...group.slice(0, take));
      missing += 3 - take;
    }
    if (missing <= w) {
      result.push({
        cards: [...picked, ...profile.wilds.slice(0, missing)],
        value: start + 1,
        tier: BOMB_TIER.NONE,
        wildsUsed: missing,
      });
    }
  }
  return result;
}

function bombCandidates(profile: HandProfile): Candidate[] {
  const result: Candidate[] = [];
  const w = profile.wilds.length;

  // 普通炸弹：4 - 8 张同点数（可用逢人配补齐）
  for (const [rank, group] of profile.byRank) {
    const maxSize = Math.min(MAX_BOMB_SIZE, group.length + w);
    for (let size = MIN_BOMB_SIZE; size <= maxSize; size += 1) {
      const naturalUsed = Math.min(group.length, size);
      const wildsUsed = size - naturalUsed;
      if (wildsUsed > w) continue;
      result.push({
        cards: [...group.slice(0, naturalUsed), ...profile.wilds.slice(0, wildsUsed)],
        value: effectiveRankValue(rank, profile.level),
        tier: sameRankBombTier(size),
        wildsUsed,
      });
    }
  }

  // 同花顺炸弹
  for (const suit of SUITS) {
    for (let start = 1; start <= 10; start += 1) {
      const picked: Card[] = [];
      let missing = 0;
      for (let value = start; value < start + 5; value += 1) {
        const card = (profile.byRank.get(seqRank(value)) ?? []).find((item) => item.suit === suit);
        if (card) picked.push(card);
        else missing += 1;
      }
      if (missing <= w) {
        result.push({
          cards: [...picked, ...profile.wilds.slice(0, missing)],
          value: start + 4,
          tier: BOMB_TIER.STRAIGHT_FLUSH,
          wildsUsed: missing,
        });
      }
    }
  }

  // 天王炸
  if (profile.smallJokers.length >= 2 && profile.bigJokers.length >= 2) {
    result.push({
      cards: [
        profile.smallJokers[0],
        profile.smallJokers[1],
        profile.bigJokers[0],
        profile.bigJokers[1],
      ],
      value: BIG_JOKER_VALUE,
      tier: BOMB_TIER.JOKER,
      wildsUsed: 0,
    });
  }

  return result;
}

function nonBombCandidatesOfKind(kind: PatternKind, profile: HandProfile): Candidate[] {
  switch (kind) {
    case 'single':
      return singleCandidates(profile);
    case 'pair':
      return pairCandidates(profile);
    case 'triple':
      return tripleCandidates(profile);
    case 'fullHouse':
      return fullHouseCandidates(profile);
    case 'straight':
      return straightCandidates(profile);
    case 'consecutivePairs':
      return consecutivePairsCandidates(profile);
    case 'steelPlate':
      return steelPlateCandidates(profile);
    default:
      return [];
  }
}

// ---------------------------------------------------------------------------
// 决策逻辑
// ---------------------------------------------------------------------------

/** 候选炸弹能否压过上一手炸弹 */
function bombBeats(previous: EvaluatedHand, bomb: Candidate): boolean {
  if (bomb.tier > previous.bombTier) return true;
  return bomb.tier === previous.bombTier && bomb.value > previous.value;
}

/**
 * 从候选中选出“最划算”的一手：
 * 1. 能一手走完（牌数等于手牌数）的优先；
 * 2. 其次按 炸弹等级 → 点数 → 逢人配用量 从小到大。
 */
function chooseBest(candidates: readonly Candidate[], handSize: number): Candidate | null {
  if (candidates.length === 0) return null;
  const sorted = [...candidates].sort((a, b) => {
    const aOut = a.cards.length === handSize ? 0 : 1;
    const bOut = b.cards.length === handSize ? 0 : 1;
    if (aOut !== bOut) return aOut - bOut;
    if (a.tier !== b.tier) return a.tier - b.tier;
    if (a.value !== b.value) return a.value - b.value;
    return a.wildsUsed - b.wildsUsed;
  });
  return sorted[0];
}

function decideLead(hand: readonly Card[], level: Level): BotDecision {
  const profile = profileHand(hand, level);
  const candidates = [...singleCandidates(profile), ...pairCandidates(profile)];
  candidates.sort((a, b) => {
    if (a.value !== b.value) return a.value - b.value;
    if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
    // 同点数优先出对子（一次多走一张）
    return b.cards.length - a.cards.length;
  });
  const best = candidates[0];
  return best ? { type: 'play', cards: best.cards } : PASS_DECISION;
}

function decideFollow(hand: readonly Card[], level: Level, lastPlay: EvaluatedHand): BotDecision {
  const profile = profileHand(hand, level);
  const handSize = hand.length;

  if (lastPlay.bombTier > BOMB_TIER.NONE) {
    // 上一手是炸弹：寻找能压过的最小炸弹
    const bombs = bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb));
    const best = chooseBest(bombs, handSize);
    return best ? { type: 'play', cards: best.cards } : PASS_DECISION;
  }

  // 上一手是非炸弹：优先用同牌型压过的最小牌
  const sameKind = nonBombCandidatesOfKind(lastPlay.kind, profile).filter(
    (candidate) => candidate.value > lastPlay.value,
  );
  const follow = chooseBest(sameKind, handSize);
  if (follow) return { type: 'play', cards: follow.cards };

  // 同牌型压不了：不划算（会浪费炸弹）则 Pass；只有能一手走完时才动炸弹
  const finishingBombs = bombCandidates(profile).filter(
    (bomb) => bomb.cards.length === handSize && bombBeats(lastPlay, bomb),
  );
  const bomb = chooseBest(finishingBombs, handSize);
  return bomb ? { type: 'play', cards: bomb.cards } : PASS_DECISION;
}

/**
 * 纯函数形式的 Bot 决策：根据手牌、级数与桌面最大牌型返回决策。
 */
export function decideBasicBot(context: BotContext): BotDecision {
  const { hand, level, lastPlay } = context;
  if (hand.length === 0) return PASS_DECISION;
  if (!lastPlay) return decideLead(hand, level);
  return decideFollow(hand, level, lastPlay);
}

/**
 * 极简规则 Bot：可直接对 GameRound 行动（takeTurn），也可只做决策（decide）。
 */
export class BasicBot {
  readonly name: string;

  constructor(name = '极简 Bot') {
    this.name = name;
  }

  /** 观察当前牌局并给出决策（不修改牌局） */
  decide(round: GameRound): BotDecision {
    const seat = round.currentTurn;
    return decideBasicBot({
      hand: round.handOf(seat),
      level: round.level,
      lastPlay: round.lastValidMove,
    });
  }

  /** 在牌局中执行一次自己的回合（出牌或 Pass） */
  takeTurn(round: GameRound): BotDecision {
    const decision = this.decide(round);
    const seat = round.currentTurn;
    if (decision.type === 'play') {
      round.play(seat, decision.cards);
    } else {
      round.pass(seat);
    }
    return decision;
  }
}
