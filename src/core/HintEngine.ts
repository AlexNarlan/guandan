/**
 * 【提示】引擎：从手牌中检索所有能压过桌面当前最大牌型的合法出牌方案
 *
 * 设计要点：
 * - 只做“候选枚举”，不参与 AI 决策；候选生成按牌型结构（单张 / 对子 / 三张 / 三带二 /
 *   顺子 / 连对 / 钢板 / 炸弹 / 同花顺 / 天王炸）穷举，并用 evaluateAll 做最终合法性校验；
 * - 排序按“代价从低到高”：先常规牌型（单张、对子、顺子等），最后才是炸弹；
 *   同类型内点数越小越优先、使用的逢人配越少越优先；
 * - 对“同牌型 + 同张数 + 同点数”的重复方案去重，避免连续点击提示时反复出现等价的牌。
 */

import { BOMB_TIER, NORMAL_RANKS, SUITS } from './types';
import type { Card, EvaluatedHand, Level, NormalRank, PatternKind, Rank } from './types';
import { MAX_BOMB_SIZE, canBeat, evaluateAll, isWildCard } from './CardEvaluator';
import { describeHand } from './GameRound';

export interface HintPlay {
  /** 推荐打出的牌 */
  readonly cards: readonly Card[];
  /** 与引擎跟牌 / 领出规则一致的解释 */
  readonly hand: EvaluatedHand;
  /** 可读牌型描述（如“顺子 顶 9”） */
  readonly label: string;
  readonly isBomb: boolean;
  /** 这组牌中使用的逢人配张数 */
  readonly wildsUsed: number;
}

interface Profile {
  readonly level: Level;
  readonly hand: readonly Card[];
  readonly wilds: Card[];
  readonly byRank: Map<NormalRank, Card[]>;
  readonly smallJokers: Card[];
  readonly bigJokers: Card[];
}

function profileHand(hand: readonly Card[], level: Level): Profile {
  const wilds: Card[] = [];
  const byRank = new Map<NormalRank, Card[]>();
  const smallJokers: Card[] = [];
  const bigJokers: Card[] = [];
  for (const card of hand) {
    if (isWildCard(card, level)) wilds.push(card);
    else if (card.rank === 'smallJoker') smallJokers.push(card);
    else if (card.rank === 'bigJoker') bigJokers.push(card);
    else {
      const group = byRank.get(card.rank) ?? [];
      group.push(card);
      byRank.set(card.rank, group);
    }
  }
  return { level, hand, wilds, byRank, smallJokers, bigJokers };
}

function seqRank(value: number): NormalRank {
  if (value === 1 || value === 14) return 'A';
  return NORMAL_RANKS[value - 2];
}

/** 同点数牌型的一个零件：真实牌 + 需要的逢人配张数 */
interface RankPart {
  readonly naturals: readonly Card[];
  readonly wildsUsed: number;
  readonly rank: Rank;
}

function pairParts(profile: Profile): RankPart[] {
  const parts: RankPart[] = [];
  for (const [rank, group] of profile.byRank) {
    if (group.length >= 2) parts.push({ naturals: group.slice(0, 2), wildsUsed: 0, rank });
    else if (group.length >= 1 && profile.wilds.length >= 1) {
      parts.push({ naturals: [group[0]], wildsUsed: 1, rank });
    }
  }
  if (profile.wilds.length >= 2) {
    parts.push({ naturals: [], wildsUsed: 2, rank: profile.level });
  }
  if (profile.smallJokers.length >= 2) {
    parts.push({ naturals: profile.smallJokers.slice(0, 2), wildsUsed: 0, rank: 'smallJoker' });
  }
  if (profile.bigJokers.length >= 2) {
    parts.push({ naturals: profile.bigJokers.slice(0, 2), wildsUsed: 0, rank: 'bigJoker' });
  }
  return parts;
}

function tripleParts(profile: Profile): RankPart[] {
  const parts: RankPart[] = [];
  for (const [rank, group] of profile.byRank) {
    const naturals = group.slice(0, 3);
    const wildsUsed = 3 - naturals.length;
    if (wildsUsed <= profile.wilds.length) parts.push({ naturals, wildsUsed, rank });
  }
  if (profile.wilds.length >= 3) {
    parts.push({ naturals: [], wildsUsed: 3, rank: profile.level });
  }
  return parts;
}

/** 生成所有结构上可能的出牌组合（含逢人配补齐），按牌 id 集合去重 */
function collectCombos(profile: Profile): Card[][] {
  const seen = new Set<string>();
  const combos: Card[][] = [];
  const add = (cards: readonly Card[]): void => {
    if (cards.length === 0) return;
    const ids = cards.map((card) => card.id);
    if (new Set(ids).size !== ids.length) return;
    const key = [...ids].sort().join('|');
    if (seen.has(key)) return;
    seen.add(key);
    combos.push([...cards]);
  };
  const wilds = profile.wilds;
  const wildsFor = (count: number): Card[] => wilds.slice(0, count);

  // 单张（任意一张牌都可作为单张）
  for (const card of profile.hand) add([card]);

  // 对子 / 三张
  const pairs = pairParts(profile);
  const triples = tripleParts(profile);
  for (const part of pairs) add([...part.naturals, ...wildsFor(part.wildsUsed)]);
  for (const part of triples) add([...part.naturals, ...wildsFor(part.wildsUsed)]);

  // 三带二
  for (const triple of triples) {
    for (const pair of pairs) {
      if (triple.rank === pair.rank) continue;
      const wildsUsed = triple.wildsUsed + pair.wildsUsed;
      if (wildsUsed > wilds.length) continue;
      add([...triple.naturals, ...pair.naturals, ...wildsFor(wildsUsed)]);
    }
  }

  // 顺子（5 连张，A 可作 1 或 14）
  for (let start = 1; start <= 10; start += 1) {
    const picked: Card[] = [];
    let missing = 0;
    for (let value = start; value < start + 5; value += 1) {
      const group = profile.byRank.get(seqRank(value));
      if (group && group.length > 0) picked.push(group[0]);
      else missing += 1;
    }
    if (missing <= wilds.length) add([...picked, ...wildsFor(missing)]);
  }

  // 连对（3 连对，6 张）
  for (let start = 1; start <= 12; start += 1) {
    const picked: Card[] = [];
    let missing = 0;
    let wildPairInvalid = false;
    for (let value = start; value < start + 3; value += 1) {
      const rank = seqRank(value);
      const group = profile.byRank.get(rank) ?? [];
      const take = Math.min(2, group.length);
      if (take === 0 && rank !== profile.level) {
        // 逢人配不能凭空组成非级牌点数的对子（与引擎 / rlcard 规则一致）
        wildPairInvalid = true;
        break;
      }
      picked.push(...group.slice(0, take));
      missing += 2 - take;
    }
    if (!wildPairInvalid && missing <= wilds.length) {
      add([...picked, ...wildsFor(missing)]);
    }
  }

  // 钢板（2 连三张，6 张）
  for (let start = 1; start <= 13; start += 1) {
    const picked: Card[] = [];
    let missing = 0;
    for (let value = start; value < start + 2; value += 1) {
      const group = profile.byRank.get(seqRank(value)) ?? [];
      const take = Math.min(3, group.length);
      picked.push(...group.slice(0, take));
      missing += 3 - take;
    }
    if (missing <= wilds.length) add([...picked, ...wildsFor(missing)]);
  }

  // 普通炸弹（4 - 10 张同点数，可用逢人配补齐）
  for (const group of profile.byRank.values()) {
    const maxSize = Math.min(MAX_BOMB_SIZE, group.length + wilds.length);
    for (let size = 4; size <= maxSize; size += 1) {
      const naturalUsed = Math.min(group.length, size);
      const wildsUsed = size - naturalUsed;
      if (wildsUsed > wilds.length) continue;
      add([...group.slice(0, naturalUsed), ...wildsFor(wildsUsed)]);
    }
  }
  // 全部由逢人配组成的级牌炸弹
  if (wilds.length >= 4) {
    for (let size = 4; size <= Math.min(MAX_BOMB_SIZE, wilds.length); size += 1) {
      add(wildsFor(size));
    }
  }
  // 天王炸
  if (profile.smallJokers.length >= 2 && profile.bigJokers.length >= 2) {
    add([
      profile.smallJokers[0],
      profile.smallJokers[1],
      profile.bigJokers[0],
      profile.bigJokers[1],
    ]);
  }

  // 同花顺（5 张同花连牌，可用逢人配补齐花色）
  for (const suit of SUITS) {
    for (let start = 1; start <= 10; start += 1) {
      const picked: Card[] = [];
      let missing = 0;
      for (let value = start; value < start + 5; value += 1) {
        const rank = seqRank(value);
        const card = (profile.byRank.get(rank) ?? []).find((item) => item.suit === suit);
        if (card) picked.push(card);
        else missing += 1;
      }
      if (missing <= wilds.length) add([...picked, ...wildsFor(missing)]);
    }
  }

  return combos;
}

const KIND_ORDER: Record<PatternKind, number> = {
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

function comboKey(play: HintPlay): string {
  return `${play.hand.kind}|${play.hand.length}|${play.hand.bombTier}|${play.hand.value}`;
}

/** 代价排序：常规牌型优先，炸弹垫底；同类牌型点数越小越优先 */
function compareHintPlays(a: HintPlay, b: HintPlay): number {
  const aBomb = a.isBomb ? 1 : 0;
  const bBomb = b.isBomb ? 1 : 0;
  if (aBomb !== bBomb) return aBomb - bBomb;
  if (a.hand.bombTier !== b.hand.bombTier) return a.hand.bombTier - b.hand.bombTier;
  if (a.hand.value !== b.hand.value) return a.hand.value - b.hand.value;
  if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
  if (a.hand.length !== b.hand.length) return a.hand.length - b.hand.length;
  if (a.hand.kind !== b.hand.kind) return KIND_ORDER[a.hand.kind] - KIND_ORDER[b.hand.kind];
  const aKey = a.cards
    .map((card) => card.id)
    .sort()
    .join('|');
  const bKey = b.cards
    .map((card) => card.id)
    .sort()
    .join('|');
  if (aKey === bKey) return 0;
  return aKey < bKey ? -1 : 1;
}

/**
 * 枚举全部能压过 lastPlay 的合法出牌组合（lastPlay 为 null 表示轮到自己领出）。
 * 与 findHintPlays 的区别是【不做牌型级去重】，保留使用不同牌张副本的等价组合，
 * 供智能提示（避开拆散高价值组合）与智能选牌（避开同花顺里那张 5）复用。
 * 返回结果按基础代价从低到高排序；无可行方案时返回空数组。
 */
export function collectHintPlays(
  hand: readonly Card[],
  level: Level,
  lastPlay: EvaluatedHand | null,
): HintPlay[] {
  if (hand.length === 0) return [];
  const profile = profileHand(hand, level);
  const combos = collectCombos(profile);
  const plays: HintPlay[] = [];

  for (const cards of combos) {
    const interpretations = evaluateAll(cards, level);
    if (interpretations.length === 0) continue;
    let chosen: EvaluatedHand;
    if (lastPlay) {
      const winners = interpretations.filter((candidate) => canBeat(candidate, lastPlay));
      if (winners.length === 0) continue;
      // 与引擎规则一致：向上取最大有效点数解释（禁止炸弹 / 同花顺降级为普通牌型）
      chosen = winners[0];
    } else {
      // 与引擎领出规则一致：取最强解释
      chosen = interpretations[0];
    }
    plays.push({
      cards,
      hand: chosen,
      label: describeHand(chosen),
      isBomb: chosen.bombTier > BOMB_TIER.NONE,
      wildsUsed: cards.filter((card) => isWildCard(card, level)).length,
    });
  }

  plays.sort(compareHintPlays);
  return plays;
}

/** 同一牌型解释（种类 + 张数 + 炸弹等级 + 点数）的去重键 */
export function hintPlayKey(play: HintPlay): string {
  return comboKey(play);
}

/**
 * 检索所有能压过 lastPlay 的合法出牌方案（lastPlay 为 null 表示轮到自己领出）。
 * 返回结果按代价从低到高排序并去重；无可行方案时返回空数组。
 */
export function findHintPlays(
  hand: readonly Card[],
  level: Level,
  lastPlay: EvaluatedHand | null,
): HintPlay[] {
  const plays = collectHintPlays(hand, level, lastPlay);
  const seen = new Set<string>();
  const result: HintPlay[] = [];
  for (const play of plays) {
    const key = comboKey(play);
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(play);
  }
  return result;
}
