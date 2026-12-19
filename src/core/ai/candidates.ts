/**
 * AI 候选出牌生成器（纯函数，只依赖传入的手牌 / 级数 / 桌面牌型）
 *
 * 与 BasicBot 的候选生成保持同一套规则约定，但显式标注 kind / length /
 * bombTier 等信息，供中级策略、高级 PIMC 推演与仿真复用。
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
import { MAX_BOMB_SIZE, MIN_BOMB_SIZE, effectiveRankValue, isWildCard } from '../CardEvaluator';

export interface PlayCandidate {
  readonly cards: readonly Card[];
  readonly kind: PatternKind;
  readonly length: number;
  /** 比较用有效点数（与 EvaluatedHand.value 一致） */
  readonly value: number;
  readonly bombTier: BombTierValue;
  readonly wildsUsed: number;
  readonly mainRank: Rank;
}

export interface HandProfile {
  readonly level: Level;
  readonly hand: readonly Card[];
  readonly wilds: Card[];
  readonly byRank: Map<NormalRank, Card[]>;
  readonly smallJokers: Card[];
  readonly bigJokers: Card[];
}

export function profileHand(hand: readonly Card[], level: Level): HandProfile {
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
export function seqRank(value: number): NormalRank {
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

function makeCandidate(
  cards: readonly Card[],
  kind: PatternKind,
  value: number,
  wildsUsed: number,
  mainRank: Rank,
  bombTier: BombTierValue = BOMB_TIER.NONE,
): PlayCandidate {
  return { cards, kind, length: cards.length, value, bombTier, wildsUsed, mainRank };
}

export function singleCandidates(profile: HandProfile): PlayCandidate[] {
  return profile.hand.map((card) =>
    makeCandidate(
      [card],
      'single',
      effectiveRankValue(card.rank, profile.level),
      isWildCard(card, profile.level) ? 1 : 0,
      card.rank,
    ),
  );
}

export function pairCandidates(profile: HandProfile): PlayCandidate[] {
  const result: PlayCandidate[] = [];
  const w = profile.wilds.length;
  for (const [rank, group] of profile.byRank) {
    if (group.length >= 2) {
      result.push(
        makeCandidate(group.slice(0, 2), 'pair', effectiveRankValue(rank, profile.level), 0, rank),
      );
    } else if (w >= 1) {
      result.push(
        makeCandidate(
          [group[0], profile.wilds[0]],
          'pair',
          effectiveRankValue(rank, profile.level),
          1,
          rank,
        ),
      );
    }
  }
  if (w >= 2) {
    result.push(
      makeCandidate(
        profile.wilds.slice(0, 2),
        'pair',
        effectiveRankValue(profile.level, profile.level),
        2,
        profile.level,
      ),
    );
  }
  if (profile.smallJokers.length >= 2) {
    result.push(
      makeCandidate(profile.smallJokers.slice(0, 2), 'pair', SMALL_JOKER_VALUE, 0, 'smallJoker'),
    );
  }
  if (profile.bigJokers.length >= 2) {
    result.push(
      makeCandidate(profile.bigJokers.slice(0, 2), 'pair', BIG_JOKER_VALUE, 0, 'bigJoker'),
    );
  }
  return result;
}

export function tripleCandidates(profile: HandProfile): PlayCandidate[] {
  const result: PlayCandidate[] = [];
  const w = profile.wilds.length;
  for (const [rank, group] of profile.byRank) {
    if (group.length >= 3) {
      result.push(
        makeCandidate(
          group.slice(0, 3),
          'triple',
          effectiveRankValue(rank, profile.level),
          0,
          rank,
        ),
      );
    } else {
      const need = 3 - group.length;
      if (need <= w) {
        result.push(
          makeCandidate(
            [...group, ...profile.wilds.slice(0, need)],
            'triple',
            effectiveRankValue(rank, profile.level),
            need,
            rank,
          ),
        );
      }
    }
  }
  return result;
}

function mergePairIntoFullHouse(
  triple: PlayCandidate,
  pair: PlayCandidate,
  profile: HandProfile,
): PlayCandidate {
  const wildsUsed = triple.wildsUsed + pair.wildsUsed;
  const naturals = [...triple.cards, ...pair.cards].filter(
    (card) => !isWildCard(card, profile.level),
  );
  return makeCandidate(
    [...naturals, ...profile.wilds.slice(0, wildsUsed)],
    'fullHouse',
    triple.value,
    wildsUsed,
    triple.mainRank,
  );
}

export function fullHouseCandidates(profile: HandProfile): PlayCandidate[] {
  const triples = tripleCandidates(profile);
  const pairs = pairCandidates(profile);
  const maxWilds = profile.wilds.length;
  const result: PlayCandidate[] = [];
  for (const triple of triples) {
    for (const pair of pairs) {
      if (triple.mainRank === pair.mainRank) continue;
      if (triple.wildsUsed + pair.wildsUsed > maxWilds) continue;
      // 对子由两张逢人配构成时，三张 + 两张逢人配会被最强解释为 5 张同点数炸弹，
      // 禁止降级为三带二：该组合交由 bombCandidates 处理。
      if (pair.wildsUsed === 2) continue;
      result.push(mergePairIntoFullHouse(triple, pair, profile));
    }
  }
  return result;
}

/**
 * 普通顺子候选不得输出“本身构成同花顺”的牌组：
 * 若窗口内取到的自然牌全部同一花色（或自然牌 ≤ 1 张，其余由逢人配补齐），
 * 该组牌的最强解释必然是同花顺炸弹，必须交由 bombCandidates 处理，禁止降级为普通顺子。
 */
function formsStraightFlush(picked: readonly Card[]): boolean {
  if (picked.length <= 1) return true;
  const suit = picked[0].suit;
  if (suit === null) return false;
  return picked.every((card) => card.suit === suit);
}

export function straightCandidates(profile: HandProfile): PlayCandidate[] {
  const result: PlayCandidate[] = [];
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
      result.push(
        makeCandidate(
          [...picked, ...profile.wilds.slice(0, missing)],
          'straight',
          start + 4,
          missing,
          seqRank(start + 4),
        ),
      );
    }
  }
  return result;
}

export function consecutivePairsCandidates(profile: HandProfile): PlayCandidate[] {
  const result: PlayCandidate[] = [];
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
      result.push(
        makeCandidate(
          [...picked, ...profile.wilds.slice(0, missing)],
          'consecutivePairs',
          start + 2,
          missing,
          seqRank(start + 2),
        ),
      );
    }
  }
  return result;
}

export function steelPlateCandidates(profile: HandProfile): PlayCandidate[] {
  const result: PlayCandidate[] = [];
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
      result.push(
        makeCandidate(
          [...picked, ...profile.wilds.slice(0, missing)],
          'steelPlate',
          start + 1,
          missing,
          seqRank(start + 1),
        ),
      );
    }
  }
  return result;
}

export function bombCandidates(profile: HandProfile): PlayCandidate[] {
  const result: PlayCandidate[] = [];
  const w = profile.wilds.length;

  for (const [rank, group] of profile.byRank) {
    const maxSize = Math.min(MAX_BOMB_SIZE, group.length + w);
    for (let size = MIN_BOMB_SIZE; size <= maxSize; size += 1) {
      const naturalUsed = Math.min(group.length, size);
      const wildsUsed = size - naturalUsed;
      if (wildsUsed > w) continue;
      result.push(
        makeCandidate(
          [...group.slice(0, naturalUsed), ...profile.wilds.slice(0, wildsUsed)],
          'bomb',
          effectiveRankValue(rank, profile.level),
          wildsUsed,
          rank,
          sameRankBombTier(size),
        ),
      );
    }
  }

  for (const suit of SUITS) {
    for (let start = 1; start <= 10; start += 1) {
      const picked: Card[] = [];
      let missing = 0;
      for (let value = start; value < start + 5; value += 1) {
        const card = (profile.byRank.get(seqRank(value)) ?? []).find(
          (item) => item.suit === suit,
        );
        if (card) picked.push(card);
        else missing += 1;
      }
      if (missing <= w) {
        result.push(
          makeCandidate(
            [...picked, ...profile.wilds.slice(0, missing)],
            'straightFlush',
            start + 4,
            missing,
            seqRank(start + 4),
            BOMB_TIER.STRAIGHT_FLUSH,
          ),
        );
      }
    }
  }

  if (profile.smallJokers.length >= 2 && profile.bigJokers.length >= 2) {
    result.push(
      makeCandidate(
        [
          profile.smallJokers[0],
          profile.smallJokers[1],
          profile.bigJokers[0],
          profile.bigJokers[1],
        ],
        'jokerBomb',
        BIG_JOKER_VALUE,
        0,
        'bigJoker',
        BOMB_TIER.JOKER,
      ),
    );
  }

  return result;
}

export function nonBombCandidatesOfKind(
  kind: PatternKind,
  profile: HandProfile,
): PlayCandidate[] {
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

export function allNonBombCandidates(profile: HandProfile): PlayCandidate[] {
  return [
    ...singleCandidates(profile),
    ...pairCandidates(profile),
    ...tripleCandidates(profile),
    ...fullHouseCandidates(profile),
    ...straightCandidates(profile),
    ...consecutivePairsCandidates(profile),
    ...steelPlateCandidates(profile),
  ];
}

/** 候选炸弹能否压过上一手炸弹 */
export function bombBeats(previous: EvaluatedHand, bomb: PlayCandidate): boolean {
  if (bomb.bombTier > previous.bombTier) return true;
  return bomb.bombTier === previous.bombTier && bomb.value > previous.value;
}

export function candidateBeats(candidate: PlayCandidate, previous: EvaluatedHand): boolean {
  if (candidate.bombTier > BOMB_TIER.NONE) return bombBeats(previous, candidate);
  if (previous.bombTier > BOMB_TIER.NONE) return false;
  if (candidate.kind !== previous.kind || candidate.length !== previous.length) return false;
  return candidate.value > previous.value;
}

/** 唯一标识一组候选（用于去重） */
export function candidateKey(candidate: PlayCandidate): string {
  const ids = candidate.cards
    .map((card) => card.id)
    .sort()
    .join(',');
  return `${candidate.kind}|${candidate.bombTier}|${ids}`;
}

