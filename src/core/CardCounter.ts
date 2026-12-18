/**
 * 合规【记牌器】统计（严禁作弊）
 *
 * 严格只使用两类公开信息做减法：
 * 1. 牌桌上已经打出的明牌（RoundEvent 中 type === 'play' 的牌）；
 * 2. 人类玩家自己的手牌。
 * 不读取任何其他玩家手牌，也不推断进贡 / 还贡等未公开信息。
 */

import { DECKS_IN_PLAY } from './Deck';
import { NORMAL_RANKS, SUITS } from './types';
import type { Card, Level, Rank } from './types';
import type { RoundEvent } from './GameRound';

export interface CardCountRow {
  readonly rank: Rank;
  /** 两副牌中该点数的总张数 */
  readonly total: number;
  /** 已打出明牌 + 自己手牌中该点数的张数 */
  readonly seen: number;
  /** 外面未知的剩余张数 */
  readonly remaining: number;
  /** 是否重点高亮（大王、小王、A、K 及当前级牌） */
  readonly highlighted: boolean;
}

/** 两副牌中某个点数的总张数：普通点数 8 张，大小王各 2 张 */
export function totalCardsOfRank(rank: Rank): number {
  if (rank === 'smallJoker' || rank === 'bigJoker') return DECKS_IN_PLAY;
  return SUITS.length * DECKS_IN_PLAY;
}

/** 从局内事件中收集“已打出的明牌” */
export function playedCardsFromEvents(events: readonly RoundEvent[]): Card[] {
  const played: Card[] = [];
  for (const event of events) {
    if (event.type === 'play') played.push(...event.cards);
  }
  return played;
}

/**
 * 计算记牌器行数据（按界面展示顺序：大王、小王、A、K、…、2）。
 * remaining = 总张数 − 已打出明牌 − 自己手牌（下限为 0）。
 * 同一张牌（相同 card.id）即使同时出现在已出牌与手牌入参中也只计一次，避免重复扣减。
 */
export function computeRemainingCards(
  playedCards: readonly Card[],
  ownHand: readonly Card[],
  level: Level,
): CardCountRow[] {
  const seenIds = new Set<string>();
  const seen = new Map<Rank, number>();
  const mark = (card: Card): void => {
    if (seenIds.has(card.id)) return;
    seenIds.add(card.id);
    seen.set(card.rank, (seen.get(card.rank) ?? 0) + 1);
  };
  playedCards.forEach(mark);
  ownHand.forEach(mark);

  const order: Rank[] = ['bigJoker', 'smallJoker', ...[...NORMAL_RANKS].reverse()];
  return order.map((rank) => {
    const total = totalCardsOfRank(rank);
    const counted = Math.min(total, seen.get(rank) ?? 0);
    return {
      rank,
      total,
      seen: counted,
      remaining: total - counted,
      highlighted:
        rank === 'bigJoker' || rank === 'smallJoker' || rank === 'A' || rank === 'K' || rank === level,
    };
  });
}
