import { createDeck } from '../Deck';
import type { Card, NormalRank, Rank, Suit } from '../types';

/**
 * 测试辅助：用简写字符串构造牌
 *   S/H/C/D + 点数：'S5' = 黑桃 5、'H10' = 红桃 10、'SA' = 黑桃 A
 *   'LJ' = 小王，'BJ' = 大王
 * 每次调用生成唯一 id，可重复构造相同花色点数的牌（两副牌）。
 */

const SUIT_BY_PREFIX: Record<string, Suit> = {
  S: 'spades',
  H: 'hearts',
  C: 'clubs',
  D: 'diamonds',
};

let nextCardId = 0;

export function parseCard(spec: string): Card {
  const id = `test-card-${nextCardId++}`;
  if (spec === 'LJ') return { id, suit: null, rank: 'smallJoker' };
  if (spec === 'BJ') return { id, suit: null, rank: 'bigJoker' };
  const suit = SUIT_BY_PREFIX[spec[0]];
  const rank = spec.slice(1) as NormalRank;
  return { id, suit, rank };
}

export function cards(...specs: string[]): Card[] {
  return specs.map(parseCard);
}

/** 简写 → 牌面（suit/rank），不做 id 分配 */
function faceOf(spec: string): { suit: Suit | null; rank: Rank } {
  if (spec === 'LJ') return { suit: null, rank: 'smallJoker' };
  if (spec === 'BJ') return { suit: null, rank: 'bigJoker' };
  return { suit: SUIT_BY_PREFIX[spec[0]], rank: spec.slice(1) as NormalRank };
}

/**
 * 与 cards() 相同的简写语法，但返回**真实牌库**（createDeck）里的牌：id 形如 `spades-5-0`。
 * 供 Belief（unseen 按 id 扣减）与 DanZeroSearchEngine 采样世界等依赖牌库 id 一致性的测试使用。
 * 每次调用从一副全新牌库里取牌，因此同一次调用内可安全出现相同花色点数（两副牌各一张）。
 */
export function deckCards(...specs: string[]): Card[] {
  const pool = createDeck();
  return specs.map((spec) => {
    const face = faceOf(spec);
    const index = pool.findIndex((card) => card.suit === face.suit && card.rank === face.rank);
    if (index < 0) throw new Error(`deckCards: 牌库中找不到牌 ${spec}`);
    return pool.splice(index, 1)[0];
  });
}
