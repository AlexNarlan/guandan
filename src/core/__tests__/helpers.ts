import type { Card, NormalRank, Suit } from '../types';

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
