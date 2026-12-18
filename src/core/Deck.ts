/**
 * 掼蛋牌堆与发牌：两副共 108 张牌、座位队伍、洗牌、发牌、理牌排序与展示格式化
 */

import { NORMAL_RANKS, SUITS } from './types';
import type { Card, Level, Suit } from './types';
import { isWildCard, naturalValue } from './CardEvaluator';

/** 座位：北、南、东、西 */
export type Seat = 'north' | 'south' | 'east' | 'west';
export type Team = 'northSouth' | 'eastWest';

/** 出牌顺序：北 → 东 → 南 → 西 → 北（逆时针） */
export const SEATS: readonly Seat[] = ['north', 'east', 'south', 'west'];

export const SEAT_LABELS: Record<Seat, string> = {
  north: '北',
  east: '东',
  south: '南',
  west: '西',
};

export const TEAM_LABELS: Record<Team, string> = {
  northSouth: '南北队',
  eastWest: '东西队',
};

const TEAM_BY_SEAT: Record<Seat, Team> = {
  north: 'northSouth',
  south: 'northSouth',
  east: 'eastWest',
  west: 'eastWest',
};

export function teamOf(seat: Seat): Team {
  return TEAM_BY_SEAT[seat];
}

export function seatLabel(seat: Seat): string {
  return SEAT_LABELS[seat];
}

export function teamLabel(team: Team): string {
  return TEAM_LABELS[team];
}

/** 对家（同队搭档） */
export function partnerOf(seat: Seat): Seat {
  switch (seat) {
    case 'north':
      return 'south';
    case 'south':
      return 'north';
    case 'east':
      return 'west';
    case 'west':
      return 'east';
  }
}

/** 下家（出牌顺序中的下一位） */
export function nextSeat(seat: Seat): Seat {
  const index = SEATS.indexOf(seat);
  return SEATS[(index + 1) % SEATS.length];
}

/** 两副牌 */
export const DECKS_IN_PLAY = 2;
export const CARDS_PER_PLAYER = 27;
export const DECK_SIZE = 108;

/** 构造两副完整的掼蛋牌（108 张），id 全局唯一 */
export function createDeck(): Card[] {
  const deck: Card[] = [];
  for (let deckIndex = 0; deckIndex < DECKS_IN_PLAY; deckIndex += 1) {
    for (const suit of SUITS) {
      for (const rank of NORMAL_RANKS) {
        deck.push({ id: `${suit}-${rank}-${deckIndex}`, suit, rank });
      }
    }
    deck.push({ id: `smallJoker-${deckIndex}`, suit: null, rank: 'smallJoker' });
    deck.push({ id: `bigJoker-${deckIndex}`, suit: null, rank: 'bigJoker' });
  }
  return deck;
}

/** 随机数源：返回 [0, 1) 区间的浮点数。可注入种子以获得可复现的牌局 */
export type Rng = () => number;

/** mulberry32：轻量确定性伪随机数生成器（测试与仿真复现用） */
export function mulberry32(seed: number): Rng {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fisher-Yates 洗牌，返回新数组，不修改入参 */
export function shuffle<T>(items: readonly T[], rng: Rng = Math.random): T[] {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    const swapped = result[i];
    result[i] = result[j];
    result[j] = swapped;
  }
  return result;
}

// ---------------------------------------------------------------------------
// 理牌排序
// ---------------------------------------------------------------------------

const SUIT_ORDER: Record<Suit, number> = {
  spades: 0,
  hearts: 1,
  clubs: 2,
  diamonds: 3,
};

/**
 * 理牌分组优先级（升序）：
 * 0 红桃逢人配 → 1 其他级牌 → 2 大王 → 3 小王 → 4 起为 A、K、…、2 的自然点数倒序
 */
function cardGroupPriority(card: Card, level: Level): number {
  if (isWildCard(card, level)) return 0;
  if (card.rank === level) return 1;
  if (card.rank === 'bigJoker') return 2;
  if (card.rank === 'smallJoker') return 3;
  return 4 + (14 - naturalValue(card.rank));
}

function suitSortRank(card: Card): number {
  return card.suit === null ? 4 : SUIT_ORDER[card.suit];
}

/**
 * 手牌理牌排序（返回新数组，不修改入参）：
 * 红桃逢人配排最前，其后依次为其他级牌、大王、小王、A、K、…、2；
 * 同分组内按 黑桃 > 红桃 > 梅花 > 方块，最后按 id 稳定排序。
 */
export function sortHand(cards: readonly Card[], level: Level): Card[] {
  return [...cards].sort((a, b) => {
    const priorityDiff = cardGroupPriority(a, level) - cardGroupPriority(b, level);
    if (priorityDiff !== 0) return priorityDiff;
    const suitDiff = suitSortRank(a) - suitSortRank(b);
    if (suitDiff !== 0) return suitDiff;
    if (a.id === b.id) return 0;
    return a.id < b.id ? -1 : 1;
  });
}

// ---------------------------------------------------------------------------
// 发牌
// ---------------------------------------------------------------------------

export interface DealResult {
  /** 四个方位的手牌（已按当前级数理牌排序），每人 27 张 */
  hands: Record<Seat, Card[]>;
  /** 首局随机标记的“明牌” */
  markedCard: Card;
  /** 明牌持有者（首局由他获得第一手领出权） */
  markedCardOwner: Seat;
}

/**
 * 洗牌并发牌：两副牌洗匀后轮流发给四个方位，每人 27 张。
 * 同时随机标记一张“明牌”，用于确定首局的第一手领出者。
 */
export function dealCards(level: Level, rng: Rng = Math.random): DealResult {
  const shuffled = shuffle(createDeck(), rng);
  const markedIndex = Math.min(shuffled.length - 1, Math.floor(rng() * shuffled.length));
  const markedCard = shuffled[markedIndex];

  const hands: Record<Seat, Card[]> = { north: [], south: [], east: [], west: [] };
  shuffled.forEach((card, index) => {
    hands[SEATS[index % SEATS.length]].push(card);
  });

  const owner = SEATS.find((seat) => hands[seat].some((card) => card.id === markedCard.id));
  if (!owner) throw new Error('发牌异常：找不到明牌持有者');

  for (const seat of SEATS) {
    hands[seat] = sortHand(hands[seat], level);
  }

  return { hands, markedCard, markedCardOwner: owner };
}

// ---------------------------------------------------------------------------
// 展示格式化
// ---------------------------------------------------------------------------

const SUIT_SYMBOLS: Record<Suit, string> = {
  spades: '♠',
  hearts: '♥',
  clubs: '♣',
  diamonds: '♦',
};

export function formatCard(card: Card): string {
  if (card.rank === 'smallJoker') return '小王';
  if (card.rank === 'bigJoker') return '大王';
  const suitSymbol = card.suit === null ? '' : SUIT_SYMBOLS[card.suit];
  return `${suitSymbol}${card.rank}`;
}

export function formatCards(cards: readonly Card[]): string {
  return cards.map(formatCard).join(' ');
}

/** 手牌转为一串便于阅读的文本（如用于日志/调试） */
export function formatHand(cards: readonly Card[], level: Level): string {
  const wild = cards.find((card) => isWildCard(card, level));
  const text = formatCards(cards);
  return wild ? `${text}（含逢人配 ${formatCard(wild)}）` : text;
}
