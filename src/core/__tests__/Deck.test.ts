import { describe, expect, it } from 'vitest';
import {
  CARDS_PER_PLAYER,
  DECK_SIZE,
  SEATS,
  createDeck,
  dealCards,
  formatCard,
  formatCards,
  mulberry32,
  nextSeat,
  partnerOf,
  shuffle,
  sortHand,
  teamOf,
} from '../Deck';
import { cards, parseCard } from './helpers';

describe('牌堆与洗牌', () => {
  it('两副牌共 108 张且 id 唯一', () => {
    const deck = createDeck();
    expect(deck).toHaveLength(DECK_SIZE);
    expect(new Set(deck.map((card) => card.id)).size).toBe(108);
    // 每个点数每个花色 2 张
    expect(deck.filter((card) => card.rank === 'A')).toHaveLength(8);
    expect(deck.filter((card) => card.rank === 'smallJoker')).toHaveLength(2);
    expect(deck.filter((card) => card.rank === 'bigJoker')).toHaveLength(2);
    expect(deck.every((card) => card.suit === null) === false).toBe(true);
  });

  it('洗牌不改变牌的集合，同种子可复现，不修改入参', () => {
    const deck = createDeck();
    const original = deck.map((card) => card.id);
    const a = shuffle(deck, mulberry32(42));
    const b = shuffle(deck, mulberry32(42));
    const c = shuffle(deck, mulberry32(43));
    expect(a.map((card) => card.id)).toEqual(b.map((card) => card.id));
    expect(a.map((card) => card.id)).not.toEqual(c.map((card) => card.id));
    expect(new Set(a.map((card) => card.id))).toEqual(new Set(original));
    expect(deck.map((card) => card.id)).toEqual(original);
  });

  it('座位队伍与顺位关系', () => {
    expect(partnerOf('north')).toBe('south');
    expect(partnerOf('south')).toBe('north');
    expect(partnerOf('east')).toBe('west');
    expect(partnerOf('west')).toBe('east');
    expect(teamOf('north')).toBe(teamOf('south'));
    expect(teamOf('east')).toBe(teamOf('west'));
    expect(teamOf('north')).not.toBe(teamOf('east'));
    expect(nextSeat('north')).toBe('east');
    expect(nextSeat('east')).toBe('south');
    expect(nextSeat('south')).toBe('west');
    expect(nextSeat('west')).toBe('north');
  });
});

describe('发牌', () => {
  it('每人 27 张，108 张全部发出，明牌在持有者手中', () => {
    const deal = dealCards('5', mulberry32(2026));
    for (const seat of SEATS) expect(deal.hands[seat]).toHaveLength(CARDS_PER_PLAYER);
    const all = SEATS.flatMap((seat) => deal.hands[seat]);
    expect(all).toHaveLength(108);
    expect(new Set(all.map((card) => card.id)).size).toBe(108);
    expect(deal.hands[deal.markedCardOwner].some((card) => card.id === deal.markedCard.id)).toBe(true);
  });

  it('发牌后每手牌均已按当前级数理牌', () => {
    const deal = dealCards('5', mulberry32(7));
    for (const seat of SEATS) {
      expect(deal.hands[seat].map((card) => card.id)).toEqual(
        sortHand(deal.hands[seat], '5').map((card) => card.id),
      );
    }
  });

  it('同种子的发牌完全可复现', () => {
    const a = dealCards('2', mulberry32(99));
    const b = dealCards('2', mulberry32(99));
    for (const seat of SEATS) {
      expect(a.hands[seat].map((card) => card.id)).toEqual(b.hands[seat].map((card) => card.id));
    }
    expect(a.markedCard.id).toBe(b.markedCard.id);
    expect(a.markedCardOwner).toBe(b.markedCardOwner);
  });
});

describe('理牌排序', () => {
  it('逢人配最前，其后级牌、大王、小王、A…2', () => {
    const hand = cards('S3', 'BJ', 'H5', 'S5', 'LJ', 'SA', 'D5', 'S4', 'SK');
    const sorted = sortHand(hand, '5');
    expect(sorted.map(formatCard)).toEqual([
      '♥5',
      '♠5',
      '♦5',
      '大王',
      '小王',
      '♠A',
      '♠K',
      '♠4',
      '♠3',
    ]);
  });

  it('同分组内按 黑桃 > 红桃 > 梅花 > 方块 排序', () => {
    const sorted = sortHand(cards('D7', 'H7', 'C7', 'S7'), '2');
    expect(sorted.map(formatCard)).toEqual(['♠7', '♥7', '♣7', '♦7']);
  });

  it('打 A 时红桃 A 排最前，其余 A 紧随其后', () => {
    const sorted = sortHand(cards('S2', 'HA', 'CA', 'BJ', 'SA'), 'A');
    expect(sorted.map(formatCard)).toEqual(['♥A', '♠A', '♣A', '大王', '♠2']);
  });

  it('不修改入参', () => {
    const hand = cards('S3', 'BJ', 'H5');
    const before = hand.map((card) => card.id);
    sortHand(hand, '5');
    expect(hand.map((card) => card.id)).toEqual(before);
  });
});

describe('展示格式化', () => {
  it('formatCard / formatCards', () => {
    expect(formatCard(parseCard('S10'))).toBe('♠10');
    expect(formatCard(parseCard('H2'))).toBe('♥2');
    expect(formatCard(parseCard('LJ'))).toBe('小王');
    expect(formatCard(parseCard('BJ'))).toBe('大王');
    expect(formatCards(cards('S3', 'H4', 'LJ'))).toBe('♠3 ♥4 小王');
  });
});
