import { describe, expect, it } from 'vitest';
import type { Level } from '../types';
import { evaluate } from '../CardEvaluator';
import type { RoundEvent } from '../GameRound';
import {
  computeRemainingCards,
  playedCardsFromEvents,
  totalCardsOfRank,
} from '../CardCounter';
import { cards } from './helpers';

describe('CardCounter：合规记牌器统计', () => {
  it('两副牌点数总张数：普通点数 8 张，大小王各 2 张', () => {
    expect(totalCardsOfRank('A')).toBe(8);
    expect(totalCardsOfRank('2')).toBe(8);
    expect(totalCardsOfRank('bigJoker')).toBe(2);
    expect(totalCardsOfRank('smallJoker')).toBe(2);
  });

  it('展示顺序为大王、小王、A、K、…、2，并高亮大王 / 小王 / A / K / 级牌', () => {
    const level: Level = '5';
    const rows = computeRemainingCards([], [], level);
    expect(rows.map((row) => row.rank)).toEqual([
      'bigJoker',
      'smallJoker',
      'A',
      'K',
      'Q',
      'J',
      '10',
      '9',
      '8',
      '7',
      '6',
      '5',
      '4',
      '3',
      '2',
    ]);
    for (const row of rows) {
      expect(row.remaining).toBe(row.total);
      expect(row.seen).toBe(0);
    }
    const highlighted = rows.filter((row) => row.highlighted).map((row) => row.rank);
    expect(highlighted).toEqual(['bigJoker', 'smallJoker', 'A', 'K', '5']);
  });

  it('减法统计：总张数 − 已打出明牌 − 我的的手牌', () => {
    const played = cards('S3', 'C3', 'BJ');
    const ownHand = cards('D3', 'S3');
    const rows = computeRemainingCards(played, ownHand, '5');
    const byRank = new Map(rows.map((row) => [row.rank, row]));

    const three = byRank.get('3')!;
    expect(three.total).toBe(8);
    expect(three.seen).toBe(4);
    expect(three.remaining).toBe(4);

    const bigJoker = byRank.get('bigJoker')!;
    expect(bigJoker.seen).toBe(1);
    expect(bigJoker.remaining).toBe(1);

    expect(byRank.get('A')!.remaining).toBe(8);
    expect(byRank.get('smallJoker')!.remaining).toBe(2);
  });

  it('已见张数超过总数时剩余下限为 0（不会出现负数）', () => {
    const manyThrees = cards('S3', 'S3', 'S3', 'S3', 'S3', 'S3', 'S3', 'S3', 'S3');
    const rows = computeRemainingCards(manyThrees, [], '5');
    const three = rows.find((row) => row.rank === '3')!;
    expect(three.seen).toBe(8);
    expect(three.remaining).toBe(0);
  });

  it('从局内事件中只收集 play 事件里的明牌', () => {
    const played = cards('S3', 'S4');
    const single = evaluate(cards('S3'), '5')!;
    const events: RoundEvent[] = [
      {
        type: 'play',
        seq: 1,
        player: 'south',
        cards: played,
        hand: single,
        remaining: 25,
        leading: true,
      },
      { type: 'pass', seq: 2, player: 'north' },
    ];
    expect(playedCardsFromEvents(events).map((card) => card.id)).toEqual(
      played.map((card) => card.id),
    );
    expect(playedCardsFromEvents([])).toEqual([]);
  });
});
