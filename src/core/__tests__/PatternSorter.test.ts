import { describe, expect, it } from 'vitest';
import type { Card, Level } from '../types';
import { sortHandByPattern } from '../PatternSorter';
import { cards } from './helpers';

function idSet(list: readonly Card[]): string[] {
  return list.map((card) => card.id).sort();
}

describe('PatternSorter：按牌型理顺手牌', () => {
  it('按优先级提取：逢人配 → 天王炸 → 同花顺 → 钢板 → 三连对 → 顺子', () => {
    const level: Level = '2';
    const hand = cards(
      // 逢人配（打 2 时的红桃 2）
      'H2',
      // 天王炸
      'BJ',
      'BJ',
      'LJ',
      'LJ',
      // 同花顺 ♠3-♠7
      'S3',
      'S4',
      'S5',
      'S6',
      'S7',
      // 钢板 777888
      'C7',
      'D7',
      'H7',
      'C8',
      'D8',
      'H8',
      // 三连对 33 44 55
      'C3',
      'D3',
      'C4',
      'D4',
      'C5',
      'D5',
      // 顺子 10 J Q K A
      'S10',
      'DJ',
      'CQ',
      'SK',
      'SA',
    );
    expect(hand).toHaveLength(27);
    const originalOrder = hand.map((card) => card.id);

    const result = sortHandByPattern(hand, level);
    expect(result.groups.map((group) => group.label)).toEqual([
      '逢人配',
      '天王炸',
      '同花顺',
      '钢板',
      '三连对',
      '顺子',
    ]);
    expect(result.groups.map((group) => group.kind)).toEqual([
      'wild',
      'jokerBomb',
      'straightFlush',
      'steelPlate',
      'consecutivePairs',
      'straight',
    ]);
    expect(result.groups.map((group) => group.cards.length)).toEqual([1, 4, 5, 6, 6, 5]);
    expect(result.groups[1].isBomb).toBe(true);
    expect(result.groups[2].isBomb).toBe(true);
    expect(result.groups[3].isBomb).toBe(false);
    // 不重不漏，扁平顺序与分组一致
    expect(idSet(result.cards)).toEqual(idSet(hand));
    expect(result.cards.map((card) => card.id)).toEqual(
      result.groups.flatMap((group) => group.cards.map((card) => card.id)),
    );
    // 不修改入参
    expect(hand.map((card) => card.id)).toEqual(originalOrder);
  });

  it('炸弹与剩余散牌：4炸 → 对子 → 单张', () => {
    const level: Level = '7';
    const hand = cards('S9', 'C9', 'D9', 'H9', 'S3', 'C3', 'SK', 'H7');
    const result = sortHandByPattern(hand, level);
    expect(result.groups.map((group) => group.label)).toEqual(['逢人配', '4炸', '对子', '单张']);
    expect(result.groups[1].kind).toBe('bomb');
    expect(result.groups[1].cards).toHaveLength(4);
    expect(result.groups[1].isBomb).toBe(true);
    expect(result.groups[2].cards).toHaveLength(2);
    expect(result.groups[3].cards).toHaveLength(1);
    expect(idSet(result.cards)).toEqual(idSet(hand));
  });

  it('A 可作 1（A2345）或作 14（10JQKA）组成顺子', () => {
    const level: Level = '9';
    const lowHand = cards('SA', 'S2', 'C3', 'D4', 'H5');
    const lowResult = sortHandByPattern(lowHand, level);
    expect(lowResult.groups.map((group) => group.label)).toEqual(['顺子']);
    expect(lowResult.groups[0].cards).toHaveLength(5);

    const highHand = cards('S10', 'DJ', 'CQ', 'SK', 'SA');
    const highResult = sortHandByPattern(highHand, level);
    expect(highResult.groups.map((group) => group.label)).toEqual(['顺子']);
    expect(highResult.groups[0].cards).toHaveLength(5);
  });

  it('空手牌与完全散牌', () => {
    const empty = sortHandByPattern([], '5');
    expect(empty.groups).toEqual([]);
    expect(empty.cards).toEqual([]);

    const scattered = sortHandByPattern(cards('SA', 'S3', 'CK'), '5');
    expect(scattered.groups.map((group) => group.label)).toEqual(['单张']);
    expect(scattered.cards).toHaveLength(3);
  });
});
