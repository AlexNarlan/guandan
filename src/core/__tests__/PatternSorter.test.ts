import { describe, expect, it } from 'vitest';
import type { Card } from '../types';
import { decomposeHand } from '../ai/HandDecomposer';
import { decompositionToGroups, groupCardsKey } from '../PatternSorter';
import { cards } from './helpers';

function idSet(list: readonly Card[]): string[] {
  return list.map((card) => card.id).sort();
}

describe('PatternSorter：智能理牌分组展示与锁定键', () => {
  it('decompositionToGroups：炸弹 / 同花顺优先展示，组内按牌力降序，完整覆盖手牌', () => {
    const hand = cards('S6', 'S7', 'S8', 'S9', 'S10', 'C6', 'D6', 'H6');
    const decomposition = decomposeHand(hand, '2');
    const originalOrder = hand.map((card) => card.id);

    const groups = decompositionToGroups(decomposition, '2');
    const kinds = groups.map((group) => group.kind);
    expect(kinds).toContain('straightFlush');
    expect(kinds).toContain('triple');
    // 同花顺（priority 1）排在普通三张（priority 7）之前
    expect(kinds.indexOf('straightFlush')).toBeLessThan(kinds.indexOf('triple'));

    // 组内展示顺序：牌力从大到小（♠10 → ♠6）
    const flush = groups.find((group) => group.kind === 'straightFlush')!;
    expect(flush.isBomb).toBe(true);
    expect(flush.cards.map((card) => card.rank)).toEqual(['10', '9', '8', '7', '6']);

    // 不重不漏覆盖整手牌
    const ids = groups.flatMap((group) => group.cards.map((card) => card.id));
    expect(ids).toHaveLength(hand.length);
    expect([...ids].sort()).toEqual(idSet(hand));
    // 不修改入参
    expect(hand.map((card) => card.id)).toEqual(originalOrder);
  });

  it('decompositionToGroups：普通炸弹排在单张之前并带标签与 isBomb 标记', () => {
    const hand = cards('S3', 'C3', 'D3', 'H3', 'S9');
    const groups = decompositionToGroups(decomposeHand(hand, '2'), '2');
    expect(groups.map((group) => group.label)).toEqual(['4炸', '单张']);
    expect(groups[0].kind).toBe('bomb');
    expect(groups[0].isBomb).toBe(true);
    expect(groups[0].cards).toHaveLength(4);
    expect(groups[1].cards).toHaveLength(1);
  });

  it('groupCardsKey：只关心哪些牌成组，与顺序无关；不同牌组标识不同', () => {
    const a = cards('S3', 'C4');
    const b = [...a].reverse();
    expect(groupCardsKey(a)).toBe(groupCardsKey(b));
    expect(groupCardsKey(a)).not.toBe(groupCardsKey(cards('S3', 'C5')));
    expect(groupCardsKey(a)).toContain('|');
  });
});
