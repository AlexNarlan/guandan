import { describe, expect, it } from 'vitest';
import { decomposeHand, decomposeHandVariants } from '../ai/HandDecomposer';
import { cards } from './helpers';

function signatureOf(
  groups: readonly { readonly cards: readonly { readonly id: string }[] }[],
): string {
  return groups
    .map((group) =>
      group.cards
        .map((card) => card.id)
        .sort()
        .join(','),
    )
    .sort()
    .join('|');
}

describe('HandDecomposer：多套互不相同的推荐拆牌方案', () => {
  it('同一副手牌生成多套互不相同方案：方案 1 保同花顺，方案 2 保炸弹，均完整覆盖全部手牌', () => {
    // 黑桃 6-10 同花顺 + 另外三张 6（合计 4 张 6 可作炸弹）
    const hand = cards('S6', 'S7', 'S8', 'S9', 'S10', 'C6', 'D6', 'H6');
    const variants = decomposeHandVariants(hand, '2', 3);
    expect(variants.length).toBeGreaterThanOrEqual(2);
    expect(variants.length).toBeLessThanOrEqual(3);

    const signatures = new Set<string>();
    for (const variant of variants) {
      const ids = variant.groups.flatMap((group) => group.cards.map((card) => card.id));
      // 不重不漏覆盖整手牌
      expect(ids).toHaveLength(hand.length);
      expect(new Set(ids).size).toBe(hand.length);
      expect(ids.every((id) => hand.some((card) => card.id === id))).toBe(true);
      for (const group of variant.groups) {
        expect(group.label.length).toBeGreaterThan(0);
        expect(group.hand.length).toBe(group.cards.length);
      }
      expect(variant.label.length).toBeGreaterThan(0);
      signatures.add(signatureOf(variant.groups));
    }
    // 方案互不相同
    expect(signatures.size).toBe(variants.length);

    const kindLists = variants.map((variant) => variant.groups.map((group) => group.kind));
    // 至少有一套保留同花顺，也有一套改为保留 4 张 6 炸弹
    expect(kindLists.some((kinds) => kinds.includes('straightFlush'))).toBe(true);
    expect(kindLists.some((kinds) => kinds.includes('bomb'))).toBe(true);
  });

  it('方案数量可按 1 ~ 5 调整，方案 1 与最优拆牌结果一致', () => {
    const hand = cards('S3', 'C4', 'D5', 'S6', 'C7', 'S9', 'C9', 'D9', 'H9');
    const one = decomposeHandVariants(hand, '2', 1);
    expect(one).toHaveLength(1);
    const best = decomposeHand(hand, '2');
    expect(one[0].handCount).toBe(best.handCount);
    expect(signatureOf(one[0].groups)).toBe(signatureOf(best.groups));

    const five = decomposeHandVariants(hand, '2', 5);
    expect(five.length).toBeGreaterThanOrEqual(1);
    expect(five.length).toBeLessThanOrEqual(5);
    const signatures = new Set(five.map((variant) => signatureOf(variant.groups)));
    expect(signatures.size).toBe(five.length);

    // 每个方案都必须覆盖整手牌
    for (const variant of five) {
      const ids = variant.groups.flatMap((group) => group.cards.map((card) => card.id));
      expect(new Set(ids).size).toBe(hand.length);
    }
  });

  it('空手牌返回一套空方案，不抛错', () => {
    const variants = decomposeHandVariants([], '5', 3);
    expect(variants).toHaveLength(1);
    expect(variants[0].groups).toEqual([]);
  });
});
