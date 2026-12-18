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

  it('每套方案附直观策略名称标签（手数最少 / 炸弹最多等）', () => {
    // 黑桃 6-10 同花顺 + 另外三张 6：方案 1 保留同花顺，方案 2 保留 4 张 6 炸弹
    const hand = cards('S6', 'S7', 'S8', 'S9', 'S10', 'C6', 'D6', 'H6');
    const variants = decomposeHandVariants(hand, '2', 5);
    const labels = variants.map((variant) => variant.label);
    expect(labels).toContain('手数最少');
    expect(labels).toContain('炸弹最多');
    const allowed = new Set([
      '手数最少',
      '顺子/钢板优先',
      '连对/三带二优先',
      '逢人配留炸弹',
      '炸弹最多',
      '残局动态推荐',
    ]);
    for (const label of labels) expect(allowed.has(label)).toBe(true);
  });

  it('估值修正：不把对大王 / 对小王塞进三带二当陪衬', () => {
    const jokerPair = decomposeHand(cards('S8', 'C8', 'D8', 'LJ', 'LJ'), '2');
    expect(jokerPair.groups.some((group) => group.kind === 'fullHouse')).toBe(false);
    expect(jokerPair.groups.some((group) => group.kind === 'triple')).toBe(true);
    expect(
      jokerPair.groups.some(
        (group) => group.kind === 'pair' && group.cards.every((card) => card.rank === 'smallJoker'),
      ),
    ).toBe(true);

    // 有普通对子时，三带二应使用普通对子作陪衬，王对子保持独立
    const withNormalPair = decomposeHand(cards('S8', 'C8', 'D8', 'S4', 'C4', 'LJ', 'LJ'), '2');
    const fullHouse = withNormalPair.groups.find((group) => group.kind === 'fullHouse');
    expect(fullHouse).toBeDefined();
    expect(fullHouse!.cards.some((card) => card.rank === 'smallJoker')).toBe(false);
    expect(
      withNormalPair.groups.some(
        (group) =>
          group.kind === 'pair' && group.cards.every((card) => card.rank === 'smallJoker'),
      ),
    ).toBe(true);
  });

  it('估值修正：打 2 时不轻易把级牌 2 拿去凑最小的 222333 钢板', () => {
    const hand = cards('S2', 'C2', 'D2', 'S3', 'C3', 'D3');
    const best = decomposeHand(hand, '2');
    expect(best.groups.some((group) => group.kind === 'steelPlate')).toBe(false);
    expect(best.groups.filter((group) => group.kind === 'triple')).toHaveLength(2);
    expect(best.levelSequencePenalty).toBe(0);
  });

  it('残局动态推荐：结合已出明牌断张保留控制牌（绝不读暗牌）', () => {
    // 手里一对 4 + 一对 5 + 一对 6；其余 6 张 4 全部已在场上打出 → 4 已断张
    const hand = cards('S4', 'C4', 'S5', 'C5', 'S6', 'C6');
    const playedCards = cards('S4', 'C4', 'H4', 'H4', 'D4', 'D4');
    const variants = decomposeHandVariants(hand, '2', 5, { playedCards });
    const dynamic = variants.find((variant) => variant.label === '残局动态推荐');
    expect(dynamic).toBeDefined();
    // 断张的 4 保留为控制对子，不再塞进 456 三连对
    expect(dynamic!.groups.some((group) => group.kind === 'consecutivePairs')).toBe(false);
    expect(
      dynamic!.groups.some(
        (group) => group.kind === 'pair' && group.cards.every((card) => card.rank === '4'),
      ),
    ).toBe(true);
    // 其它基础方案仍可看到 456 三连对，供玩家对比切换
    expect(
      variants.some(
        (variant) =>
          variant.label !== '残局动态推荐' &&
          variant.groups.some((group) => group.kind === 'consecutivePairs'),
      ),
    ).toBe(true);

    // 未传残局公开信息时，不生成动态推荐方案
    const base = decomposeHandVariants(hand, '2', 5);
    expect(base.some((variant) => variant.label === '残局动态推荐')).toBe(false);
  });
});
