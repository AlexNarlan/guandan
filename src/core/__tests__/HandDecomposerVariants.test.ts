import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../Deck';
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

  it('每套方案附直观策略名称标签；策略重复时不凑数、不挂"拆牌备选"', () => {
    // 黑桃 6-10 同花顺 + 另外三张 6：方案 1 保留同花顺，方案 2 保留 4 张 6 炸弹
    const hand = cards('S6', 'S7', 'S8', 'S9', 'S10', 'C6', 'D6', 'H6');
    const variants = decomposeHandVariants(hand, '2', 5);
    const labels = variants.map((variant) => variant.label);
    expect(labels[0]).toBe('手数最少');
    expect(labels[1]).toBe('炸弹/同花顺最多');
    // 各策略结果去重后有几套展示几套：不为了凑满 5 套而强行拆牌
    const signatures = variants.map((variant) => signatureOf(variant.groups));
    expect(new Set(signatures).size).toBe(variants.length);
    const allowed = new Set([
      '手数最少',
      '炸弹/同花顺最多',
      '残局动态推荐',
      '连对/三带二优先',
      '顺子/钢板优先',
      '三带二优先',
      '逢人配留炸弹',
      '顺子优先',
      '点数优先',
    ]);
    for (const label of labels) expect(allowed.has(label)).toBe(true);
    expect(labels).not.toContain('拆牌备选');
  });

  it('只有一套合理方案时不强行拆散炸弹 / 顺子凑数，也不挂"拆牌备选"', () => {
    // 只有 4 张 3 的炸弹：所有策略都得到同一套方案，不应为了凑满 5 套而拆成单张
    const hand = cards('S3', 'C3', 'D3', 'H3');
    const variants = decomposeHandVariants(hand, '2', 5);
    expect(variants).toHaveLength(1);
    expect(variants[0].label).toBe('手数最少');
    expect(variants[0].groups).toHaveLength(1);
    expect(variants[0].groups[0].kind).toBe('bomb');
    expect(variants[0].groups[0].cards).toHaveLength(4);
    expect(variants.every((variant) => variant.label !== '拆牌备选')).toBe(true);
  });

  it('上限 1 ~ 5 均真实生效：方案 4 / 5 与前三套互不相同，且方案 2 炸弹组数不少于方案 1', () => {
    const deal = dealCards('2', mulberry32(2000));
    const hand = deal.hands.south;
    const bombGroupsOf = (variant: {
      readonly groups: readonly { readonly isBomb: boolean }[];
    }): number => variant.groups.filter((group) => group.isBomb).length;

    for (let limit = 1; limit <= 5; limit += 1) {
      const plans = decomposeHandVariants(hand, '2', limit, { playedCards: [] });
      // 实际有多少套互不相同的合理方案就展示多少套（不超过上限，也不为凑数拆自然炸弹）
      expect(plans.length).toBeGreaterThanOrEqual(1);
      expect(plans.length).toBeLessThanOrEqual(limit);
      expect(plans[0].label).toBe('手数最少');
      if (plans.length >= 2) expect(plans[1].label).toBe('炸弹/同花顺最多');
      if (plans.length >= 3) expect(plans[2].label).toBe('残局动态推荐');
      // 每套方案均完整覆盖整手牌
      for (const plan of plans) {
        const ids = plan.groups.flatMap((group) => group.cards.map((card) => card.id));
        expect(new Set(ids).size).toBe(hand.length);
        expect(ids).toHaveLength(hand.length);
      }
    }

    const five = decomposeHandVariants(hand, '2', 5, { playedCards: [] });
    const signatures = new Set(five.map((variant) => signatureOf(variant.groups)));
    expect(signatures.size).toBe(five.length);
    expect(five.length).toBeGreaterThanOrEqual(2);
    expect(bombGroupsOf(five[1])).toBeGreaterThanOrEqual(bombGroupsOf(five[0]));
    // 上限真实生效：limit 小于实际方案数时按顺序截断
    for (let limit = 1; limit <= Math.min(5, five.length); limit += 1) {
      const plans = decomposeHandVariants(hand, '2', limit, { playedCards: [] });
      expect(plans).toHaveLength(limit);
      expect(plans.map((plan) => plan.label)).toEqual(
        five.slice(0, limit).map((plan) => plan.label),
      );
    }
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

    // 未传残局公开信息时：没有额外断张信息，残局动态推荐与手数最少一致，
    // 去重后不再重复展示，也不为了凑数强行拆牌
    const base = decomposeHandVariants(hand, '2', 5);
    expect(base[0].label).toBe('手数最少');
    expect(base.some((variant) => variant.label === '残局动态推荐')).toBe(false);
    expect(base.some((variant) => variant.label === '拆牌备选')).toBe(false);
    expect(new Set(base.map((variant) => signatureOf(variant.groups))).size).toBe(base.length);
  });
});

describe('HandDecomposer：逢人配补齐同花顺（4 花色 × 10 个 5 连窗口）', () => {
  const expectFlush = (
    hand: ReturnType<typeof cards>,
    level: '2' | '5',
    expected: { value: number; mainRank: string; wildsUsed: number },
  ) => {
    const plan = decomposeHand(hand, level);
    expect(plan.handCount).toBe(1);
    expect(plan.groups).toHaveLength(1);
    const group = plan.groups[0];
    expect(group.kind).toBe('straightFlush');
    expect(group.isBomb).toBe(true);
    expect(group.label).toBe('同花顺');
    expect(group.value).toBe(expected.value);
    expect(group.hand.mainRank).toBe(expected.mainRank);
    expect(group.hand.kind).toBe('straightFlush');
    expect(group.hand.bombTier).toBe(3);
    expect(group.wildsUsed).toBe(expected.wildsUsed);
    // 组内牌不重不漏覆盖整手牌
    expect(group.cards.map((card) => card.id).sort()).toEqual(
      hand.map((card) => card.id).sort(),
    );
    expect(plan.bombValue).toBeGreaterThanOrEqual(300 + expected.value);
    return group;
  };

  it('1 张逢人配补同花顺缺口：♠5 ♠6 ♠8 ♠9 + ♥2(打 2) → ♠5-6-7-8-9', () => {
    const group = expectFlush(cards('S5', 'S6', 'S8', 'S9', 'H2'), '2', {
      value: 9,
      mainRank: '9',
      wildsUsed: 1,
    });
    expect(group.hand.wildAssignments[0]).toMatchObject({ asRank: '7', asSuit: 'spades' });
  });

  it('1 张逢人配补红桃同花顺：♥3 ♥4 ♥6 ♥7 + ♥2(打 2) → ♥3-4-5-6-7', () => {
    const group = expectFlush(cards('H3', 'H4', 'H6', 'H7', 'H2'), '2', {
      value: 7,
      mainRank: '7',
      wildsUsed: 1,
    });
    expect(group.hand.wildAssignments[0]).toMatchObject({ asRank: '5', asSuit: 'hearts' });
  });

  it('2 张逢人配补同花顺缺口：♠5 ♠6 ♠7 + 两张 ♥2 → 取最大窗口 ♠5-6-7-8-9', () => {
    const group = expectFlush(cards('S5', 'S6', 'S7', 'H2', 'H2'), '2', {
      value: 9,
      mainRank: '9',
      wildsUsed: 2,
    });
    expect(group.hand.wildAssignments.map((w) => w.asRank).sort()).toEqual(['8', '9']);
  });

  it('A2345 边界：♠A ♠2 ♠3 ♠4 + 逢人配 ♥5(打 5) → A 作 1 的 ♠A-2-3-4-5 同花顺', () => {
    const group = expectFlush(cards('SA', 'S2', 'S3', 'S4', 'H5'), '5', {
      value: 5,
      mainRank: '5',
      wildsUsed: 1,
    });
    expect(group.hand.wildAssignments[0]).toMatchObject({ asRank: '5', asSuit: 'spades' });
  });

  it('10JQKA 边界：♠10 ♠J ♠Q ♠K + 逢人配 ♥2(打 2) → A 作 14 的 ♠10-J-Q-K-A 同花顺', () => {
    const group = expectFlush(cards('S10', 'SJ', 'SQ', 'SK', 'H2'), '2', {
      value: 14,
      mainRank: 'A',
      wildsUsed: 1,
    });
    expect(group.hand.wildAssignments[0]).toMatchObject({ asRank: 'A', asSuit: 'spades' });
  });

  it('♠4 ♠5 ♠6 ♠7 + 逢人配 ♥3(打 3) 应识别为同花顺而不是普通顺子', () => {
    const hand = cards('S4', 'S5', 'S6', 'S7', 'H3');
    const plan = decomposeHand(hand, '3');
    expect(plan.handCount).toBe(1);
    expect(plan.groups[0].kind).toBe('straightFlush');
    expect(plan.groups[0].value).toBe(8);
    expect(plan.groups[0].wildsUsed).toBe(1);
  });

  it('同花顺 + 剩余散牌：保留逢人配同花顺，不强制拆牌凑数，且完整覆盖整手牌', () => {
    const hand = cards('S5', 'S6', 'S8', 'S9', 'H2', 'C3');
    const variants = decomposeHandVariants(hand, '2', 3);
    expect(variants.length).toBeGreaterThanOrEqual(1);
    expect(variants.length).toBeLessThanOrEqual(3);
    const minimal = variants[0];
    expect(minimal.label).toBe('手数最少');
    expect(minimal.groups.some((group) => group.kind === 'straightFlush')).toBe(true);
    expect(minimal.handCount).toBe(2);
    expect(
      variants.some((variant) =>
        variant.groups.some((group) => group.kind === 'straightFlush' && group.wildsUsed === 1),
      ),
    ).toBe(true);
    expect(new Set(variants.map((variant) => signatureOf(variant.groups))).size).toBe(
      variants.length,
    );
    for (const variant of variants) {
      expect(variant.label).not.toBe('拆牌备选');
      const ids = variant.groups.flatMap((group) => group.cards.map((card) => card.id));
      expect(new Set(ids).size).toBe(hand.length);
      expect(ids).toHaveLength(hand.length);
    }
  });
});

describe('HandDecomposer：炸弹/同花顺优先——剩余散牌按手数最少二次理牌', () => {
  const idsOf = (variant: {
    readonly groups: readonly { readonly cards: readonly { readonly id: string }[] }[];
  }): string[] => variant.groups.flatMap((group) => group.cards.map((card) => card.id));

  it('先锁定 4 张 6 炸弹，剩余 ♠7-10 + 逢人配自动凑成同花顺，而不是散落成单张', () => {
    // ♠6-10 同花顺 + ♣6 ♦6 ♥6 可作 4 张 6 炸弹；另有 ♣4 ♦5 与逢人配 ♥2
    const hand = cards('S6', 'S7', 'S8', 'S9', 'S10', 'C6', 'D6', 'H6', 'C4', 'D5', 'H2');
    const variants = decomposeHandVariants(hand, '2', 3);
    const bombPlan = variants.find((variant) => variant.label === '炸弹/同花顺最多');
    expect(bombPlan).toBeDefined();

    // 高价值炸弹优先：保留 4 张 6 的纯自然炸弹（不消耗逢人配）
    const naturalBomb = bombPlan!.groups.find((group) => group.kind === 'bomb');
    expect(naturalBomb).toBeDefined();
    expect(naturalBomb!.cards).toHaveLength(4);
    expect(naturalBomb!.cards.every((card) => card.rank === '6')).toBe(true);
    expect(naturalBomb!.wildsUsed).toBe(0);

    // 剩余散牌二次理牌：♠7 ♠8 ♠9 ♠10 + 逢人配 ♥2 自动凑成同花顺
    expect(bombPlan!.groups.some((group) => group.kind === 'straightFlush')).toBe(true);
    // 整手仅炸弹 + 同花顺 + 两张散牌（4 手），而不是 6 张散牌各自成单
    expect(bombPlan!.handCount).toBeLessThanOrEqual(4);
    expect(
      bombPlan!.groups.filter((group) => group.kind === 'single').length,
    ).toBeLessThanOrEqual(2);

    // 完整覆盖整手牌，不重不漏
    const ids = idsOf(bombPlan!);
    expect(new Set(ids).size).toBe(hand.length);
    expect(ids).toHaveLength(hand.length);
  });

  it('保留 4 张 6 炸弹后，剩余牌凑出三连对 / 对子，使整手更整洁好出', () => {
    const hand = cards(
      'S6', 'S7', 'S8', 'S9', 'S10',
      'C6', 'D6', 'H6',
      'C7', 'D8', 'C9', 'D10',
    );
    const variants = decomposeHandVariants(hand, '2', 3);
    const bombPlan = variants.find((variant) => variant.label === '炸弹/同花顺最多');
    expect(bombPlan).toBeDefined();
    expect(bombPlan!.groups.some((group) => group.kind === 'bomb')).toBe(true);

    // 剩余 ♠7♣7 ♠8♦8 ♠9♣9 凑成三连对，♠10♦10 成对子：炸弹 1 手 + 三连对 1 手 + 对子 1 手
    expect(bombPlan!.groups.some((group) => group.kind === 'consecutivePairs')).toBe(true);
    expect(bombPlan!.groups.some((group) => group.kind === 'pair')).toBe(true);
    expect(bombPlan!.handCount).toBeLessThanOrEqual(3);

    const ids = idsOf(bombPlan!);
    expect(new Set(ids).size).toBe(hand.length);
    expect(ids).toHaveLength(hand.length);
  });
});
