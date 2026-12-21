import { describe, expect, it } from 'vitest';
import { cards } from '../core/__tests__/helpers';
import { decomposeHand, decomposeHandVariants } from '../core/ai/HandDecomposer';
import {
  DEFAULT_PLAN_LABEL,
  nextPlanLabel,
  nextSortSelection,
  resolvePlanIndex,
  resolvePlanSelection,
} from './planSelection';

describe('前端理牌策略选择（防跳变）', () => {
  it('记住策略名称：方案顺序 / 数量变化后仍精准还原玩家原选策略', () => {
    const before = [
      { label: '手数最少' },
      { label: '炸弹/同花顺最多' },
      { label: '残局动态推荐' },
    ];
    // 玩家选中【炸弹/同花顺最多】
    const selected = resolvePlanSelection(before, '炸弹/同花顺最多');
    expect(selected.plan?.label).toBe('炸弹/同花顺最多');
    expect(selected.index).toBe(1);

    // 出牌后方案顺序变化 / 数量减少：仍按策略名称命中同一策略
    const reordered = [
      { label: '手数最少' },
      { label: '残局动态推荐' },
      { label: '炸弹/同花顺最多' },
    ];
    const afterReorder = resolvePlanSelection(reordered, selected.plan!.label);
    expect(afterReorder.plan?.label).toBe('炸弹/同花顺最多');
    expect(afterReorder.index).toBe(2);

    const shrunk = [{ label: '手数最少' }, { label: '炸弹/同花顺最多' }];
    expect(resolvePlanIndex(shrunk, '炸弹/同花顺最多')).toBe(1);

    // 新策略列表里不再包含该策略时才回退到第 1 套
    const absent = [{ label: '手数最少' }, { label: '残局动态推荐' }];
    const fallback = resolvePlanSelection(absent, '炸弹/同花顺最多');
    expect(fallback.plan?.label).toBe('手数最少');
    expect(fallback.index).toBe(0);
  });

  it('【智能理牌】按策略名称循环切换：到最后一个方案返回 null（切回按大小排序）', () => {
    const plans = [
      { label: '手数最少' },
      { label: '炸弹/同花顺最多' },
      { label: '残局动态推荐' },
    ];
    expect(nextPlanLabel(plans, 0)).toBe('炸弹/同花顺最多');
    expect(nextPlanLabel(plans, 1)).toBe('残局动态推荐');
    expect(nextPlanLabel(plans, 2)).toBeNull();
    expect(nextPlanLabel(plans, 9)).toBeNull();
    expect(nextPlanLabel([], 0)).toBeNull();
    expect(DEFAULT_PLAN_LABEL).toBe('手数最少');
  });

  it('智能理牌遍历一圈不卡死：最后一套 → 按大小重置策略标识 → 下次从第 1 套重新开始', () => {
    const plans = [
      { label: '手数最少' },
      { label: '炸弹/同花顺最多' },
      { label: '残局动态推荐' },
    ];
    // 按大小 → 第 1 套
    let state = nextSortSelection(plans, { sortMode: 'natural', label: DEFAULT_PLAN_LABEL });
    expect(state).toEqual({ sortMode: 'plan', label: '手数最少' });
    // 依次切换
    state = nextSortSelection(plans, state);
    expect(state).toEqual({ sortMode: 'plan', label: '炸弹/同花顺最多' });
    state = nextSortSelection(plans, state);
    expect(state).toEqual({ sortMode: 'plan', label: '残局动态推荐' });
    // 最后一套 → 按大小排序，且记住的策略标识重置回默认（第 1 套）
    state = nextSortSelection(plans, state);
    expect(state).toEqual({ sortMode: 'natural', label: DEFAULT_PLAN_LABEL });
    // 再次点【智能理牌】必须从第 1 套重新开始，而不是卡在最后一套与按大小之间
    state = nextSortSelection(plans, state);
    expect(state).toEqual({ sortMode: 'plan', label: '手数最少' });
    state = nextSortSelection(plans, state);
    expect(state).toEqual({ sortMode: 'plan', label: '炸弹/同花顺最多' });

    // 即使从按大小模式传入残留的最后一套策略标识，也重新从第 1 套开始
    expect(
      nextSortSelection(plans, { sortMode: 'natural', label: '残局动态推荐' }),
    ).toEqual({ sortMode: 'plan', label: '手数最少' });

    // 只有一套方案时：方案 → 按大小 → 方案 仍能来回切换且不丢策略
    const single = [{ label: '手数最少' }];
    const toNatural = nextSortSelection(single, { sortMode: 'plan', label: '手数最少' });
    expect(toNatural).toEqual({ sortMode: 'natural', label: DEFAULT_PLAN_LABEL });
    expect(nextSortSelection(single, toNatural)).toEqual({
      sortMode: 'plan',
      label: '手数最少',
    });
  });

  it('真实手牌：选中【炸弹/同花顺最多】并打出普通牌后，剩余手牌仍命中该策略标识', () => {
    // 4 张 6 炸弹 + 黑桃 7-10 可作同花顺 + 两张散牌（打 2）
    const hand = cards('S6', 'S7', 'S8', 'S9', 'S10', 'C6', 'D6', 'H6', 'C4', 'D4', 'S3');
    const level = '2' as const;
    const plansBefore = decomposeHandVariants(hand, level, 5, { playedCards: [] });
    const bombPlanBefore = plansBefore.find((plan) => plan.label === '炸弹/同花顺最多');
    expect(bombPlanBefore).toBeDefined();
    const selectedLabel = bombPlanBefore!.label;
    expect(resolvePlanSelection(plansBefore, selectedLabel).plan?.label).toBe(selectedLabel);

    // 打出普通牌（单张 3）：手牌变化导致方案列表重算
    const playedId = hand.find((card) => card.rank === '3')!.id;
    const remaining = hand.filter((card) => card.id !== playedId);
    const plansAfter = decomposeHandVariants(remaining, level, 5, { playedCards: [] });
    // 策略标识不跳变：仍按【炸弹/同花顺最多】精准还原
    const afterSelection = resolvePlanSelection(plansAfter, selectedLabel);
    expect(afterSelection.plan?.label).toBe('炸弹/同花顺最多');
    expect(plansAfter[afterSelection.index].label).toBe('炸弹/同花顺最多');
    // 且该方案仍保留 4 张 6 炸弹
    const naturalBomb = afterSelection.plan?.groups.find(
      (group) =>
        group.kind === 'bomb' &&
        group.cards.length === 4 &&
        group.cards.every((card) => card.rank === '6'),
    );
    expect(naturalBomb).toBeDefined();
  });

  it('手牌 444 + 5555（打 2）在常规与残局动态推荐理牌下均完整保留 5555 4 炸', () => {
    const hand = cards('S4', 'C4', 'D4', 'S5', 'C5', 'D5', 'H5');
    const level = '2' as const;
    const check = (variant: ReturnType<typeof decomposeHandVariants>[number]): void => {
      expect(variant.groups.some((group) => group.kind === 'steelPlate')).toBe(false);
      const bomb5 = variant.groups.find(
        (group) =>
          group.kind === 'bomb' &&
          group.cards.length === 4 &&
          group.cards.every((card) => card.rank === '5'),
      );
      expect(bomb5).toBeDefined();
      // 不得把 5555 拆残后留下孤立单张 5
      expect(variant.groups.some((group) => group.kind === 'single' && group.cards[0].rank === '5')).toBe(
        false,
      );
    };

    // 默认推荐策略（手数最少）保留 5555
    const best = decomposeHand(hand, level);
    expect(
      best.groups.some(
        (group) =>
          group.kind === 'bomb' &&
          group.cards.length === 4 &&
          group.cards.every((card) => card.rank === '5'),
      ),
    ).toBe(true);

    // 常规理牌方案（无明牌）与残局动态推荐（带已出明牌）均保留 5555
    for (const variant of decomposeHandVariants(hand, level, 5, { playedCards: [] })) check(variant);
    const playedCards = cards('S6', 'C6', 'D6', 'H6');
    for (const variant of decomposeHandVariants(hand, level, 5, { playedCards })) check(variant);
  });
});
