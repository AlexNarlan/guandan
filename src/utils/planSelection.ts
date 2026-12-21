/**
 * 智能理牌方案选择：按策略名称（label）记住玩家选择，避免出牌 / 明牌变化导致方案顺序或
 * 数量变化时，玩家选好的策略（如【炸弹/同花顺最多】）自动跳变成其它方案。
 *
 * 约定：仅在玩家主动点击【智能理牌】或重开新局时才切换 / 重置策略。
 */

/** 一套带策略名称的理牌方案（HandDecomposition 满足该结构） */
export interface LabeledPlan {
  readonly label: string;
}

/** 默认策略名称（与 HandDecomposer 的首选方案标签一致） */
export const DEFAULT_PLAN_LABEL = '手数最少';

export interface PlanSelection<T extends LabeledPlan> {
  /** 选中方案在当前方案列表中的下标（未匹配时为 0） */
  readonly index: number;
  /** 选中方案（方案列表为空时为 null） */
  readonly plan: T | null;
}

/**
 * 按策略名称在最新方案列表里精准定位：
 * - 找到同名策略 → 返回该方案与下标（手牌 / 明牌变化后仍稳定还原玩家原选策略）；
 * - 未找到（该手牌下此策略被去重 / 暂时不适用）→ 回退到第 1 套方案；
 * - 方案列表为空 → index 0、plan null。
 */
export function resolvePlanSelection<T extends LabeledPlan>(
  plans: readonly T[],
  selectedLabel: string,
): PlanSelection<T> {
  if (plans.length === 0) return { index: 0, plan: null };
  const index = plans.findIndex((plan) => plan.label === selectedLabel);
  if (index >= 0) return { index, plan: plans[index] };
  return { index: 0, plan: plans[0] };
}

/** 当前选中方案的下标：找到同名策略用其下标，否则回退 0 */
export function resolvePlanIndex<T extends LabeledPlan>(
  plans: readonly T[],
  selectedLabel: string,
): number {
  return resolvePlanSelection(plans, selectedLabel).index;
}

/**
 * 【智能理牌】循环切换到下一套方案的策略名称：
 * 返回下一策略名称；已到最后一个方案（或方案为空）时返回 null（调用方切回按大小排序）。
 */
export function nextPlanLabel<T extends LabeledPlan>(
  plans: readonly T[],
  currentIndex: number,
): string | null {
  const nextIndex = currentIndex + 1;
  if (nextIndex < 0 || nextIndex >= plans.length) return null;
  return plans[nextIndex].label;
}

export type SortModeSelection = 'natural' | 'plan';

export interface SortSelectionState {
  readonly sortMode: SortModeSelection;
  /** 记住的策略名称（按大小排序时固定重置为 DEFAULT_PLAN_LABEL） */
  readonly label: string;
}

/**
 * 【智能理牌】按钮的完整循环切换（纯函数，避免“最后一套方案 ⇄ 按大小”卡死）：
 * - 按大小排序（natural）→ 智能理牌：重新从第 1 套方案开始；
 * - 智能理牌当前方案 → 依次切到下一套方案（按策略名称匹配）；
 * - 最后一套方案 → 按大小排序，并把记住的策略标识重置回默认（第 1 套方案），
 *   确保下次再点【智能理牌】时从第 1 套重新开始，而不是卡在最后一套与按大小之间。
 */
export function nextSortSelection<T extends LabeledPlan>(
  plans: readonly T[],
  current: SortSelectionState,
): SortSelectionState {
  if (current.sortMode === 'natural') {
    return { sortMode: 'plan', label: plans[0]?.label ?? DEFAULT_PLAN_LABEL };
  }
  const currentIndex = resolvePlanIndex(plans, current.label);
  const nextLabel = nextPlanLabel(plans, currentIndex);
  if (nextLabel !== null) return { sortMode: 'plan', label: nextLabel };
  return { sortMode: 'natural', label: DEFAULT_PLAN_LABEL };
}
