/**
 * 牌型分组展示转换：把 HandDecomposer 产出的 HandDecomposition 转为界面分组，
 * 并提供牌组锁定标识 groupCardsKey。
 *
 * - 拆牌算法本体全部在 HandDecomposer，本模块只负责“分组展示排序 + 组内排序 + 锁定键”；
 * - 分组按价值排序（炸弹 / 同花顺在前，组内按牌力从大到小），不重不漏覆盖整手牌。
 */

import type { Card, Level, PatternKind, Suit } from './types';
import { effectiveRankValue } from './CardEvaluator';
import type { HandDecomposition } from './ai/HandDecomposer';

export type HandGroupKind = PatternKind | 'wild' | 'triple' | 'pair' | 'single';

export interface HandGroup {
  /** 极简小标签（如“同花顺”“4炸”“钢板”） */
  readonly label: string;
  readonly kind: HandGroupKind;
  readonly cards: readonly Card[];
  readonly isBomb: boolean;
}

const SUIT_ORDER: Record<Suit, number> = {
  spades: 0,
  hearts: 1,
  clubs: 2,
  diamonds: 3,
};

function suitIndex(card: Card): number {
  return card.suit === null ? 4 : SUIT_ORDER[card.suit];
}

/** 组内展示顺序：牌力从大到小，同点数按花色与 id 稳定排序 */
function sortForDisplay(cards: readonly Card[], level: Level): Card[] {
  return [...cards].sort((a, b) => {
    const valueDiff = effectiveRankValue(b.rank, level) - effectiveRankValue(a.rank, level);
    if (valueDiff !== 0) return valueDiff;
    const suitDiff = suitIndex(a) - suitIndex(b);
    if (suitDiff !== 0) return suitDiff;
    if (a.id === b.id) return 0;
    return a.id < b.id ? -1 : 1;
  });
}

/** 智能理牌分组展示顺序：炸弹 / 同花顺在前，其后依次为连续牌型、三带二、三张、对子、单张 */
const GROUP_PRIORITY: Record<PatternKind, number> = {
  jokerBomb: 0,
  straightFlush: 1,
  bomb: 2,
  steelPlate: 3,
  consecutivePairs: 4,
  straight: 5,
  fullHouse: 6,
  triple: 7,
  pair: 8,
  single: 9,
};

/**
 * 牌组锁定标识：按牌 id 排序拼接。
 * 分组锁定只关心“哪些牌被固定成一组”，与展示顺序、花色排序无关。
 */
export function groupCardsKey(cards: readonly Card[]): string {
  return cards
    .map((card) => card.id)
    .sort()
    .join('|');
}

/**
 * 【智能理牌】把 HandDecomposer 生成的一套推荐方案转换为界面分组（带“同花顺”“4炸”等标签）。
 * 分组按价值排序（炸弹 / 同花顺在前，组内按牌力从大到小），不重不漏覆盖整手牌。
 */
export function decompositionToGroups(
  decomposition: HandDecomposition,
  level: Level,
): HandGroup[] {
  const groups = decomposition.groups.map((group) => ({
    label: group.label,
    kind: group.kind as HandGroupKind,
    cards: sortForDisplay(group.cards, level),
    isBomb: group.isBomb,
    priority: GROUP_PRIORITY[group.kind],
    value: group.value,
  }));
  groups.sort((a, b) => {
    if (a.priority !== b.priority) return a.priority - b.priority;
    if (a.value !== b.value) return b.value - a.value;
    return a.cards.length - b.cards.length;
  });
  return groups.map(({ label, kind, cards, isBomb }) => ({ label, kind, cards, isBomb }));
}
