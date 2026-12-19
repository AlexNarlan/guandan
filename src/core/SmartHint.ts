/**
 * 智能【提示】：在 HintEngine 的全量合法候选之上，复用 HandDecomposer 的拆牌方案
 * 与中 / 高级 AI 的出牌评估排序逻辑：
 *
 * 1. 优先推荐手里的孤立单张 / 对子或低代价组合（低点数、少用逢人配、不拆结构）；
 * 2. 严禁在有普通单张可用时，为了出单张而拆散同花顺、炸弹、钢板或三连对；
 * 3. 炸弹永远排在常规牌型之后，炸弹内部按等级从小到大。
 */

import type { Card, EvaluatedHand, Level, PatternKind } from './types';
import { collectHintPlays, hintPlayKey } from './HintEngine';
import type { HintPlay } from './HintEngine';
import { decomposeHand, highValueCardIds, patternGroupLabel } from './ai/HandDecomposer';
import type { HandDecomposition } from './ai/HandDecomposer';

export interface SmartHintPlay extends HintPlay {
  /** 拆散结构代价：0 = 不拆；1 = 拆小组合 / 顺子；2 = 拆炸弹（含同花顺） */
  readonly penalty: number;
  /** 是否拆散了同花顺 / 炸弹 / 天王炸 / 钢板 / 三连对 */
  readonly hardBreak: boolean;
}

interface BreakInfo {
  readonly penalty: number;
  readonly hardBreak: boolean;
}

/** 分析一手候选牌会拆散当前拆牌方案里的哪些牌组 */
function analyzeBreak(
  cards: readonly Card[],
  kind: PatternKind,
  decomposition: HandDecomposition,
): BreakInfo {
  const ids = new Set(cards.map((card) => card.id));
  let penalty = 0;
  let hardBreak = false;
  for (const group of decomposition.groups) {
    let overlap = 0;
    for (const card of group.cards) {
      if (ids.has(card.id)) overlap += 1;
    }
    if (overlap === 0) continue;
    // 只有打出的牌张与牌型解释都与该牌组完全一致时才算完整打出、不惩罚
    if (
      overlap === group.cards.length &&
      cards.length === group.cards.length &&
      kind === group.kind
    ) {
      continue;
    }
    const isBombGroup =
      group.isBomb || group.kind === 'straightFlush' || group.kind === 'jokerBomb';
    if (isBombGroup) {
      penalty = Math.max(penalty, 2);
      hardBreak = true;
    } else if (group.kind === 'steelPlate' || group.kind === 'consecutivePairs') {
      penalty = Math.max(penalty, 1);
      hardBreak = true;
    } else if (group.kind === 'straight' || group.kind === 'fullHouse') {
      penalty = Math.max(penalty, 1);
    } else if (group.kind === 'triple' || group.kind === 'pair') {
      penalty = Math.max(penalty, 1);
    }
  }
  return { penalty, hardBreak };
}

/**
 * 去重合并两种手牌顺序下的候选：
 * - 原始顺序：保证能枚举到拆牌方案里的完整组合（如恰好那 5 张同花顺 / 顺子）；
 * - 自由牌优先顺序：把高价值组合里的牌排到同点数后位，便于凑出“不拆高价值组合”的等价牌组
 *   （例如三张 5 里避开同花顺那张 5，用另外两张自由 5 组成对子）。
 */
function collectSmartCandidates(
  hand: readonly Card[],
  orderedHand: readonly Card[],
  level: Level,
  lastPlay: EvaluatedHand | null,
): HintPlay[] {
  const merged: HintPlay[] = [];
  const seen = new Set<string>();
  const add = (play: HintPlay): void => {
    const ids = play.cards
      .map((card) => card.id)
      .sort()
      .join('|');
    const key = `${play.hand.kind}#${ids}`;
    if (seen.has(key)) return;
    seen.add(key);
    merged.push(play);
  };
  for (const play of collectHintPlays(hand, level, lastPlay)) add(play);
  for (const play of collectHintPlays(orderedHand, level, lastPlay)) add(play);
  return merged;
}

/** 把高价值组合里的牌排到同点数后面（自由牌优先），供凑牌时避开高价值组合 */
function orderFreeCardsFirst(hand: readonly Card[], decomposition: HandDecomposition): Card[] {
  const protectedIds = highValueCardIds(decomposition);
  if (protectedIds.size === 0) return [...hand];
  const free: Card[] = [];
  const kept: Card[] = [];
  for (const card of hand) {
    if (protectedIds.has(card.id)) kept.push(card);
    else free.push(card);
  }
  return [...free, ...kept];
}

const KIND_WEIGHT: Record<PatternKind, number> = {
  single: 0,
  pair: 1,
  triple: 2,
  fullHouse: 3,
  straight: 4,
  consecutivePairs: 5,
  steelPlate: 6,
  bomb: 7,
  straightFlush: 8,
  jokerBomb: 9,
};

function cardsSignature(play: HintPlay): string {
  return play.cards
    .map((card) => card.id)
    .sort()
    .join('|');
}

function compareTail(a: SmartHintPlay, b: SmartHintPlay): number {
  if (a.hand.value !== b.hand.value) return a.hand.value - b.hand.value;
  if (a.hand.kind !== b.hand.kind) return KIND_WEIGHT[a.hand.kind] - KIND_WEIGHT[b.hand.kind];
  if (a.hand.length !== b.hand.length) return a.hand.length - b.hand.length;
  const aSig = cardsSignature(a);
  const bSig = cardsSignature(b);
  if (aSig === bSig) return 0;
  return aSig < bSig ? -1 : 1;
}

/** 跟牌排序：沿用中 / 高级 AI 的评估顺序（不拆结构 → 少用逢人配 → 小牌），炸弹垫底 */
function compareFollowHints(a: SmartHintPlay, b: SmartHintPlay): number {
  const aBomb = a.isBomb ? 1 : 0;
  const bBomb = b.isBomb ? 1 : 0;
  if (aBomb !== bBomb) return aBomb - bBomb;
  if (aBomb === 1 && bBomb === 1 && a.hand.bombTier !== b.hand.bombTier) {
    return a.hand.bombTier - b.hand.bombTier;
  }
  if (a.penalty !== b.penalty) return a.penalty - b.penalty;
  if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
  return compareTail(a, b);
}

/** 领出排序：孤立小单 / 小对优先，控制牌（A、级牌、王）与炸弹靠后 */
function compareLeadHints(a: SmartHintPlay, b: SmartHintPlay): number {
  const aBomb = a.isBomb ? 1 : 0;
  const bBomb = b.isBomb ? 1 : 0;
  if (aBomb !== bBomb) return aBomb - bBomb;
  if (aBomb === 1 && bBomb === 1 && a.hand.bombTier !== b.hand.bombTier) {
    return a.hand.bombTier - b.hand.bombTier;
  }
  if (a.penalty !== b.penalty) return a.penalty - b.penalty;
  const aControl = a.hand.value >= 14 ? 1 : 0;
  const bControl = b.hand.value >= 14 ? 1 : 0;
  if (aControl !== bControl) return aControl - bControl;
  if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
  if (a.hand.value !== b.hand.value) return a.hand.value - b.hand.value;
  if (a.hand.kind !== b.hand.kind) return KIND_WEIGHT[a.hand.kind] - KIND_WEIGHT[b.hand.kind];
  if (a.hand.length !== b.hand.length) return b.hand.length - a.hand.length;
  const aSig = cardsSignature(a);
  const bSig = cardsSignature(b);
  if (aSig === bSig) return 0;
  return aSig < bSig ? -1 : 1;
}

/**
 * 智能提示：返回按“高价值组合保护 + AI 出牌评估”排序后的推荐方案列表。
 * decomposition 缺省时使用 decomposeHand 的最优拆牌方案。
 */
export function findSmartHintPlays(
  hand: readonly Card[],
  level: Level,
  lastPlay: EvaluatedHand | null,
  decomposition?: HandDecomposition | null,
): SmartHintPlay[] {
  if (hand.length === 0) return [];
  const plan = decomposition ?? decomposeHand(hand, level);
  const orderedHand = orderFreeCardsFirst(hand, plan);
  const raw = collectSmartCandidates(hand, orderedHand, level, lastPlay);
  if (raw.length === 0) return [];

  const scored: SmartHintPlay[] = raw.map((play) => {
    const info = analyzeBreak(play.cards, play.hand.kind, plan);
    return { ...play, penalty: info.penalty, hardBreak: info.hardBreak };
  });

  // 同牌型内若存在“不拆高价值组合”的安全方案，则剔除拆散方案（同花顺 / 炸弹 / 钢板 / 三连对）
  const safeByKind = new Set<PatternKind>();
  for (const option of scored) {
    if (option.isBomb || option.hardBreak) continue;
    safeByKind.add(option.hand.kind);
  }
  const filtered = scored.filter((option) => {
    if (option.isBomb) return true;
    if (!option.hardBreak) return true;
    return !safeByKind.has(option.hand.kind);
  });

  filtered.sort(lastPlay ? compareFollowHints : compareLeadHints);

  // 同一牌型解释（种类 + 张数 + 炸弹等级 + 点数）只保留排序最靠前的组合
  const seen = new Set<string>();
  const result: SmartHintPlay[] = [];
  for (const option of filtered) {
    const key = hintPlayKey(option);
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(option);
  }
  return result;
}

/** 组合的可读标签（含牌组名，如“单张 5”“同花顺 顶 9”） */
export function smartHintLabel(play: SmartHintPlay): string {
  return play.label || patternGroupLabel(play.hand.kind, play.hand.length);
}
