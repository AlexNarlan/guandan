/**
 * 【按牌型理顺】：贪心提取手牌中的组合牌型，便于玩家一眼看清手牌结构
 *
 * 提取优先级（与常见掼蛋理牌习惯一致）：
 *   天王炸 → 同花顺 → 普通炸弹（4 - 8 张）→ 钢板 → 三连对 → 顺子
 * - 逢人配（红桃级牌）不参与组合提取，单独成组置顶，避免被“藏”进顺子里；
 * - 剩余散牌按 三张 / 对子 / 单张 归组，组内按牌力从大到小排列；
 * - 输出的 cards 为各组 cards 依次拼接，与 groups 完全一致，不重不漏。
 */

import { NORMAL_RANKS, SUITS } from './types';
import type { Card, Level, NormalRank, PatternKind, Rank, Suit } from './types';
import { effectiveRankValue, isWildCard } from './CardEvaluator';
import type { HandDecomposition } from './ai/HandDecomposer';

export type HandGroupKind = PatternKind | 'wild' | 'triple' | 'pair' | 'single';

export interface HandGroup {
  /** 极简小标签（如“同花顺”“4炸”“钢板”） */
  readonly label: string;
  readonly kind: HandGroupKind;
  readonly cards: readonly Card[];
  readonly isBomb: boolean;
}

export interface PatternSortResult {
  readonly groups: readonly HandGroup[];
  /** 与 groups 完全一致的扁平手牌顺序 */
  readonly cards: readonly Card[];
}

function seqRank(value: number): NormalRank {
  if (value === 1 || value === 14) return 'A';
  return NORMAL_RANKS[value - 2];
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

function removeCards(pool: Card[], cards: readonly Card[]): void {
  const ids = new Set(cards.map((card) => card.id));
  for (let i = pool.length - 1; i >= 0; i -= 1) {
    if (ids.has(pool[i].id)) pool.splice(i, 1);
  }
}

function cardsOfRank(pool: readonly Card[], rank: Rank, count: number): Card[] {
  const matched = pool.filter((card) => card.rank === rank);
  return matched.length >= count ? matched.slice(0, count) : [];
}

interface ExtractedCombo {
  readonly label: string;
  readonly kind: HandGroupKind;
  readonly cards: Card[];
  readonly isBomb: boolean;
  /** 同类排序用：序列最大点数或有效点数 */
  readonly value: number;
}

function sortCombos(combos: ExtractedCombo[]): ExtractedCombo[] {
  return [...combos].sort((a, b) => b.value - a.value);
}

/** 同花顺：反复找 5 张同花连牌（优先高序列），A 可作 1 或 14 */
function extractStraightFlushes(pool: Card[], level: Level): ExtractedCombo[] {
  const found: ExtractedCombo[] = [];
  for (;;) {
    let picked: Card[] | null = null;
    let topValue = 0;
    for (const suit of SUITS) {
      for (let start = 10; start >= 1; start -= 1) {
        const needed: Card[] = [];
        let complete = true;
        for (let value = start; value < start + 5; value += 1) {
          const card = pool.find((item) => item.rank === seqRank(value) && item.suit === suit);
          if (!card) {
            complete = false;
            break;
          }
          needed.push(card);
        }
        if (complete) {
          picked = needed;
          topValue = start + 4;
          break;
        }
      }
      if (picked) break;
    }
    if (!picked) break;
    removeCards(pool, picked);
    found.push({
      label: '同花顺',
      kind: 'straightFlush',
      cards: sortForDisplay(picked, level),
      isBomb: true,
      value: topValue,
    });
  }
  return sortCombos(found);
}

/** 普通炸弹：同点数 4 张及以上整组提出（2 副牌最多 8 张） */
function extractBombs(pool: Card[], level: Level): ExtractedCombo[] {
  const found: ExtractedCombo[] = [];
  const groups = new Map<NormalRank, Card[]>();
  for (const card of pool) {
    if (card.rank === 'smallJoker' || card.rank === 'bigJoker') continue;
    const list = groups.get(card.rank) ?? [];
    list.push(card);
    groups.set(card.rank, list);
  }
  for (const [rank, group] of groups) {
    if (group.length < 4) continue;
    const picked = group.slice(0, 8);
    removeCards(pool, picked);
    found.push({
      label: `${picked.length}炸`,
      kind: 'bomb',
      cards: sortForDisplay(picked, level),
      isBomb: true,
      value: effectiveRankValue(rank, level),
    });
  }
  return sortCombos(found);
}

/** 通用连续窗口提取：每个点数取 copiesPerRank 张，窗口长度 windowLength */
function extractSequence(
  pool: Card[],
  level: Level,
  config: {
    readonly windowLength: number;
    readonly copiesPerRank: number;
    readonly maxStart: number;
    readonly label: string;
    readonly kind: HandGroupKind;
  },
): ExtractedCombo[] {
  const found: ExtractedCombo[] = [];
  for (;;) {
    let picked: Card[] | null = null;
    let topValue = 0;
    for (let start = config.maxStart; start >= 1; start -= 1) {
      const needed: Card[] = [];
      let complete = true;
      for (let value = start; value < start + config.windowLength; value += 1) {
        const part = cardsOfRank(pool, seqRank(value), config.copiesPerRank);
        if (part.length < config.copiesPerRank) {
          complete = false;
          break;
        }
        needed.push(...part);
      }
      if (complete) {
        picked = needed;
        topValue = start + config.windowLength - 1;
        break;
      }
    }
    if (!picked) break;
    removeCards(pool, picked);
    found.push({
      label: config.label,
      kind: config.kind,
      cards: sortForDisplay(picked, level),
      isBomb: false,
      value: topValue,
    });
  }
  return sortCombos(found);
}

function extractSteelPlates(pool: Card[], level: Level): ExtractedCombo[] {
  return extractSequence(pool, level, {
    windowLength: 2,
    copiesPerRank: 3,
    maxStart: 13,
    label: '钢板',
    kind: 'steelPlate',
  });
}

function extractConsecutivePairs(pool: Card[], level: Level): ExtractedCombo[] {
  return extractSequence(pool, level, {
    windowLength: 3,
    copiesPerRank: 2,
    maxStart: 12,
    label: '三连对',
    kind: 'consecutivePairs',
  });
}

function extractStraights(pool: Card[], level: Level): ExtractedCombo[] {
  return extractSequence(pool, level, {
    windowLength: 5,
    copiesPerRank: 1,
    maxStart: 10,
    label: '顺子',
    kind: 'straight',
  });
}

/**
 * 按牌型理顺手牌（不修改入参）：
 * 返回分组视图 groups 与扁平手牌顺序 cards。
 */
export function sortHandByPattern(cards: readonly Card[], level: Level): PatternSortResult {
  const wilds = sortForDisplay(
    cards.filter((card) => isWildCard(card, level)),
    level,
  );
  const pool = cards.filter((card) => !isWildCard(card, level));
  const groups: HandGroup[] = [];

  // 逢人配单独置顶展示
  if (wilds.length > 0) {
    groups.push({ label: '逢人配', kind: 'wild', cards: wilds, isBomb: false });
  }

  // 1. 天王炸（2 小王 + 2 大王）
  const smallJokers = pool.filter((card) => card.rank === 'smallJoker');
  const bigJokers = pool.filter((card) => card.rank === 'bigJoker');
  if (smallJokers.length >= 2 && bigJokers.length >= 2) {
    const jokerBomb = [...bigJokers.slice(0, 2), ...smallJokers.slice(0, 2)];
    removeCards(pool, jokerBomb);
    groups.push({
      label: '天王炸',
      kind: 'jokerBomb',
      cards: sortForDisplay(jokerBomb, level),
      isBomb: true,
    });
  }

  const pushCombo = (combo: ExtractedCombo): void => {
    groups.push({
      label: combo.label,
      kind: combo.kind,
      cards: combo.cards,
      isBomb: combo.isBomb,
    });
  };

  // 2. 同花顺 → 3. 普通炸弹 → 4. 钢板 → 5. 三连对 → 6. 顺子
  extractStraightFlushes(pool, level).forEach(pushCombo);
  extractBombs(pool, level).forEach(pushCombo);
  extractSteelPlates(pool, level).forEach(pushCombo);
  extractConsecutivePairs(pool, level).forEach(pushCombo);
  extractStraights(pool, level).forEach(pushCombo);

  // 剩余散牌：三张 / 对子 / 单张
  const leftovers = sortForDisplay(pool, level);
  const byRank = new Map<Rank, Card[]>();
  for (const card of leftovers) {
    const list = byRank.get(card.rank) ?? [];
    list.push(card);
    byRank.set(card.rank, list);
  }
  const tripleCards: Card[] = [];
  const pairCards: Card[] = [];
  const singleCards: Card[] = [];
  for (const group of byRank.values()) {
    if (group.length >= 3) tripleCards.push(...group);
    else if (group.length === 2) pairCards.push(...group);
    else singleCards.push(...group);
  }
  if (tripleCards.length > 0) {
    groups.push({ label: '三张', kind: 'triple', cards: tripleCards, isBomb: false });
  }
  if (pairCards.length > 0) {
    groups.push({ label: '对子', kind: 'pair', cards: pairCards, isBomb: false });
  }
  if (singleCards.length > 0) {
    groups.push({ label: '单张', kind: 'single', cards: singleCards, isBomb: false });
  }

  return { groups, cards: groups.flatMap((group) => [...group.cards]) };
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
