/**
 * 最优拆牌器（HandDecomposer）
 *
 * 给定手牌与当前级数（含红心逢人配），把整手牌拆成多个合法牌组，
 * 目标是：
 *   1. 总出牌手数最少；
 *   2. 在同等手数下尽量保留炸弹价值（炸弹等级越高越好）；
 *   3. 避免把红心逢人配浪费在低点数的小对子 / 小单张上。
 *
 * 实现采用多种启发式模式（炸弹优先 / 顺子优先 / 逢人配留给炸弹 /
 * 三带二优先）分别贪心拆解，再用统一评分函数选出最优方案。
 * 拆解过程只使用当前手牌与级数，不含任何牌局信息。
 */

import { BOMB_TIER, NORMAL_RANKS, SUITS } from '../types';
import type {
  BombTierValue,
  Card,
  EvaluatedHand,
  Level,
  NormalRank,
  PatternKind,
  Rank,
} from '../types';
import { effectiveRankValue, evaluate, evaluateAs, isWildCard } from '../CardEvaluator';
import { returnableCards } from '../TributeManager';

/** 拆解出的一个牌组 */
export interface DecomposedGroup {
  readonly cards: readonly Card[];
  readonly hand: EvaluatedHand;
  readonly kind: PatternKind;
  readonly value: number;
  readonly isBomb: boolean;
  readonly bombTier: BombTierValue;
  readonly wildsUsed: number;
}

export interface HandDecomposition {
  readonly level: Level;
  readonly groups: readonly DecomposedGroup[];
  /** 总出牌手数 */
  readonly handCount: number;
  /** 保留的炸弹价值（炸弹等级 × 100 + 点数之和） */
  readonly bombValue: number;
  /** 被浪费在低点数小对子 / 小单张上的逢人配张数 */
  readonly wildsWasted: number;
}

const EMPTY_DECOMPOSITION: HandDecomposition = {
  level: '2',
  groups: [],
  handCount: 0,
  bombValue: 0,
  wildsWasted: 0,
};

/** 内部工作牌组 */
interface WorkingGroup {
  kind: PatternKind;
  cards: Card[];
  value: number;
  mainRank: Rank;
  bombTier: BombTierValue;
  wildsUsed: number;
  wastedWilds: number;
}

interface BuildState {
  readonly level: Level;
  readonly byRank: Map<NormalRank, Card[]>;
  readonly wilds: Card[];
  readonly smallJokers: Card[];
  readonly bigJokers: Card[];
  readonly groups: WorkingGroup[];
}

function seqRank(value: number): NormalRank {
  if (value === 1 || value === 14) return 'A';
  return NORMAL_RANKS[value - 2];
}

function bombTierForSize(size: number): BombTierValue {
  switch (size) {
    case 4:
      return BOMB_TIER.FOUR;
    case 5:
      return BOMB_TIER.FIVE;
    case 6:
      return BOMB_TIER.SIX;
    case 7:
      return BOMB_TIER.SEVEN;
    default:
      return BOMB_TIER.EIGHT;
  }
}

/** 逢人配用于低点数对子 / 三张时视为浪费（用在高牌、顺子、炸弹上不算浪费） */
function wastedWildsOf(kind: PatternKind, value: number, wildsUsed: number): number {
  if (wildsUsed <= 0) return 0;
  if ((kind === 'pair' || kind === 'triple') && value <= 10) return wildsUsed;
  return 0;
}

function createState(hand: readonly Card[], level: Level): BuildState {
  const byRank = new Map<NormalRank, Card[]>();
  const wilds: Card[] = [];
  const smallJokers: Card[] = [];
  const bigJokers: Card[] = [];

  for (const card of hand) {
    if (isWildCard(card, level)) {
      wilds.push(card);
    } else if (card.rank === 'smallJoker') {
      smallJokers.push(card);
    } else if (card.rank === 'bigJoker') {
      bigJokers.push(card);
    } else {
      const group = byRank.get(card.rank) ?? [];
      group.push(card);
      byRank.set(card.rank, group);
    }
  }
  return { level, byRank, wilds, smallJokers, bigJokers, groups: [] };
}

function pushGroup(state: BuildState, group: WorkingGroup): void {
  state.groups.push(group);
}

function takeFromRank(state: BuildState, rank: NormalRank, count: number): Card[] {
  const list = state.byRank.get(rank);
  if (!list || list.length < count) return [];
  const picked = list.splice(0, count);
  if (list.length === 0) state.byRank.delete(rank);
  return picked;
}

function countOfRank(state: BuildState, rank: NormalRank): number {
  return state.byRank.get(rank)?.length ?? 0;
}

// ---------------------------------------------------------------------------
// 自然牌组提取
// ---------------------------------------------------------------------------

/** 同花顺：5 张同花连续自然牌（不使用逢人配） */
function extractNaturalStraightFlush(state: BuildState): boolean {
  for (const suit of SUITS) {
    for (let start = 1; start <= 10; start += 1) {
      const picked: Card[] = [];
      let ok = true;
      for (let value = start; value < start + 5; value += 1) {
        const rank = seqRank(value);
        const card = (state.byRank.get(rank) ?? []).find((item) => item.suit === suit);
        if (!card) {
          ok = false;
          break;
        }
        picked.push(card);
      }
      if (!ok) continue;
      for (const card of picked) {
        const rank = card.rank as NormalRank;
        const list = state.byRank.get(rank) ?? [];
        const index = list.findIndex((item) => item.id === card.id);
        if (index >= 0) list.splice(index, 1);
        if (list.length === 0) state.byRank.delete(rank);
      }
      pushGroup(state, {
        kind: 'straightFlush',
        cards: picked,
        value: start + 4,
        mainRank: seqRank(start + 4),
        bombTier: BOMB_TIER.STRAIGHT_FLUSH,
        wildsUsed: 0,
        wastedWilds: 0,
      });
      return true;
    }
  }
  return false;
}

/** 天王炸：2 小王 + 2 大王 */
function extractJokerBomb(state: BuildState): void {
  if (state.smallJokers.length >= 2 && state.bigJokers.length >= 2) {
    const cards = [
      ...state.smallJokers.splice(0, 2),
      ...state.bigJokers.splice(0, 2),
    ];
    pushGroup(state, {
      kind: 'jokerBomb',
      cards,
      value: 17,
      mainRank: 'bigJoker',
      bombTier: BOMB_TIER.JOKER,
      wildsUsed: 0,
      wastedWilds: 0,
    });
  }
}

/** 自然炸弹：4 - 8 张同点数（不使用逢人配） */
function extractNaturalBombs(state: BuildState): void {
  for (const rank of NORMAL_RANKS) {
    const list = state.byRank.get(rank);
    if (!list || list.length < 4) continue;
    const cards = list.splice(0, list.length);
    state.byRank.delete(rank);
    pushGroup(state, {
      kind: 'bomb',
      cards,
      value: effectiveRankValue(rank, state.level),
      mainRank: rank,
      bombTier: bombTierForSize(cards.length),
      wildsUsed: 0,
      wastedWilds: 0,
    });
  }
}

/** 自然钢板 / 连对 / 顺子（不使用逢人配），返回是否成功提取一组 */
function extractNaturalSequence(
  state: BuildState,
  kind: 'steelPlate' | 'consecutivePairs' | 'straight',
): boolean {
  if (kind === 'steelPlate') {
    for (let start = 1; start <= 13; start += 1) {
      const r1 = seqRank(start);
      const r2 = seqRank(start + 1);
      if (r1 === r2) continue;
      if (countOfRank(state, r1) < 3 || countOfRank(state, r2) < 3) continue;
      const cards = [...takeFromRank(state, r1, 3), ...takeFromRank(state, r2, 3)];
      pushGroup(state, {
        kind: 'steelPlate',
        cards,
        value: start + 1,
        mainRank: r2,
        bombTier: BOMB_TIER.NONE,
        wildsUsed: 0,
        wastedWilds: 0,
      });
      return true;
    }
    return false;
  }

  if (kind === 'consecutivePairs') {
    for (let start = 1; start <= 12; start += 1) {
      const ranks = [seqRank(start), seqRank(start + 1), seqRank(start + 2)];
      if (new Set(ranks).size !== ranks.length) continue;
      if (ranks.some((rank) => countOfRank(state, rank) < 2)) continue;
      const cards = ranks.flatMap((rank) => takeFromRank(state, rank, 2));
      pushGroup(state, {
        kind: 'consecutivePairs',
        cards,
        value: start + 2,
        mainRank: ranks[2],
        bombTier: BOMB_TIER.NONE,
        wildsUsed: 0,
        wastedWilds: 0,
      });
      return true;
    }
    return false;
  }

  for (let start = 1; start <= 10; start += 1) {
    const ranks = [0, 1, 2, 3, 4].map((offset) => seqRank(start + offset));
    if (new Set(ranks).size !== ranks.length) continue;
    if (ranks.some((rank) => countOfRank(state, rank) < 1)) continue;
    const cards = ranks.flatMap((rank) => takeFromRank(state, rank, 1));
    pushGroup(state, {
      kind: 'straight',
      cards,
      value: start + 4,
      mainRank: ranks[4],
      bombTier: BOMB_TIER.NONE,
      wildsUsed: 0,
      wastedWilds: 0,
    });
    return true;
  }
  return false;
}

function exhaustNaturalSequences(state: BuildState): void {
  // 优先级：钢板（2 连三张）→ 连对（3 连对）→ 顺子
  loop: while (true) {
    for (const kind of ['steelPlate', 'consecutivePairs', 'straight'] as const) {
      if (extractNaturalSequence(state, kind)) continue loop;
    }
    break;
  }
}


// ---------------------------------------------------------------------------
// 逢人配补齐顺子 / 连对 / 钢板
// ---------------------------------------------------------------------------

interface WildSequencePlan {
  readonly kind: 'steelPlate' | 'consecutivePairs' | 'straight';
  readonly start: number;
  readonly missing: number;
  readonly picks: readonly { readonly rank: NormalRank; readonly count: number }[];
}

function findBestWildSequence(
  state: BuildState,
  kind: 'steelPlate' | 'consecutivePairs' | 'straight',
): WildSequencePlan | null {
  const windowLength = kind === 'straight' ? 5 : kind === 'consecutivePairs' ? 3 : 2;
  const copies = kind === 'straight' ? 1 : kind === 'consecutivePairs' ? 2 : 3;
  const minNaturals = kind === 'straight' ? 3 : 4;
  const maxStart = 15 - windowLength;
  let best: WildSequencePlan | null = null;

  for (let start = 1; start <= maxStart; start += 1) {
    const picks: { rank: NormalRank; count: number }[] = [];
    let missing = 0;
    let naturals = 0;
    for (let value = start; value < start + windowLength; value += 1) {
      const rank = seqRank(value);
      const have = Math.min(copies, countOfRank(state, rank));
      missing += copies - have;
      naturals += have;
      if (have > 0) picks.push({ rank, count: have });
    }
    if (missing <= 0 || missing > state.wilds.length) continue;
    if (naturals < minNaturals) continue;
    if (!best || missing < best.missing) best = { kind, start, missing, picks };
  }
  return best;
}

function exhaustWildSequences(state: BuildState): void {
  while (state.wilds.length > 0) {
    let plan: WildSequencePlan | null = null;
    for (const kind of ['steelPlate', 'consecutivePairs', 'straight'] as const) {
      const candidate = findBestWildSequence(state, kind);
      if (!candidate) continue;
      if (!plan || candidate.missing < plan.missing) plan = candidate;
    }
    if (!plan) break;

    const cards: Card[] = [];
    for (const pick of plan.picks) {
      cards.push(...takeFromRank(state, pick.rank, pick.count));
    }
    const wilds = state.wilds.splice(0, plan.missing);
    cards.push(...wilds);
    const endValue =
      plan.start + (plan.kind === 'straight' ? 4 : plan.kind === 'consecutivePairs' ? 2 : 1);
    pushGroup(state, {
      kind: plan.kind,
      cards,
      value: endValue,
      mainRank: seqRank(endValue),
      bombTier: BOMB_TIER.NONE,
      wildsUsed: plan.missing,
      wastedWilds: 0,
    });
  }
}


// ---------------------------------------------------------------------------
// 剩余牌分组与三带二合并
// ---------------------------------------------------------------------------

function groupLeftovers(state: BuildState): void {
  for (const rank of NORMAL_RANKS) {
    const list = state.byRank.get(rank);
    if (!list || list.length === 0) continue;
    const cards = list.splice(0, list.length);
    state.byRank.delete(rank);
    const value = effectiveRankValue(rank, state.level);
    const kind: PatternKind =
      cards.length >= 4 ? 'bomb' : cards.length === 3 ? 'triple' : cards.length === 2 ? 'pair' : 'single';
    pushGroup(state, {
      kind,
      cards,
      value,
      mainRank: rank,
      bombTier: cards.length >= 4 ? bombTierForSize(cards.length) : BOMB_TIER.NONE,
      wildsUsed: 0,
      wastedWilds: 0,
    });
  }

  // 大小王各自成对 / 成单（王不能用逢人配补齐）
  const jokerGroups: Array<{ list: Card[]; rank: Rank; value: number }> = [
    { list: state.smallJokers, rank: 'smallJoker', value: 16 },
    { list: state.bigJokers, rank: 'bigJoker', value: 17 },
  ];
  for (const joker of jokerGroups) {
    while (joker.list.length >= 2) {
      const cards = joker.list.splice(0, 2);
      pushGroup(state, {
        kind: 'pair',
        cards,
        value: joker.value,
        mainRank: joker.rank,
        bombTier: BOMB_TIER.NONE,
        wildsUsed: 0,
        wastedWilds: 0,
      });
    }
    if (joker.list.length === 1) {
      const cards = joker.list.splice(0, 1);
      pushGroup(state, {
        kind: 'single',
        cards,
        value: joker.value,
        mainRank: joker.rank,
        bombTier: BOMB_TIER.NONE,
        wildsUsed: 0,
        wastedWilds: 0,
      });
    }
  }
}

/** 把剩余的三张 + 对子合并成三带二（减少出牌手数） */
function mergeFullHouses(state: BuildState): void {
  let changed = true;
  while (changed) {
    changed = false;
    const triples = state.groups
      .map((group, index) => ({ group, index }))
      .filter((item) => item.group.kind === 'triple')
      .sort((a, b) => a.group.value - b.group.value);
    const pairs = state.groups
      .map((group, index) => ({ group, index }))
      .filter((item) => item.group.kind === 'pair')
      .sort((a, b) => a.group.value - b.group.value);

    outer: for (const triple of triples) {
      for (const pair of pairs) {
        if (triple.index === pair.index) continue;
        if (triple.group.mainRank === pair.group.mainRank) continue;
        const cards = [...triple.group.cards, ...pair.group.cards];
        if (!evaluateAs(cards, state.level, 'fullHouse')) continue;
        const merged: WorkingGroup = {
          kind: 'fullHouse',
          cards,
          value: triple.group.value,
          mainRank: triple.group.mainRank,
          bombTier: BOMB_TIER.NONE,
          wildsUsed: triple.group.wildsUsed + pair.group.wildsUsed,
          wastedWilds: triple.group.wastedWilds + pair.group.wastedWilds,
        };
        const removeIndex = Math.max(triple.index, pair.index);
        const keepIndex = Math.min(triple.index, pair.index);
        state.groups[keepIndex] = merged;
        state.groups.splice(removeIndex, 1);
        changed = true;
        break outer;
      }
    }
  }
}


// ---------------------------------------------------------------------------
// 剩余逢人配的智能去向
// ---------------------------------------------------------------------------

function upgradeWithWild(group: WorkingGroup, wild: Card): WorkingGroup | null {
  const cards = [...group.cards, wild];
  if (group.kind === 'triple' && group.cards.length === 3) {
    return {
      kind: 'bomb',
      cards,
      value: group.value,
      mainRank: group.mainRank,
      bombTier: bombTierForSize(4),
      wildsUsed: group.wildsUsed + 1,
      wastedWilds: 0,
    };
  }
  if (group.kind === 'bomb' && group.cards.length < 8) {
    return {
      kind: 'bomb',
      cards,
      value: group.value,
      mainRank: group.mainRank,
      bombTier: bombTierForSize(cards.length),
      wildsUsed: group.wildsUsed + 1,
      wastedWilds: 0,
    };
  }
  if (group.kind === 'pair') {
    if (group.mainRank === 'smallJoker' || group.mainRank === 'bigJoker') return null;
    const wildsUsed = group.wildsUsed + 1;
    return {
      kind: 'triple',
      cards,
      value: group.value,
      mainRank: group.mainRank,
      bombTier: BOMB_TIER.NONE,
      wildsUsed,
      wastedWilds: wastedWildsOf('triple', group.value, wildsUsed),
    };
  }
  if (group.kind === 'single') {
    if (group.mainRank === 'smallJoker' || group.mainRank === 'bigJoker') return null;
    const wildsUsed = group.wildsUsed + 1;
    return {
      kind: 'pair',
      cards,
      value: group.value,
      mainRank: group.mainRank,
      bombTier: BOMB_TIER.NONE,
      wildsUsed,
      wastedWilds: wastedWildsOf('pair', group.value, wildsUsed),
    };
  }
  return null;
}

interface DecompScore {
  readonly cost: number;
  readonly bombValue: number;
  readonly handCount: number;
  readonly wildsWasted: number;
}

function scoreWorkingGroups(
  groups: readonly WorkingGroup[],
  remainingWilds: number,
): DecompScore {
  let wildsWasted = 0;
  let bombValue = 0;
  for (const group of groups) {
    wildsWasted += group.wastedWilds;
    if (group.bombTier > 0) bombValue += group.bombTier * 100 + group.value;
  }
  const handCount = groups.length + remainingWilds;
  return { cost: handCount + 1.2 * wildsWasted, bombValue, handCount, wildsWasted };
}

function isBetterScore(candidate: DecompScore, current: DecompScore): boolean {
  if (Math.abs(candidate.cost - current.cost) > 1e-9) return candidate.cost < current.cost;
  if (candidate.bombValue !== current.bombValue) return candidate.bombValue > current.bombValue;
  return candidate.handCount < current.handCount;
}

function attachWildsGreedily(state: BuildState): void {
  while (state.wilds.length > 0) {
    const wild = state.wilds[0];
    const remainingWilds = state.wilds.length - 1;
    let best: { index: number | null; group: WorkingGroup; score: DecompScore } | null = null;

    for (let index = 0; index < state.groups.length; index += 1) {
      const upgraded = upgradeWithWild(state.groups[index], wild);
      if (!upgraded) continue;
      const next = [...state.groups];
      next[index] = upgraded;
      const score = scoreWorkingGroups(next, remainingWilds);
      if (!best || isBetterScore(score, best.score)) best = { index, group: upgraded, score };
    }

    // 兜底：逢人配单独作为一张强单牌（不轻易浪费在低点数小对子 / 单张上）
    const standalone: WorkingGroup = {
      kind: 'single',
      cards: [wild],
      value: effectiveRankValue(state.level, state.level),
      mainRank: state.level,
      bombTier: BOMB_TIER.NONE,
      wildsUsed: 1,
      wastedWilds: 0,
    };
    const standaloneScore = scoreWorkingGroups([...state.groups, standalone], remainingWilds);
    if (!best || isBetterScore(standaloneScore, best.score)) {
      best = { index: null, group: standalone, score: standaloneScore };
    }

    state.wilds.shift();
    if (best.index === null) state.groups.push(best.group);
    else state.groups[best.index] = best.group;
  }
}


// ---------------------------------------------------------------------------
// 收尾：转换为合法牌型、多种拆解模式与最优选择
// ---------------------------------------------------------------------------

function finalizeWorkingGroups(working: readonly WorkingGroup[], level: Level): WorkingGroup[] {
  const result: WorkingGroup[] = [];
  for (const group of working) {
    let hand = evaluateAs(group.cards, level, group.kind);
    if (!hand) hand = evaluate(group.cards, level);
    if (!hand) {
      // 理论上不会发生；防御性降级为单张，保证拆解结果一定合法
      for (const card of group.cards) {
        result.push({
          kind: 'single',
          cards: [card],
          value: effectiveRankValue(card.rank, level),
          mainRank: card.rank,
          bombTier: BOMB_TIER.NONE,
          wildsUsed: isWildCard(card, level) ? 1 : 0,
          wastedWilds: 0,
        });
      }
      continue;
    }
    result.push({
      kind: hand.kind,
      cards: [...group.cards],
      value: hand.value,
      mainRank: hand.mainRank,
      bombTier: hand.bombTier,
      wildsUsed: group.wildsUsed,
      wastedWilds: group.wastedWilds,
    });
  }
  return result;
}

function buildDecomposition(
  working: readonly WorkingGroup[],
  level: Level,
  wildsRemaining: number,
): HandDecomposition {
  const score = scoreWorkingGroups(working, wildsRemaining);
  const groups: DecomposedGroup[] = working.map((group) => {
    const hand = (evaluateAs(group.cards, level, group.kind) ?? evaluate(group.cards, level))!;
    return {
      cards: [...group.cards],
      hand,
      kind: hand.kind,
      value: hand.value,
      isBomb: hand.bombTier > BOMB_TIER.NONE,
      bombTier: hand.bombTier,
      wildsUsed: group.wildsUsed,
    };
  });
  return {
    level,
    groups,
    handCount: score.handCount,
    bombValue: score.bombValue,
    wildsWasted: score.wildsWasted,
  };
}

type DecomposeMode = 'bombsFirst' | 'sequencesFirst' | 'wildForBombs' | 'fullHouseFirst';

function runMode(hand: readonly Card[], level: Level, mode: DecomposeMode): HandDecomposition {
  const state = createState(hand, level);

  // 同花顺与天王炸永远优先识别
  while (extractNaturalStraightFlush(state)) {
    /* 继续提取 */
  }
  extractJokerBomb(state);

  if (mode === 'sequencesFirst') {
    exhaustNaturalSequences(state);
    extractNaturalBombs(state);
  } else {
    extractNaturalBombs(state);
    exhaustNaturalSequences(state);
  }

  if (mode !== 'wildForBombs') exhaustWildSequences(state);

  groupLeftovers(state);

  if (mode === 'fullHouseFirst') {
    mergeFullHouses(state);
    attachWildsGreedily(state);
    mergeFullHouses(state);
  } else {
    attachWildsGreedily(state);
    mergeFullHouses(state);
  }

  const working = finalizeWorkingGroups(state.groups, level);
  return buildDecomposition(working, level, state.wilds.length);
}

function decompositionSignature(groups: readonly DecomposedGroup[]): string {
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

function isBetterDecomposition(candidate: HandDecomposition, current: HandDecomposition): boolean {
  const candCost = candidate.handCount + 1.2 * candidate.wildsWasted;
  const currCost = current.handCount + 1.2 * current.wildsWasted;
  if (Math.abs(candCost - currCost) > 1e-9) return candCost < currCost;
  if (candidate.bombValue !== current.bombValue) return candidate.bombValue > current.bombValue;
  if (candidate.handCount !== current.handCount) return candidate.handCount < current.handCount;
  const candSig = decompositionSignature(candidate.groups);
  const currSig = decompositionSignature(current.groups);
  if (candSig === currSig) return false;
  return candSig < currSig;
}


const DECOMP_CACHE = new Map<string, HandDecomposition>();
const DECOMP_CACHE_LIMIT = 4000;

function cacheKey(hand: readonly Card[], level: Level): string {
  return `${level}#${hand
    .map((card) => card.id)
    .sort()
    .join(',')}`;
}

/**
 * 最优拆牌：给定手牌与当前级数，返回“总出牌手数最少、炸弹价值保留最大、
 * 不轻易浪费逢人配”的牌组方案。结果按手牌缓存，供策略与推演复用。
 */
export function decomposeHand(hand: readonly Card[], level: Level): HandDecomposition {
  if (hand.length === 0) return { ...EMPTY_DECOMPOSITION, level };
  const key = cacheKey(hand, level);
  const cached = DECOMP_CACHE.get(key);
  if (cached) return cached;

  const modes: readonly DecomposeMode[] = [
    'bombsFirst',
    'sequencesFirst',
    'wildForBombs',
    'fullHouseFirst',
  ];
  let best: HandDecomposition | null = null;
  for (const mode of modes) {
    const candidate = runMode(hand, level, mode);
    if (!best || isBetterDecomposition(candidate, best)) best = candidate;
  }
  const result = best ?? EMPTY_DECOMPOSITION;
  if (DECOMP_CACHE.size >= DECOMP_CACHE_LIMIT) DECOMP_CACHE.clear();
  DECOMP_CACHE.set(key, result);
  return result;
}

// ---------------------------------------------------------------------------
// 智能还贡：选出“拆掉后不破坏顺子 / 炸弹 / 连对的最孤立 ≤10 废牌”
// ---------------------------------------------------------------------------

export function chooseSmartReturnCard(hand: readonly Card[], level: Level): Card | null {
  const pool = returnableCards(hand, level);
  if (pool.length === 0) return null;
  const base = decomposeHand(hand, level);

  let bestCard: Card | null = null;
  let bestKey: readonly [number, number, number, number, string] | null = null;

  for (const card of pool) {
    const remaining = hand.filter((item) => item.id !== card.id);
    const after = decomposeHand(remaining, level);
    const group = base.groups.find((item) => item.cards.some((c) => c.id === card.id));
    const breaksStructure =
      group !== undefined &&
      (group.isBomb ||
        group.kind === 'straight' ||
        group.kind === 'consecutivePairs' ||
        group.kind === 'steelPlate')
        ? 1
        : 0;
    const bombValueLoss = Math.max(0, base.bombValue - after.bombValue);
    const key: readonly [number, number, number, number, string] = [
      breaksStructure,
      bombValueLoss,
      after.handCount,
      effectiveRankValue(card.rank, level),
      card.id,
    ];
    if (!bestKey || compareKeys(key, bestKey) < 0) {
      bestCard = card;
      bestKey = key;
    }
  }
  return bestCard;
}

function compareKeys(
  a: readonly [number, number, number, number, string],
  b: readonly [number, number, number, number, string],
): number {
  for (let index = 0; index < 4; index += 1) {
    const diff = (a[index] as number) - (b[index] as number);
    if (diff !== 0) return diff;
  }
  const aId = a[4] as string;
  const bId = b[4] as string;
  if (aId === bId) return 0;
  return aId < bId ? -1 : 1;
}

