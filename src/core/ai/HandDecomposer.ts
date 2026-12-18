/**
 * 最优拆牌器（HandDecomposer）
 *
 * 给定手牌与当前级数（含红心逢人配），把整手牌拆成多个合法牌组，
 * 目标是：
 *   1. 总出牌手数最少；
 *   2. 在同等手数下尽量保留炸弹价值（炸弹等级越高越好）；
 *   3. 避免把红心逢人配浪费在低点数的小对子 / 小单张上。
 *
 * 实现采用多种启发式模式（手数最少 / 顺子钢板优先 / 连对三带二优先 /
 * 炸弹最多 / 残局动态推荐）分别贪心拆解，再用统一评分函数选出最优方案。
 * 拆解过程只使用当前手牌与级数；残局动态推荐额外只读取【场上已打出的明牌】
 * （与合规记牌器同源），绝不读取任何对手暗牌。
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
import { computeRemainingCards } from '../CardCounter';
import { returnableCards } from '../TributeManager';

/** 拆解出的一个牌组 */
export interface DecomposedGroup {
  readonly cards: readonly Card[];
  readonly hand: EvaluatedHand;
  readonly kind: PatternKind;
  /** 极简分组标签（如“同花顺”“4炸”“三连对”），供智能理牌分组展示 */
  readonly label: string;
  readonly value: number;
  readonly isBomb: boolean;
  readonly bombTier: BombTierValue;
  readonly wildsUsed: number;
}

export interface HandDecomposition {
  readonly level: Level;
  /** 策略名称标签（如“手数最少”“炸弹最多”“顺子/钢板优先”“残局动态推荐”） */
  readonly label: string;
  readonly groups: readonly DecomposedGroup[];
  /** 总出牌手数 */
  readonly handCount: number;
  /** 保留的炸弹价值（炸弹等级 × 100 + 点数之和） */
  readonly bombValue: number;
  /** 被浪费在低点数小对子 / 小单张上的逢人配张数 */
  readonly wildsWasted: number;
  /**
   * 把当前级牌当作普通连续牌型材料（如打 2 时用 222 凑最小钢板）的估值惩罚。
   * 级牌单张 / 对子 / 三张本身是强力控制牌，除非换来显著更少的手数，否则应保留。
   */
  readonly levelSequencePenalty: number;
}

const EMPTY_DECOMPOSITION: HandDecomposition = {
  level: '2',
  label: '',
  groups: [],
  handCount: 0,
  bombValue: 0,
  wildsWasted: 0,
  levelSequencePenalty: 0,
};

/** 牌组极简标签（智能理牌 / 提示共用） */
export function patternGroupLabel(kind: PatternKind, length: number): string {
  switch (kind) {
    case 'jokerBomb':
      return '天王炸';
    case 'straightFlush':
      return '同花顺';
    case 'bomb':
      return `${length}炸`;
    case 'steelPlate':
      return '钢板';
    case 'consecutivePairs':
      return '三连对';
    case 'straight':
      return '顺子';
    case 'fullHouse':
      return '三带二';
    case 'triple':
      return '三张';
    case 'pair':
      return '对子';
    case 'single':
      return '单张';
  }
}

/**
 * 高价值结构牌型：拆牌方案中应尽量保护的整体组合。
 * 用于智能选牌（避开同花顺里的那张 5）与智能提示（不为了出单张拆散它们）。
 */
export const HIGH_VALUE_KINDS: readonly PatternKind[] = [
  'bomb',
  'straightFlush',
  'jokerBomb',
  'steelPlate',
  'consecutivePairs',
  'straight',
];

/** 当前拆牌方案里属于高价值组合（炸弹 / 同花顺 / 天王炸 / 钢板 / 三连对 / 顺子）的全部牌 id */
export function highValueCardIds(decomposition: HandDecomposition): Set<string> {
  const ids = new Set<string>();
  for (const group of decomposition.groups) {
    if (!HIGH_VALUE_KINDS.includes(group.kind)) continue;
    for (const card of group.cards) ids.add(card.id);
  }
  return ids;
}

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

/**
 * 自然钢板 / 连对 / 顺子（不使用逢人配），返回是否成功提取一组。
 * skipRanks 中的点数（当前级牌或残局断张控制牌）不参与连续牌型，保留作控制牌。
 */
function extractNaturalSequence(
  state: BuildState,
  kind: 'steelPlate' | 'consecutivePairs' | 'straight',
  skipRanks: ReadonlySet<NormalRank> = new Set(),
): boolean {
  if (kind === 'steelPlate') {
    for (let start = 1; start <= 13; start += 1) {
      const r1 = seqRank(start);
      const r2 = seqRank(start + 1);
      if (r1 === r2) continue;
      if (skipRanks.has(r1) || skipRanks.has(r2)) continue;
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
      if (ranks.some((rank) => skipRanks.has(rank))) continue;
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
    if (ranks.some((rank) => skipRanks.has(rank))) continue;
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

type SequenceKind = 'steelPlate' | 'consecutivePairs' | 'straight';

const DEFAULT_SEQUENCE_ORDER: readonly SequenceKind[] = [
  'steelPlate',
  'consecutivePairs',
  'straight',
];

function exhaustNaturalSequences(
  state: BuildState,
  order: readonly SequenceKind[] = DEFAULT_SEQUENCE_ORDER,
  skipRanks: ReadonlySet<NormalRank> = new Set(),
): void {
  // 默认优先级：钢板（2 连三张）→ 连对（3 连对）→ 顺子
  loop: while (true) {
    for (const kind of order) {
      if (extractNaturalSequence(state, kind, skipRanks)) continue loop;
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
  skipRanks: ReadonlySet<NormalRank> = new Set(),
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
    let blocked = false;
    for (let value = start; value < start + windowLength; value += 1) {
      const rank = seqRank(value);
      if (skipRanks.has(rank)) {
        blocked = true;
        break;
      }
      const have = Math.min(copies, countOfRank(state, rank));
      missing += copies - have;
      naturals += have;
      if (have > 0) picks.push({ rank, count: have });
    }
    if (blocked) continue;
    if (missing <= 0 || missing > state.wilds.length) continue;
    if (naturals < minNaturals) continue;
    if (!best || missing < best.missing) best = { kind, start, missing, picks };
  }
  return best;
}

function exhaustWildSequences(
  state: BuildState,
  order: readonly SequenceKind[] = DEFAULT_SEQUENCE_ORDER,
  skipRanks: ReadonlySet<NormalRank> = new Set(),
): void {
  while (state.wilds.length > 0) {
    let plan: WildSequencePlan | null = null;
    for (const kind of order) {
      const candidate = findBestWildSequence(state, kind, skipRanks);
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

/**
 * 把剩余的三张 + 对子合并成三带二（减少出牌手数）。
 * 估值修正：
 * - 绝不把对大王 / 对小王当“三带二”的陪衬（王对子本身是控制牌）；
 * - preserveRanks（残局断张控制牌 / 避免级牌外流的策略）不当作陪衬对子。
 */
function mergeFullHouses(
  state: BuildState,
  preserveRanks: ReadonlySet<NormalRank> = new Set(),
): void {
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
        if (pair.group.mainRank === 'smallJoker' || pair.group.mainRank === 'bigJoker') continue;
        if (preserveRanks.has(pair.group.mainRank as NormalRank)) continue;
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
  readonly levelSequencePenalty: number;
}

/** 当前级牌（不含逢人配）被塞进顺子 / 连对 / 钢板时给予估值惩罚，保留其控制牌价值 */
function levelSequencePenaltyOf(groups: readonly WorkingGroup[], level: Level): number {
  let penalty = 0;
  for (const group of groups) {
    if (
      group.kind !== 'straight' &&
      group.kind !== 'consecutivePairs' &&
      group.kind !== 'steelPlate'
    ) {
      continue;
    }
    let levelCards = 0;
    for (const card of group.cards) {
      if (card.rank === level && !isWildCard(card, level)) levelCards += 1;
    }
    if (levelCards > 0) penalty += Math.min(1.6, levelCards * 0.5);
  }
  return penalty;
}

function scoreWorkingGroups(
  groups: readonly WorkingGroup[],
  remainingWilds: number,
  level: Level,
): DecompScore {
  let wildsWasted = 0;
  let bombValue = 0;
  for (const group of groups) {
    wildsWasted += group.wastedWilds;
    if (group.bombTier > 0) bombValue += group.bombTier * 100 + group.value;
  }
  const handCount = groups.length + remainingWilds;
  const levelSequencePenalty = levelSequencePenaltyOf(groups, level);
  return {
    cost: handCount + 1.2 * wildsWasted + levelSequencePenalty,
    bombValue,
    handCount,
    wildsWasted,
    levelSequencePenalty,
  };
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
      const score = scoreWorkingGroups(next, remainingWilds, state.level);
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
    const standaloneScore = scoreWorkingGroups(
      [...state.groups, standalone],
      remainingWilds,
      state.level,
    );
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
  label: string,
): HandDecomposition {
  const score = scoreWorkingGroups(working, wildsRemaining, level);
  const groups: DecomposedGroup[] = working.map((group) => {
    const hand = (evaluateAs(group.cards, level, group.kind) ?? evaluate(group.cards, level))!;
    return {
      cards: [...group.cards],
      hand,
      kind: hand.kind,
      label: patternGroupLabel(hand.kind, hand.length),
      value: hand.value,
      isBomb: hand.bombTier > BOMB_TIER.NONE,
      bombTier: hand.bombTier,
      wildsUsed: group.wildsUsed,
    };
  });
  return {
    level,
    label,
    groups,
    handCount: score.handCount,
    bombValue: score.bombValue,
    wildsWasted: score.wildsWasted,
    levelSequencePenalty: score.levelSequencePenalty,
  };
}

/** 一套拆牌方案的风格配置（用于生成互不相同的多套推荐方案） */
interface PlanStyle {
  /** 直观策略名称标签（展示在理牌按钮 / 方案切换提示上） */
  readonly label: string;
  /** 同花顺提取时机：优先识别，或先抽自然炸弹后从剩余牌中识别 */
  readonly straightFlush: 'first' | 'afterBombs';
  /** 是否先提取自然炸弹，再提取顺子 / 连对 / 钢板 */
  readonly bombsFirst: boolean;
  /** 连续牌型提取优先级（钢板 / 三连对 / 顺子） */
  readonly sequenceOrder: readonly SequenceKind[];
  /** 是否允许逢人配补齐连续牌型 */
  readonly wildSequences: boolean;
  /** 是否优先合并三带二（先合并再分配逢人配） */
  readonly fullHouseFirst: boolean;
  /** 避免把当前级牌当作普通连续牌型材料（保留级牌的控制牌价值） */
  readonly avoidLevelSequences: boolean;
}

/**
 * 基础拆解策略（AI 评估与最优拆牌 decomposeHand 使用，保持原有拆解行为与性能）：
 * 手数最少 / 顺子钢板优先 / 逢人配留炸弹 / 连对三带二优先
 */
const AI_PLAN_STYLES: readonly PlanStyle[] = [
  {
    label: '手数最少',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: true,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '顺子/钢板优先',
    straightFlush: 'first',
    bombsFirst: false,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: true,
    fullHouseFirst: false,
    avoidLevelSequences: true,
  },
  {
    label: '逢人配留炸弹',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '连对/三带二优先',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: true,
    fullHouseFirst: true,
    avoidLevelSequences: false,
  },
];

/** 方案二候选：最大化炸弹 / 同花顺数量（并兼顾炸弹价值） */
const BOMB_PLAN_STYLES: readonly PlanStyle[] = [
  {
    label: '炸弹/同花顺最多',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '炸弹/同花顺最多',
    straightFlush: 'afterBombs',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '炸弹/同花顺最多',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: [],
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '炸弹/同花顺最多',
    straightFlush: 'afterBombs',
    bombsFirst: true,
    sequenceOrder: [],
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '炸弹/同花顺最多',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: true,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
];

/**
 * 方案三候选：残局动态推荐——结合场上已打出的明牌（与合规记牌器同源），
 * 把“外面已断张”的点数优先保留为控制牌，不轻易塞进顺子 / 连对 / 钢板。
 */
const DYNAMIC_PLAN_STYLES: readonly PlanStyle[] = [
  {
    label: '残局动态推荐',
    straightFlush: 'first',
    bombsFirst: false,
    sequenceOrder: ['straight', 'consecutivePairs', 'steelPlate'],
    wildSequences: true,
    fullHouseFirst: false,
    avoidLevelSequences: true,
  },
  {
    label: '残局动态推荐',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: true,
    fullHouseFirst: true,
    avoidLevelSequences: true,
  },
  {
    label: '残局动态推荐',
    straightFlush: 'first',
    bombsFirst: false,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: true,
  },
];

/** 方案四 / 五候选：更多可切换的理牌策略（按优先级依次取互不相同方案） */
const EXTRA_PLAN_STYLES: readonly PlanStyle[] = [
  {
    label: '连对/三带二优先',
    straightFlush: 'first',
    bombsFirst: false,
    sequenceOrder: ['consecutivePairs', 'steelPlate', 'straight'],
    wildSequences: true,
    fullHouseFirst: true,
    avoidLevelSequences: false,
  },
  {
    label: '顺子/钢板优先',
    straightFlush: 'first',
    bombsFirst: false,
    sequenceOrder: ['steelPlate', 'straight', 'consecutivePairs'],
    wildSequences: true,
    fullHouseFirst: false,
    avoidLevelSequences: true,
  },
  {
    label: '三带二优先',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: true,
    fullHouseFirst: true,
    avoidLevelSequences: false,
  },
  {
    label: '逢人配留炸弹',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: DEFAULT_SEQUENCE_ORDER,
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '顺子优先',
    straightFlush: 'first',
    bombsFirst: false,
    sequenceOrder: ['straight', 'consecutivePairs', 'steelPlate'],
    wildSequences: true,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
  {
    label: '点数优先',
    straightFlush: 'first',
    bombsFirst: true,
    sequenceOrder: [],
    wildSequences: false,
    fullHouseFirst: false,
    avoidLevelSequences: false,
  },
];

function runMode(
  hand: readonly Card[],
  level: Level,
  style: PlanStyle,
  preservedRanks: ReadonlySet<NormalRank> = new Set(),
): HandDecomposition {
  const state = createState(hand, level);
  const skipRanks = new Set<NormalRank>(preservedRanks);
  if (style.avoidLevelSequences) skipRanks.add(level);

  if (style.straightFlush === 'first') {
    // 同花顺优先识别
    while (extractNaturalStraightFlush(state)) {
      /* 继续提取 */
    }
    extractJokerBomb(state);
  } else {
    // 炸弹最多方案：先让同点数炸弹吃掉牌，再从剩余牌里找同花顺
    extractJokerBomb(state);
  }

  if (style.bombsFirst) {
    extractNaturalBombs(state);
    if (style.straightFlush !== 'first') {
      while (extractNaturalStraightFlush(state)) {
        /* 继续提取 */
      }
    }
    exhaustNaturalSequences(state, style.sequenceOrder, skipRanks);
  } else {
    exhaustNaturalSequences(state, style.sequenceOrder, skipRanks);
    extractNaturalBombs(state);
    if (style.straightFlush !== 'first') {
      while (extractNaturalStraightFlush(state)) {
        /* 继续提取 */
      }
    }
  }

  if (style.wildSequences) exhaustWildSequences(state, style.sequenceOrder, skipRanks);

  groupLeftovers(state);

  if (style.fullHouseFirst) {
    mergeFullHouses(state, skipRanks);
    attachWildsGreedily(state);
    mergeFullHouses(state, skipRanks);
  } else {
    attachWildsGreedily(state);
    mergeFullHouses(state, skipRanks);
  }

  const working = finalizeWorkingGroups(state.groups, level);
  return buildDecomposition(working, level, state.wilds.length, style.label);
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
  const candCost =
    candidate.handCount + 1.2 * candidate.wildsWasted + candidate.levelSequencePenalty;
  const currCost =
    current.handCount + 1.2 * current.wildsWasted + current.levelSequencePenalty;
  if (Math.abs(candCost - currCost) > 1e-9) return candCost < currCost;
  if (candidate.bombValue !== current.bombValue) return candidate.bombValue > current.bombValue;
  if (candidate.handCount !== current.handCount) return candidate.handCount < current.handCount;
  const candSig = decompositionSignature(candidate.groups);
  const currSig = decompositionSignature(current.groups);
  if (candSig === currSig) return false;
  return candSig < currSig;
}

/** 残局动态推荐上下文：仅允许传入场上已打出的明牌（公开信息） */
export interface DecomposeContext {
  /** 牌桌上已经打出的明牌（与合规记牌器同源） */
  readonly playedCards?: readonly Card[];
}

const DECOMP_CACHE = new Map<string, HandDecomposition>();
const DECOMP_VARIANTS_CACHE = new Map<string, readonly HandDecomposition[]>();
const DECOMP_CACHE_LIMIT = 4000;
/** 同一副手牌最多保留的候选方案数（覆盖界面 1 ~ 5 套方案切换上限） */
const MAX_PLAN_VARIANTS = 5;

function cacheKey(hand: readonly Card[], level: Level): string {
  return `${level}#${hand
    .map((card) => card.id)
    .sort()
    .join(',')}`;
}

/**
 * 残局断张控制牌：只使用【场上已打出的明牌 + 自己手牌】做减法（合规记牌器），
 * 若某点数外面已经一张不剩（remaining === 0），手里该点数的牌就是绝对控制牌。
 */
function preservedControlRanks(
  hand: readonly Card[],
  level: Level,
  playedCards: readonly Card[],
): Set<NormalRank> {
  const rows = computeRemainingCards(playedCards, hand, level);
  const held = new Set<Rank>();
  for (const card of hand) held.add(card.rank);
  const preserved = new Set<NormalRank>();
  for (const row of rows) {
    if (row.remaining !== 0) continue;
    if (row.rank === 'smallJoker' || row.rank === 'bigJoker') continue;
    if (!held.has(row.rank)) continue;
    preserved.add(row.rank);
  }
  return preserved;
}

function compareDecompositions(a: HandDecomposition, b: HandDecomposition): number {
  if (isBetterDecomposition(a, b)) return -1;
  if (isBetterDecomposition(b, a)) return 1;
  return 0;
}

/** 炸弹 / 同花顺方案比较：先比炸弹组数（含同花顺 / 天王炸），再比炸弹价值，再比手数 */
function compareBombDecompositions(a: HandDecomposition, b: HandDecomposition): number {
  const aBombs = a.groups.filter((group) => group.isBomb).length;
  const bBombs = b.groups.filter((group) => group.isBomb).length;
  if (aBombs !== bBombs) return bBombs - aBombs;
  if (a.bombValue !== b.bombValue) return b.bombValue - a.bombValue;
  if (a.handCount !== b.handCount) return a.handCount - b.handCount;
  return compareDecompositions(a, b);
}

/**
 * 兜底生成与已有方案不同的拆牌备选：把某个多张组拆成单张（优先拆非炸弹组，
 * 尽量保留炸弹 / 同花顺数量），用于保证方案 4 / 5 切换时一定能看到布局变化。
 */
function splitVariant(
  source: HandDecomposition,
  level: Level,
  variantIndex: number,
): HandDecomposition | null {
  const splittable = source.groups
    .filter((group) => group.cards.length >= 2)
    .sort((a, b) => {
      const aBomb = a.isBomb ? 1 : 0;
      const bBomb = b.isBomb ? 1 : 0;
      if (aBomb !== bBomb) return aBomb - bBomb;
      return b.cards.length - a.cards.length;
    });
  if (splittable.length === 0) return null;
  const picked = splittable[variantIndex % splittable.length];
  const groups: DecomposedGroup[] = [];
  for (const group of source.groups) {
    if (group !== picked) {
      groups.push(group);
      continue;
    }
    for (const card of group.cards) {
      const hand = evaluateAs([card], level, 'single') ?? evaluate([card], level);
      if (!hand) continue;
      groups.push({
        cards: [card],
        hand,
        kind: 'single',
        label: patternGroupLabel('single', hand.length),
        value: hand.value,
        isBomb: false,
        bombTier: hand.bombTier,
        wildsUsed: isWildCard(card, level) ? 1 : 0,
      });
    }
  }
  const bombValue = groups.reduce(
    (sum, group) => (group.isBomb ? sum + group.bombTier * 100 + group.value : sum),
    0,
  );
  return {
    level,
    label: '拆牌备选',
    groups,
    handCount: groups.length,
    bombValue,
    wildsWasted: 0,
    levelSequencePenalty: 0,
  };
}

/**
 * 生成固定顺序的智能理牌方案：
 *   1. 手数最少
 *   2. 炸弹 / 同花顺最多
 *   3. 残局动态推荐
 *   4/5. 连对三带二优先 / 顺子钢板优先 / 三带二优先 / 逢人配留炸弹等额外策略
 * 方案 4 / 5 不足时用拆牌备选补齐，保证设置里的 1 ~ 5 套上限真实可切换。
 */
function buildDecompositionVariants(
  hand: readonly Card[],
  level: Level,
  context?: DecomposeContext,
): HandDecomposition[] {
  if (hand.length === 0) {
    return [{ ...EMPTY_DECOMPOSITION, level, label: '手数最少' }];
  }

  const plans: HandDecomposition[] = [];
  const usedSignatures = new Set<string>();
  const signatureOf = (candidate: HandDecomposition): string =>
    decompositionSignature(candidate.groups);
  const pushPlan = (candidate: HandDecomposition, force = false): boolean => {
    if (plans.length >= MAX_PLAN_VARIANTS) return false;
    const signature = signatureOf(candidate);
    if (!force && usedSignatures.has(signature)) return false;
    usedSignatures.add(signature);
    plans.push(candidate);
    return true;
  };
  /**
   * 先尝试直接加入；若与已有方案（或需为后续方案预留的签名）重复，
   * 尝试拆牌兜底；最后才强制加入，保证固定方案位不缺失。
   */
  const pushWithFallback = (
    candidate: HandDecomposition,
    label: string,
    fallbackSource: HandDecomposition,
    avoidSignatures: ReadonlySet<string> = new Set(),
  ): void => {
    const labeled = { ...candidate, label };
    const labeledSig = signatureOf(labeled);
    if (!usedSignatures.has(labeledSig) && !avoidSignatures.has(labeledSig)) {
      pushPlan(labeled, true);
      return;
    }
    for (let index = 0; index < 4; index += 1) {
      const split = splitVariant(fallbackSource, level, index);
      if (!split) break;
      const candidateSplit = { ...split, label };
      const splitSig = signatureOf(candidateSplit);
      if (usedSignatures.has(splitSig) || avoidSignatures.has(splitSig)) continue;
      if (pushPlan(candidateSplit, true)) return;
    }
    pushPlan(labeled, true);
  };

  // 方案 1：手数最少（与最优拆牌结果保持一致）
  const minimal = decomposeHand(hand, level);
  pushPlan({ ...minimal, label: '手数最少' }, true);

  // 预先计算方案 3：残局动态推荐（只使用已出明牌 + 自己手牌做减法）
  const preserved = preservedControlRanks(hand, level, context?.playedCards ?? []);
  const dynamicCandidates = DYNAMIC_PLAN_STYLES.map((style) =>
    runMode(hand, level, style, preserved),
  ).sort(compareDecompositions);
  const minimalSig = signatureOf(minimal);
  const distinctDynamic = dynamicCandidates.find(
    (candidate) => signatureOf(candidate) !== minimalSig,
  );
  const dynamicChoice = distinctDynamic ?? dynamicCandidates[0] ?? minimal;
  const dynamicSignature = signatureOf(dynamicChoice);

  // 方案 2：炸弹 / 同花顺最多（尽量避开方案 1 与方案 3，避免占掉动态推荐布局）
  const avoidForBomb = new Set<string>([dynamicSignature]);
  const bombCandidates = BOMB_PLAN_STYLES.map((style) => runMode(hand, level, style)).sort(
    compareBombDecompositions,
  );
  const bombChoice =
    bombCandidates.find((candidate) => {
      const signature = signatureOf(candidate);
      return !usedSignatures.has(signature) && !avoidForBomb.has(signature);
    }) ??
    bombCandidates.find((candidate) => !usedSignatures.has(signatureOf(candidate))) ??
    bombCandidates[0] ??
    minimal;
  pushWithFallback(bombChoice, '炸弹/同花顺最多', minimal, avoidForBomb);

  // 方案 3：残局动态推荐
  if (!usedSignatures.has(dynamicSignature)) {
    pushPlan({ ...dynamicChoice, label: '残局动态推荐' }, true);
  } else {
    let added = false;
    for (let index = 0; index < 4 && !added; index += 1) {
      const split = splitVariant(dynamicChoice, level, index);
      if (!split) break;
      if (pushPlan({ ...split, label: '残局动态推荐' })) added = true;
    }
    if (!added) pushPlan({ ...dynamicChoice, label: '残局动态推荐' }, true);
  }

  // 方案 4 / 5：额外策略优先，不足则用拆牌备选补齐
  for (const style of EXTRA_PLAN_STYLES) {
    if (plans.length >= MAX_PLAN_VARIANTS) break;
    pushPlan(runMode(hand, level, style));
  }
  for (const source of [...plans]) {
    if (plans.length >= MAX_PLAN_VARIANTS) break;
    for (let index = 0; index < 4 && plans.length < MAX_PLAN_VARIANTS; index += 1) {
      const split = splitVariant(source, level, index);
      if (!split) break;
      pushPlan(split);
    }
  }
  return plans;
}

function variantsCacheKey(
  hand: readonly Card[],
  level: Level,
  context?: DecomposeContext,
): string {
  const base = cacheKey(hand, level);
  if (!context) return base;
  const rows = computeRemainingCards(context.playedCards ?? [], hand, level);
  return `${base}#dyn:${rows.map((row) => row.remaining).join(',')}`;
}

function loadVariants(
  hand: readonly Card[],
  level: Level,
  context?: DecomposeContext,
): readonly HandDecomposition[] {
  const key = variantsCacheKey(hand, level, context);
  const cached = DECOMP_VARIANTS_CACHE.get(key);
  if (cached) return cached;
  let variants = buildDecompositionVariants(hand, level, context);
  if (variants.length === 0) variants = [{ ...EMPTY_DECOMPOSITION, level }];
  if (DECOMP_VARIANTS_CACHE.size >= DECOMP_CACHE_LIMIT) DECOMP_VARIANTS_CACHE.clear();
  DECOMP_VARIANTS_CACHE.set(key, variants);
  return variants;
}

/**
 * 多套推荐拆牌方案：方案顺序固定为
 *   1. 手数最少
 *   2. 炸弹 / 同花顺最多
 *   3. 残局动态推荐（只读已出明牌 + 自己手牌）
 *   4/5. 额外策略（连对三带二优先 / 顺子钢板优先等，不足时用拆牌备选补齐）
 * 最多返回 maxPlans 套（1 ~ 5），每套带直观策略名称标签。
 * 结果按手牌（+ 残局公开信息）缓存，供智能理牌与提示复用。
 */
export function decomposeHandVariants(
  hand: readonly Card[],
  level: Level,
  maxPlans = 3,
  context?: DecomposeContext,
): HandDecomposition[] {
  const limit = Math.max(1, Math.min(MAX_PLAN_VARIANTS, Math.floor(maxPlans)));
  if (hand.length === 0) return [{ ...EMPTY_DECOMPOSITION, level }];
  return loadVariants(hand, level, context).slice(0, limit);
}

/**
 * 最优拆牌：给定手牌与当前级数，返回“总出牌手数最少、炸弹价值保留最大、
 * 不轻易浪费逢人配”的牌组方案。结果按手牌缓存，供策略与推演复用。
 * （只使用经典 4 种拆解模式，保证 AI 评估与推演的耗时与既有版本一致。）
 */
export function decomposeHand(hand: readonly Card[], level: Level): HandDecomposition {
  if (hand.length === 0) return { ...EMPTY_DECOMPOSITION, level };
  const key = cacheKey(hand, level);
  const cached = DECOMP_CACHE.get(key);
  if (cached) return cached;

  let best: HandDecomposition | null = null;
  for (const style of AI_PLAN_STYLES) {
    const candidate = runMode(hand, level, style);
    if (!best || isBetterDecomposition(candidate, best)) best = candidate;
  }
  const result = best ?? { ...EMPTY_DECOMPOSITION, level };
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

