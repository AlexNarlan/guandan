/**
 * 模块 B：手牌拆分与评估（规格第 3 节）
 *
 * - decompose(hand, level, belief, config)：DFS 拆牌，返回前 3 个最优拆法（按 HandScore 降序）；
 * - greedyDecompose：贪心兜底拆法（炸弹 → 同花顺 → 木板/钢板 → 顺子 → 三条 → 对子 → 单张）；
 * - handScore / classifyDecomposition / estimateHands：分解评估（规格 3.2）。
 *
 * 确定性：模块内不使用随机数；同一输入（手牌 + 级牌 + belief 状态 + 配置）输出稳定。
 * 缓存键 = 级牌 + 手牌签名 + belief 状态指纹 + 配置指纹（HandScore 依赖 isMaster，只用手牌签名会命中过期结果）。
 */

import {
  BIG_JOKER_VALUE,
  LEVEL_CARD_VALUE,
  NORMAL_RANKS,
  SMALL_JOKER_VALUE,
  SUITS,
} from '../types';
import type { Card, Level, Suit } from '../types';
import { MAX_BOMB_SIZE, effectiveRankValue, isWildCard } from '../CardEvaluator';
import { comboKey, comboPointOf, isBombClass } from './adapter';
import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import type { Belief } from './belief';
import type { Combo, ComboType } from './types';

/** 一个拆法：Combo 数组（顺序不影响评估） */
export type Decomposition = readonly Combo[];

const SMALL_JOKER_INDEX = 13;
const BIG_JOKER_INDEX = 14;
const RANK_INDEX_COUNT = 15;
const MIN_BOMB_SIZE = 4;
const STRAIGHT_WINDOW = 5;
const CONSECUTIVE_PAIRS_WINDOW = 3;
const STEEL_PLATE_WINDOW = 2;

/** 逢人配“浪费”惩罚适用的牌型：非炸弹、非同花顺、非长牌型（顺子/木板/钢板） */
const WILD_WASTE_TYPES: ReadonlySet<ComboType> = new Set<ComboType>([
  'single',
  'pair',
  'triple',
  'fullHouse',
]);

function rankIndexOfCard(card: Card): number {
  if (card.rank === 'smallJoker') return SMALL_JOKER_INDEX;
  if (card.rank === 'bigJoker') return BIG_JOKER_INDEX;
  return NORMAL_RANKS.indexOf(card.rank);
}

/** 序列位置（1..14，1 与 14 都是 A）→ 点数索引（0..12） */
function seqRankIndex(seqValue: number): number {
  if (seqValue === 1 || seqValue === 14) return NORMAL_RANKS.indexOf('A');
  return seqValue - 2;
}

/** 由牌张直接构造 Combo（本模块构造的组合与引擎 evaluate 结果保持一致，测试中有交叉校验） */
function makeCombo(
  type: ComboType,
  cards: readonly Card[],
  pointValue: number,
  wildUsed: number,
): Combo {
  return Object.freeze({
    type,
    cards: Object.freeze([...cards]),
    key: comboKey(type, cards.length, pointValue),
    size: cards.length,
    wildUsed,
  });
}

// ---------------------------------------------------------------------------
// 分解评估（规格 3.2）
// ---------------------------------------------------------------------------

export interface HandComposition {
  /** 非炸弹小牌数 */
  readonly S: number;
  /** 非炸弹大牌（master）数 */
  readonly M: number;
  /** 炸弹类数 */
  readonly B: number;
  /** 逢人配浪费张数（用在 单张/对子/三条/三带二 里的配） */
  readonly wildWaste: number;
  /** 孤立的 8 点及以下单张数 */
  readonly isolatedSingles: number;
}

function wildWasteOf(combo: Combo): number {
  return WILD_WASTE_TYPES.has(combo.type) ? combo.wildUsed : 0;
}

/** 逢人配“浪费”张数（单张/对子/三条/三带二里用的配；炸弹/同花顺/顺子/木板/钢板不算） */
export function comboWildWaste(combo: Combo): number {
  return wildWasteOf(combo);
}

function isolatedOf(combo: Combo, config: AIConfig): number {
  return combo.type === 'single' && comboPointOf(combo) <= config.isolatedSingleMaxPoint ? 1 : 0;
}

/** 把分解分类为 S / M / B，并统计逢人配浪费与孤立小单张 */
export function classifyDecomposition(
  decomposition: Decomposition,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): HandComposition {
  let S = 0;
  let M = 0;
  let B = 0;
  let wildWaste = 0;
  let isolatedSingles = 0;
  for (const combo of decomposition) {
    if (isBombClass(combo)) B += 1;
    else if (belief.isMaster(combo)) M += 1;
    else S += 1;
    wildWaste += wildWasteOf(combo);
    isolatedSingles += isolatedOf(combo, config);
  }
  return { S, M, B, wildWaste, isolatedSingles };
}

function scoreFromComposition(parts: HandComposition, config: AIConfig): number {
  return (
    -(config.wS * parts.S + config.wM * parts.M + config.wB * parts.B) -
    config.lambda * Math.max(0, parts.S - parts.M - parts.B) -
    config.omega * parts.wildWaste -
    config.isolatedSingleWeight * parts.isolatedSingles
  );
}

/**
 * HandScore(D)（规格 3.2）：
 *   -(wS*S + wM*M + wB*B)
 *   - λ * max(0, S - M - B)
 *   - ω * (逢人配用在非炸弹、非同花顺、非长牌型里的个数)
 *   - 0.2 * (孤立的 8 点及以下单张数)
 */
export function handScore(
  decomposition: Decomposition,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): number {
  return scoreFromComposition(classifyDecomposition(decomposition, belief, config), config);
}

/** 估计手数 = S + M + B */
export function estimateHands(
  decomposition: Decomposition,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): number {
  const parts = classifyDecomposition(decomposition, belief, config);
  return parts.S + parts.M + parts.B;
}

// ---------------------------------------------------------------------------
// 三条 + 小对子 → 三带二（规格 3.1 后处理）
// ---------------------------------------------------------------------------

/**
 * 后处理：把每个三条与分解里点数最小的“可搭”对子合并成三带二。
 * 不可搭的对子：isMaster 的大牌对、级牌对（点数 15）、对王（点数 16/17）、
 * 以及与三条同点数的对子（同点数合并会被引擎判成炸弹）。
 * 三条按点数升序处理，每个对子至多被用一次，确定性。
 */
function mergeTriplesWithPairs(
  combos: readonly Combo[],
  belief: Belief,
): Combo[] {
  const pairs = combos.filter((combo) => combo.type === 'pair');
  const triples = combos
    .filter((combo) => combo.type === 'triple')
    .sort((a, b) => comboPointOf(a) - comboPointOf(b));
  if (pairs.length === 0 || triples.length === 0) return [...combos];

  const usedPairs = new Set<Combo>();
  const mergedForTriple = new Map<Combo, Combo>();

  for (const triple of triples) {
    const triplePoint = comboPointOf(triple);
    const candidate = pairs
      .filter(
        (pair) =>
          !usedPairs.has(pair) &&
          comboPointOf(pair) !== triplePoint &&
          comboPointOf(pair) < LEVEL_CARD_VALUE && // 排除级牌对与对王
          !belief.isMaster(pair),
      )
      .sort((a, b) => comboPointOf(a) - comboPointOf(b))[0];
    if (!candidate) continue;
    usedPairs.add(candidate);
    const pairPoint = comboPointOf(candidate);
    // 引擎对同一组牌“向上取最大解释”：若三张里用了逢人配，同一组 5 张牌还可能是
    // “对子当三张 + 三张当对子”的三带二解释（如 22 + AA + 配 → AAA22，点数取 A）。
    // 合并后的点数必须与引擎一致，否则 beats / 后续出牌会按错误的点数比较。
    const mergedPoint = triple.wildUsed >= 1 ? Math.max(triplePoint, pairPoint) : triplePoint;
    mergedForTriple.set(
      triple,
      makeCombo(
        'fullHouse',
        [...triple.cards, ...candidate.cards],
        mergedPoint,
        triple.wildUsed + candidate.wildUsed,
      ),
    );
  }

  const result: Combo[] = [];
  for (const combo of combos) {
    if (usedPairs.has(combo)) continue;
    result.push(mergedForTriple.get(combo) ?? combo);
  }
  return result;
}

// ---------------------------------------------------------------------------
// DFS 拆牌搜索（规格 3.1）
// ---------------------------------------------------------------------------

interface TakenGroup {
  readonly rankIdx: number;
  readonly cards: Card[];
}

interface AppliedOption {
  readonly combo: Combo;
  readonly taken: readonly TakenGroup[];
  readonly wilds: readonly Card[];
}

interface Candidate {
  readonly cost: number;
  readonly signature: string;
  readonly combos: Decomposition;
}

interface SequencePlan {
  readonly groups: TakenGroup[];
  readonly wildNeeded: number;
  readonly cards: Card[];
}

interface RankTakeSpec {
  readonly rankIdx: number;
  readonly count: number;
}

function signatureOf(combos: readonly Combo[]): string {
  return combos
    .map((combo) => {
      const ids = combo.cards
        .map((card) => card.id)
        .sort()
        .join('+');
      return `${combo.key}:${combo.wildUsed}:${ids}`;
    })
    .sort()
    .join('|');
}

class DecomposeSearch {
  private readonly level: Level;
  private readonly belief: Belief;
  private readonly config: AIConfig;
  private readonly topK: number;
  private readonly nodeLimit: number;

  /** 剩余自然牌（0..12 = '2'..'A'，13 小王，14 大王；逢人配不在其中） */
  private readonly rankCards: Card[][];
  /** 剩余逢人配（配池） */
  private readonly wildPool: Card[] = [];
  private readonly chosen: Combo[] = [];
  /** 已选“不参与合并”的组合的精确代价下界（三条/对子记 0，叶节点再合并结算） */
  private fixedCost = 0;
  private nodes = 0;
  private aborted = false;
  private readonly best: Candidate[] = [];
  private readonly signatures = new Set<string>();

  constructor(hand: readonly Card[], level: Level, belief: Belief, config: AIConfig) {
    this.level = level;
    this.belief = belief;
    this.config = config;
    this.topK = Math.max(1, Math.floor(config.decomposeTopK));
    this.nodeLimit = Math.max(1, Math.floor(config.decomposeNodeLimit));
    this.rankCards = Array.from({ length: RANK_INDEX_COUNT }, () => [] as Card[]);
    for (const card of hand) {
      if (isWildCard(card, level)) this.wildPool.push(card);
      else this.rankCards[rankIndexOfCard(card)].push(card);
    }
  }

  run(): readonly Candidate[] {
    this.rootSearch(0);
    return this.best;
  }

  /**
   * 根节点：先跑主 DFS（x 为最低自然牌），再把 A 作低位的组合（A2345 / AA2233 / AAA222，含同花顺）
   * 作为额外分支单独尝试（最多连续使用 2 次 A 低位组合）。
   */
  private rootSearch(depth: number): void {
    this.dfs();
    if (this.aborted || depth >= 2) return;
    this.emitSequence('straight', 1, STRAIGHT_WINDOW, 1, null, true, depth + 1);
    this.emitSequence('consecutivePairs', 1, CONSECUTIVE_PAIRS_WINDOW, 2, null, false, depth + 1);
    this.emitSequence('steelPlate', 1, STEEL_PLATE_WINDOW, 3, null, false, depth + 1);
    for (const suit of SUITS) {
      this.emitSequence('straightFlush', 1, STRAIGHT_WINDOW, 1, suit, false, depth + 1);
    }
  }

  private dfs(): void {
    if (this.aborted) return;
    this.nodes += 1;
    if (this.nodes > this.nodeLimit) {
      this.aborted = true;
      return;
    }
    // 剪枝：已选组合的代价下界不优于当前第 3 名就剪
    if (this.best.length >= this.topK && this.fixedCost >= this.best[this.topK - 1].cost) return;

    const rankIdx = this.lowestRankIndex();
    if (rankIdx < 0) {
      this.recordLeaf();
      return;
    }
    if (rankIdx >= SMALL_JOKER_INDEX) this.expandJoker(rankIdx);
    else this.expandNormal(rankIdx);
  }

  private lowestRankIndex(): number {
    for (let r = 0; r < RANK_INDEX_COUNT; r += 1) {
      if (this.rankCards[r].length > 0) return r;
    }
    return -1;
  }

  /** 王：单张、对子、天王炸（逢人配不能当王） */
  private expandJoker(rankIdx: number): void {
    const point = rankIdx === SMALL_JOKER_INDEX ? SMALL_JOKER_VALUE : BIG_JOKER_VALUE;
    const count = this.rankCards[rankIdx].length;
    // 天王炸只在取到小王时尝试一次，避免重复
    if (
      rankIdx === SMALL_JOKER_INDEX &&
      count >= 2 &&
      this.rankCards[BIG_JOKER_INDEX].length >= 2
    ) {
      this.emitRankOption(
        'jokerBomb',
        BIG_JOKER_VALUE,
        [
          { rankIdx: SMALL_JOKER_INDEX, count: 2 },
          { rankIdx: BIG_JOKER_INDEX, count: 2 },
        ],
        0,
        null,
      );
    }
    if (count >= 2) this.emitRankOption('pair', point, [{ rankIdx, count: 2 }], 0, null);
    this.emitRankOption('single', point, [{ rankIdx, count: 1 }], 0, null);
  }

  /** 普通点数 x：枚举以 x 为最低自然成员的所有组合（规格 3.1） */
  private expandNormal(rankIdx: number): void {
    const level = this.level;
    const rank = NORMAL_RANKS[rankIdx];
    const v = rankIdx + 2; // 自然点数 2..14
    const point = effectiveRankValue(rank, level);
    const n = this.rankCards[rankIdx].length;
    const wilds = this.wildPool.length;

    // 1) 同花顺（x 为起点，分花色）
    if (v + STRAIGHT_WINDOW - 1 <= 14) {
      const pool = this.rankCards[rankIdx];
      for (const suit of SUITS) {
        let hasSuit = false;
        for (const card of pool) {
          if (card.suit === suit) {
            hasSuit = true;
            break;
          }
        }
        if (!hasSuit) continue;
        this.emitSequence('straightFlush', v, STRAIGHT_WINDOW, 1, suit, false, null);
        if (this.aborted) return;
      }
    }

    // 2) 炸弹（4..10 张；自然牌尽量用满，差额用逢人配）
    for (let size = MAX_BOMB_SIZE; size >= MIN_BOMB_SIZE; size -= 1) {
      if (n + wilds < size) continue;
      const naturalCount = Math.min(size, n);
      const wildCount = size - naturalCount;
      if (wildCount > wilds) continue;
      this.emitRankOption('bomb', point, [{ rankIdx, count: naturalCount }], wildCount, null);
      if (this.aborted) return;
    }

    // 3) 钢板（2 连三张）
    if (v + STEEL_PLATE_WINDOW - 1 <= 14) {
      this.emitSequence('steelPlate', v, STEEL_PLATE_WINDOW, 3, null, false, null);
      if (this.aborted) return;
    }

    // 4) 木板（3 连对）
    if (v + CONSECUTIVE_PAIRS_WINDOW - 1 <= 14) {
      this.emitSequence('consecutivePairs', v, CONSECUTIVE_PAIRS_WINDOW, 2, null, false, null);
      if (this.aborted) return;
    }

    // 5) 顺子（x 为起点；5 张全同花时引擎只能按同花顺打出，此处跳过）
    if (v + STRAIGHT_WINDOW - 1 <= 14) {
      this.emitSequence('straight', v, STRAIGHT_WINDOW, 1, null, true, null);
      if (this.aborted) return;
    }

    // 6) 三条
    const tripleNaturals = Math.min(3, n);
    if (3 - tripleNaturals <= wilds) {
      this.emitRankOption(
        'triple',
        point,
        [{ rankIdx, count: tripleNaturals }],
        3 - tripleNaturals,
        null,
      );
      if (this.aborted) return;
    }

    // 7) 对子
    if (n >= 2) {
      this.emitRankOption('pair', point, [{ rankIdx, count: 2 }], 0, null);
      if (this.aborted) return;
    } else if (wilds >= 1) {
      this.emitRankOption('pair', point, [{ rankIdx, count: 1 }], 1, null);
      if (this.aborted) return;
    }

    // 8) 单张
    this.emitRankOption('single', point, [{ rankIdx, count: 1 }], 0, null);
  }

  // ---- 组合生成与回溯 ----

  /**
   * 规划连续牌型窗口 [startValue, startValue+windowLength-1]：
   * 每个序列位置尽量取 copiesPerRank 张自然牌（suit 非空时只取该花色），缺口由逢人配补。
   * requireDiverseSuits：普通顺子不能全是同一花色（否则引擎只判同花顺）。
   */
  private planSequence(
    startValue: number,
    windowLength: number,
    copiesPerRank: number,
    suit: Suit | null,
    requireDiverseSuits: boolean,
  ): SequencePlan | null {
    const groups: TakenGroup[] = [];
    let wildNeeded = 0;
    let naturalCount = 0;
    for (let pos = 0; pos < windowLength; pos += 1) {
      const seqValue = startValue + pos;
      const rankIdx = seqRankIndex(seqValue);
      const picked: Card[] = [];
      for (const card of this.rankCards[rankIdx]) {
        if (picked.length >= copiesPerRank) break;
        if (suit !== null && card.suit !== suit) continue;
        picked.push(card);
      }
      if (
        copiesPerRank === 2 &&
        picked.length === 0 &&
        NORMAL_RANKS[rankIdx] !== this.level
      ) {
        // 逢人配不能凭空组成非级牌点数的对子（连对窗口不合法）
        return null;
      }
      wildNeeded += copiesPerRank - picked.length;
      naturalCount += picked.length;
      if (wildNeeded > this.wildPool.length) return null;
      if (picked.length > 0) groups.push({ rankIdx, cards: picked });
    }
    if (naturalCount === 0) return null;
    if (requireDiverseSuits && !this.widenSuits(groups)) return null;
    const cards: Card[] = [];
    for (const group of groups) cards.push(...group.cards);
    return { groups, wildNeeded, cards };
  }

  /**
   * 普通顺子必须至少含两种花色：若自然牌全同花色（或只有 1 张自然牌），
   * 尝试把某个点数的取牌换成不同花色的副本；仍不行则返回 false（该顺子只能按同花顺打出）。
   */
  private widenSuits(groups: TakenGroup[]): boolean {
    let total = 0;
    for (const group of groups) total += group.cards.length;
    if (total < 2) return false;
    const firstSuit = groups[0].cards[0].suit;
    if (groups.some((group) => group.cards.some((card) => card.suit !== firstSuit))) return true;
    for (const group of groups) {
      const alternative = this.rankCards[group.rankIdx].find(
        (card) => card.suit !== firstSuit && !group.cards.includes(card),
      );
      if (alternative) {
        group.cards[group.cards.length - 1] = alternative;
        return true;
      }
    }
    return false;
  }

  private removeCards(rankIdx: number, cards: readonly Card[]): void {
    const pool = this.rankCards[rankIdx];
    for (const card of cards) {
      const index = pool.indexOf(card);
      if (index >= 0) pool.splice(index, 1);
    }
  }

  /** 取出同点数组合的牌并构造 AppliedOption（会修改状态；调用方在回溯时恢复） */
  private takeRankOption(
    type: ComboType,
    pointValue: number,
    specs: readonly RankTakeSpec[],
    wildCount: number,
  ): AppliedOption {
    const taken: TakenGroup[] = [];
    const cards: Card[] = [];
    for (const spec of specs) {
      const picked = this.rankCards[spec.rankIdx].splice(0, spec.count);
      taken.push({ rankIdx: spec.rankIdx, cards: picked });
      cards.push(...picked);
    }
    const wilds = wildCount > 0 ? this.wildPool.splice(0, wildCount) : [];
    cards.push(...wilds);
    return { combo: makeCombo(type, cards, pointValue, wilds.length), taken, wilds };
  }

  private emitRankOption(
    type: ComboType,
    pointValue: number,
    specs: readonly RankTakeSpec[],
    wildCount: number,
    rootDepth: number | null,
  ): void {
    if (this.aborted) return;
    this.applyOption(this.takeRankOption(type, pointValue, specs, wildCount), rootDepth);
  }

  private emitSequence(
    type: ComboType,
    startValue: number,
    windowLength: number,
    copiesPerRank: number,
    suit: Suit | null,
    requireDiverseSuits: boolean,
    rootDepth: number | null,
  ): void {
    if (this.aborted) return;
    const plan = this.planSequence(
      startValue,
      windowLength,
      copiesPerRank,
      suit,
      requireDiverseSuits,
    );
    if (!plan) return;
    for (const group of plan.groups) this.removeCards(group.rankIdx, group.cards);
    const wilds = plan.wildNeeded > 0 ? this.wildPool.splice(0, plan.wildNeeded) : [];
    const cards = [...plan.cards, ...wilds];
    const combo = makeCombo(type, cards, startValue + windowLength - 1, wilds.length);
    this.applyOption({ combo, taken: plan.groups, wilds }, rootDepth);
  }

  /** 应用一个候选组合并回溯（rootDepth 非空表示从根节点的 A 低位分支进入） */
  private applyOption(option: AppliedOption, rootDepth: number | null): void {
    this.chosen.push(option.combo);
    const contribution = this.fixedContribution(option.combo);
    this.fixedCost += contribution;
    if (rootDepth === null) this.dfs();
    else this.rootSearch(rootDepth);
    this.fixedCost -= contribution;
    this.chosen.pop();
    for (const group of option.taken) this.rankCards[group.rankIdx].unshift(...group.cards);
    if (option.wilds.length > 0) this.wildPool.unshift(...option.wilds);
  }

  /**
   * 已选组合的代价下界贡献：
   * - 对子：后处理阶段可能被三条吸收成三带二（不再单独占一手），下界记 0；未被吸收时实际代价 ≥ 0，仍是合法下界；
   * - 三条：即使在后处理阶段吸收一个小对子（非大对 / 级牌 / 王对）变成三带二、从而减少最终手数，
   *   它自身也至少占 1 手（三带二 / 三条的代价 ≥ min(wS, wM)），逢人配浪费按三条自身计；
   *   这样下界既计入“吸收小对子减少最终手数”的潜力（被吸收的对子不额外计手数），
   *   又不会高估而提前剪掉最优重组解（合并后的三带二权重一定 ≥ min(wS, wM)）；
   * - 其余组合（单张、连续牌型、炸弹类）的代价在选中时即确定，且任何合并都不会降低它们。
   */
  private fixedContribution(combo: Combo): number {
    if (combo.type === 'pair') return 0;
    if (combo.type === 'triple') {
      return (
        Math.min(this.config.wS, this.config.wM) +
        this.config.omega * wildWasteOf(combo)
      );
    }
    if (isBombClass(combo)) return this.config.wB;
    const weight = this.belief.isMaster(combo) ? this.config.wM : this.config.wS;
    return (
      weight +
      this.config.omega * wildWasteOf(combo) +
      this.config.isolatedSingleWeight * isolatedOf(combo, this.config)
    );
  }

  /** 叶节点：剩余逢人配各自成为级牌单张 → 后处理合并 → 计算 HandScore 并维护前 K 名 */
  private recordLeaf(): void {
    const combos: Combo[] = [...this.chosen];
    for (const wild of this.wildPool) {
      combos.push(makeCombo('single', [wild], LEVEL_CARD_VALUE, 1));
    }
    const merged = mergeTriplesWithPairs(combos, this.belief);
    const cost = -handScore(merged, this.belief, this.config);
    if (this.best.length >= this.topK) {
      const worst = this.best[this.topK - 1];
      if (cost > worst.cost) return;
      if (cost === worst.cost) {
        // 只有并列时才需要签名做确定性决胜（签名计算较贵，尽量推迟）
        const tieSignature = signatureOf(merged);
        if (tieSignature >= worst.signature) return;
      }
    }
    const signature = signatureOf(merged);
    if (this.signatures.has(signature)) return;
    this.signatures.add(signature);
    this.best.push({ cost, signature, combos: Object.freeze(merged) });
    this.best.sort((a, b) =>
      a.cost !== b.cost ? a.cost - b.cost : a.signature < b.signature ? -1 : 1,
    );
    if (this.best.length > this.topK) this.best.length = this.topK;
  }
}

// ---------------------------------------------------------------------------
// 拆牌缓存与对外 API
// ---------------------------------------------------------------------------

const decomposeCache = new Map<string, readonly Decomposition[]>();

/** 清空拆牌缓存（测试 / 调参时使用） */
export function clearDecomposeCache(): void {
  decomposeCache.clear();
}

function configSignature(config: AIConfig): string {
  return [
    config.wS,
    config.wM,
    config.wB,
    config.lambda,
    config.omega,
    config.isolatedSingleWeight,
    config.isolatedSingleMaxPoint,
    config.decomposeNodeLimit,
    config.decomposeTopK,
  ].join(',');
}

function handSignature(hand: readonly Card[]): string {
  return hand
    .map((card) => card.id)
    .sort()
    .join(',');
}

function selectTopK(candidates: readonly Candidate[], topK: number): readonly Decomposition[] {
  const sorted = [...candidates].sort((a, b) =>
    a.cost !== b.cost ? a.cost - b.cost : a.signature < b.signature ? -1 : 1,
  );
  const seen = new Set<string>();
  const result: Decomposition[] = [];
  for (const candidate of sorted) {
    if (seen.has(candidate.signature)) continue;
    seen.add(candidate.signature);
    result.push(Object.freeze(candidate.combos));
    if (result.length >= topK) break;
  }
  return Object.freeze(result);
}

/**
 * 把一手牌拆成若干合法组合，返回前 K（默认 3）个 HandScore 最高的拆法（最优在前）。
 * - DFS：配池独立、x 取最低自然牌、枚举同点数牌型 / 连续牌型 / 炸弹 / 同花顺，A 低位额外分支；
 * - 剪枝：已选组合代价下界不优于第 K 名即剪；节点上限默认 20000，超限返回当前最优（不抛异常）；
 * - 贪心结果始终并入候选，保证结果非空；
 * - 结果按（级牌 + 手牌签名 + belief 状态指纹 + 配置指纹）缓存。
 */
export function decompose(
  hand: readonly Card[],
  level: Level,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): readonly Decomposition[] {
  if (hand.length === 0) return Object.freeze([]);
  const cacheKey = [level, handSignature(hand), belief.stateKey(), configSignature(config)].join(
    '#',
  );
  const cached = decomposeCache.get(cacheKey);
  if (cached) return cached;

  const topK = Math.max(1, Math.floor(config.decomposeTopK));
  const search = new DecomposeSearch(hand, level, belief, config);
  const candidates: Candidate[] = [...search.run()];

  // 贪心兜底也作为候选（搜索被节点上限截断或结果不足 topK 时保证有合法输出）
  const greedy = greedyDecompose(hand, level, belief);
  candidates.push({ cost: -handScore(greedy, belief, config), signature: signatureOf(greedy), combos: greedy });

  const result = selectTopK(candidates, topK);
  const cacheSize = Math.max(1, Math.floor(config.decomposeCacheSize));
  if (decomposeCache.size >= cacheSize) {
    const oldest = decomposeCache.keys().next().value;
    if (oldest !== undefined) decomposeCache.delete(oldest);
  }
  decomposeCache.set(cacheKey, result);
  return result;
}

/** 取最优拆法（decompose 的第一个；手牌为空时返回空拆法） */
export function bestDecomposition(
  hand: readonly Card[],
  level: Level,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): Decomposition {
  return decompose(hand, level, belief, config)[0] ?? Object.freeze([]);
}

// ---------------------------------------------------------------------------
// 贪心兜底拆法
// ---------------------------------------------------------------------------

function pointOfRankIndex(rankIdx: number, level: Level): number {
  if (rankIdx === SMALL_JOKER_INDEX) return SMALL_JOKER_VALUE;
  if (rankIdx === BIG_JOKER_INDEX) return BIG_JOKER_VALUE;
  return effectiveRankValue(NORMAL_RANKS[rankIdx], level);
}

function removeCardFrom(list: Card[], card: Card): void {
  const index = list.indexOf(card);
  if (index >= 0) list.splice(index, 1);
}

/**
 * 贪心拆法（确定性，不使用随机与逢人配补位，逢人配最后作为级牌单张）：
 * 炸弹 → 天王炸 → 同花顺 → 钢板 → 木板 → 顺子 → 三条 → 对子 → 单张 → 剩余逢人配单张，
 * 最后与 DFS 一样做“三条 + 最小可搭对子 → 三带二”的后处理。
 */
export function greedyDecompose(
  hand: readonly Card[],
  level: Level,
  belief: Belief,
): Decomposition {
  const combos: Combo[] = [];
  const wilds: Card[] = [];
  const byRank: Card[][] = Array.from({ length: RANK_INDEX_COUNT }, () => [] as Card[]);
  for (const card of hand) {
    if (isWildCard(card, level)) wilds.push(card);
    else byRank[rankIndexOfCard(card)].push(card);
  }

  // 1) 普通炸弹（4 张及以上同点数）
  for (let r = 0; r < SMALL_JOKER_INDEX; r += 1) {
    while (byRank[r].length >= MIN_BOMB_SIZE) {
      const size = Math.min(MAX_BOMB_SIZE, byRank[r].length);
      const taken = byRank[r].splice(0, size);
      combos.push(makeCombo('bomb', taken, pointOfRankIndex(r, level), 0));
    }
  }
  // 2) 天王炸
  if (byRank[SMALL_JOKER_INDEX].length >= 2 && byRank[BIG_JOKER_INDEX].length >= 2) {
    const small = byRank[SMALL_JOKER_INDEX].splice(0, 2);
    const big = byRank[BIG_JOKER_INDEX].splice(0, 2);
    combos.push(makeCombo('jokerBomb', [...small, ...big], BIG_JOKER_VALUE, 0));
  }
  // 3) 同花顺（自然牌，按窗口起点升序、花色固定顺序反复扫）
  let found = true;
  while (found) {
    found = false;
    for (let startValue = 1; startValue + STRAIGHT_WINDOW - 1 <= 14 && !found; startValue += 1) {
      for (const suit of SUITS) {
        const picks: Card[] = [];
        const rankIdxs: number[] = [];
        let complete = true;
        for (let pos = 0; pos < STRAIGHT_WINDOW; pos += 1) {
          const rankIdx = seqRankIndex(startValue + pos);
          const card = byRank[rankIdx].find((item) => item.suit === suit);
          if (!card) {
            complete = false;
            break;
          }
          picks.push(card);
          rankIdxs.push(rankIdx);
        }
        if (!complete) continue;
        for (let i = 0; i < picks.length; i += 1) removeCardFrom(byRank[rankIdxs[i]], picks[i]);
        combos.push(makeCombo('straightFlush', picks, startValue + STRAIGHT_WINDOW - 1, 0));
        found = true;
        break;
      }
    }
  }
  // 4) 钢板 / 5) 木板 / 6) 顺子：按窗口起点循环抽取（不消耗逢人配）
  const takeWindows = (
    type: ComboType,
    windowLength: number,
    copiesPerRank: number,
  ): void => {
    let changed = true;
    while (changed) {
      changed = false;
      for (let startValue = 1; startValue + windowLength - 1 <= 14; startValue += 1) {
        const rankIdxs: number[] = [];
        let complete = true;
        for (let pos = 0; pos < windowLength; pos += 1) {
          const rankIdx = seqRankIndex(startValue + pos);
          if (byRank[rankIdx].length < copiesPerRank) {
            complete = false;
            break;
          }
          rankIdxs.push(rankIdx);
        }
        if (!complete) continue;
        const cards: Card[] = [];
        for (const rankIdx of rankIdxs) cards.push(...byRank[rankIdx].splice(0, copiesPerRank));
        combos.push(makeCombo(type, cards, startValue + windowLength - 1, 0));
        changed = true;
        break;
      }
    }
  };
  takeWindows('steelPlate', STEEL_PLATE_WINDOW, 3);
  takeWindows('consecutivePairs', CONSECUTIVE_PAIRS_WINDOW, 2);
  takeWindows('straight', STRAIGHT_WINDOW, 1);

  // 7) 三条 / 8) 对子（含王对）/ 9) 单张（含王）
  for (let r = 0; r < SMALL_JOKER_INDEX; r += 1) {
    while (byRank[r].length >= 3) {
      combos.push(makeCombo('triple', byRank[r].splice(0, 3), pointOfRankIndex(r, level), 0));
    }
  }
  for (let r = 0; r < RANK_INDEX_COUNT; r += 1) {
    while (byRank[r].length >= 2) {
      combos.push(makeCombo('pair', byRank[r].splice(0, 2), pointOfRankIndex(r, level), 0));
    }
  }
  for (let r = 0; r < RANK_INDEX_COUNT; r += 1) {
    while (byRank[r].length >= 1) {
      combos.push(makeCombo('single', byRank[r].splice(0, 1), pointOfRankIndex(r, level), 0));
    }
  }
  // 10) 剩余逢人配作为级牌单张
  for (const wild of wilds) {
    combos.push(makeCombo('single', [wild], LEVEL_CARD_VALUE, 1));
  }

  return Object.freeze(mergeTriplesWithPairs(combos, belief));
}
