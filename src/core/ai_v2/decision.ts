/**
 * 模块 C：出牌决策（规格 4.1 ~ 4.6；M4 加入团队配合：PartnerFirst / OppFirst、runner / supporter 与 Normal 保护模式；
 * M5 接入残局搜索；M6 接入拟人化噪声（mistakeRate / randomBombProb，默认 0 时不改变行为））
 *
 * 组成：
 * - buildContext：局势上下文（threat / partnerLow / endgame / mode）；
 * - 硬规则 H1 ~ H7：每条一个独立过滤/判定函数，便于单测；
 * - allowBomb：炸弹使用条件 a~d（规格 4.5）；
 * - leadScore / followScore / passScore / passRisk：领出、跟牌与 pass 打分（规格 4.3 / 4.4）；
 * - decideAction：决策流水线；HeuristicAgent：按骨架组装并返回 reason。
 *
 * 约束：所有系数 / 阈值从 AIConfig 读取；任何一步没有合法候选都回退到 legal 的第一个（不抛异常）。
 */

import { mulberry32 } from '../Deck';
import type { Rng } from '../Deck';
import { evaluate, effectiveRankValue, isWildCard } from '../CardEvaluator';
import { LEVEL_CARD_VALUE, NORMAL_RANKS } from '../types';
import { comboFromHand, comboKey, comboPointOf, isBombClass, legalActions } from './adapter';
import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import {
  bestDecomposition,
  classifyDecomposition,
  comboWildWaste,
  decompose,
  greedyDecompose,
  handScore,
} from './decompose';
import type { Decomposition } from './decompose';
import { pickWithNoise } from './difficulty';
import { isOpponentSeat } from './seats';
import { searchBest, seedForObservation } from './search';
import { chooseReturnCard, chooseTributeCard } from './tribute';
import { NEXT_SEAT, PARTNER_SEAT, SEATS } from './types';
import type {
  Agent,
  AgentAction,
  Card,
  Combo,
  ComboType,
  Level,
  Observation,
  Rank,
  Seat,
} from './types';
import { Belief } from './belief';

/** 团队模式（M3 固定 Normal；PartnerFirst / OppFirst 由 M4 实现） */
export type GameMode = 'Normal' | 'PartnerFirst' | 'OppFirst';
export type TeamRole = 'runner' | 'supporter';

/** 局势上下文（规格 4.1 / 4.6） */
export interface GameContext {
  readonly mode: GameMode;
  readonly role: TeamRole | null;
  /** 对手威胁等级：seat 1 / 3 有效（剩 ≤1 → 3、≤3 → 2、≤6 → 1、否则 0；已出完为 0） */
  readonly threat: Readonly<Record<Seat, number>>;
  /** 对家剩余张数 ≤ partnerLowCards */
  readonly partnerLow: boolean;
  /** Normal 保护模式：对家剩余 1..partnerProtectCards 张（对家的出牌尽量不压、领出配合） */
  readonly partnerProtect: boolean;
  /** 对家的估计手数（对家手牌不可见：ceil(剩余张数 / partnerCardsPerHand)；已出完记 0） */
  readonly partnerHands: number;
  /** 残局：各家剩余张数之和 ≤ endgameTotalCards，或任一家剩余 ≤ endgameMinSeatCards */
  readonly endgame: boolean;
}

/**
 * buildContext：threat / partnerLow / partnerProtect / endgame，以及团队模式的 mode / role（规格 4.1 / 4.6）：
 * - mode：无人出完 → Normal；对家是头游 → PartnerFirst；某对手是头游 → OppFirst；
 * - role（仅 OppFirst）：比较我与对家的估计手数，较快者为 runner，另一人为 supporter；
 * - teamCooperation = false 时退化为 M3 的 Normal 行为（复盘对局基线）。
 */
export function buildContext(
  observation: Observation,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
  profile?: HandProfile,
): GameContext {
  const counts = observation.handCounts;
  const threat: Record<Seat, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
  for (const seat of SEATS) {
    if (!isOpponentSeat(seat)) continue;
    const k = counts[seat];
    if (k <= 0) {
      threat[seat] = 0;
    } else if (k <= config.threatUrgentCards) {
      threat[seat] = config.threatUrgentLevel;
    } else if (k <= config.threatDangerCards) {
      threat[seat] = config.threatDangerLevel;
    } else if (k <= config.threatWarningCards) {
      threat[seat] = config.threatWarningLevel;
    }
  }
  const total = counts[0] + counts[1] + counts[2] + counts[3];
  const minSeat = Math.min(counts[0], counts[1], counts[2], counts[3]);
  const endgame = total <= config.endgameTotalCards || minSeat <= config.endgameMinSeatCards;

  // 名次模式：头游是谁
  const firstFinisher = observation.finishedOrder.length > 0 ? observation.finishedOrder[0] : null;
  let mode: GameMode = 'Normal';
  if (config.teamCooperation && firstFinisher !== null) {
    if (firstFinisher === PARTNER_SEAT) mode = 'PartnerFirst';
    else if (isOpponentSeat(firstFinisher)) mode = 'OppFirst';
  }

  // 对家估计手数（手牌不可见，按剩余张数 / 平均每手张数估计；已出完记 0）
  const partnerCards = counts[PARTNER_SEAT];
  const partnerHands =
    partnerCards <= 0 ? 0 : Math.ceil(partnerCards / Math.max(0.1, config.partnerCardsPerHand));

  // OppFirst：较快者为 runner，另一人为 supporter
  let role: TeamRole | null = null;
  if (mode === 'OppFirst') {
    const myHands =
      (profile ?? handProfile(observation.hand, observation.level, belief, config)).hands;
    role = myHands <= partnerHands ? 'runner' : 'supporter';
  }

  const partnerProtect =
    config.teamCooperation &&
    mode === 'Normal' &&
    partnerCards > 0 &&
    partnerCards <= config.partnerProtectCards;

  return Object.freeze({
    mode,
    role,
    threat: Object.freeze(threat),
    partnerLow: counts[PARTNER_SEAT] <= config.partnerLowCards,
    partnerProtect,
    partnerHands,
    endgame,
  });
}

/** 手牌画像：最优拆法 + S / M / B 与估计手数 R = S + M + B */
export interface HandProfile {
  readonly decomposition: Decomposition;
  readonly S: number;
  readonly M: number;
  readonly B: number;
  readonly hands: number;
}

export function handProfile(
  hand: readonly Card[],
  level: Level,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): HandProfile {
  const decomposition = hand.length === 0 ? [] : bestDecomposition(hand, level, belief, config);
  const parts = classifyDecomposition(decomposition, belief, config);
  return {
    decomposition,
    S: parts.S,
    M: parts.M,
    B: parts.B,
    hands: parts.S + parts.M + parts.B,
  };
}

/** 硬规则与打分共用的决策输入（一次决策只算一次手牌画像） */
export interface RuleInput {
  readonly observation: Observation;
  readonly belief: Belief;
  readonly config: AIConfig;
  readonly hand: readonly Card[];
  readonly profile: HandProfile;
  readonly context: GameContext;
}

export function createRuleInput(
  observation: Observation,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
  context?: GameContext,
): RuleInput {
  const hand = observation.hand;
  const profile = handProfile(hand, observation.level, belief, config);
  const resolvedContext = context ?? buildContext(observation, belief, config, profile);
  return { observation, belief, config, hand, profile, context: resolvedContext };
}

// ---------------------------------------------------------------------------
// 通用小工具
// ---------------------------------------------------------------------------

function idKeyOf(cards: readonly Card[]): string {
  return cards
    .map((card) => card.id)
    .sort()
    .join('+');
}

/** 组合的牌张键（按牌 id 排序拼接，用于去重 / 与 legal 对齐） */
export function comboIdKey(combo: Combo): string {
  return idKeyOf(combo.cards);
}

function sameCardSet(combo: Combo, other: Combo): boolean {
  return combo.size === other.size && comboIdKey(combo) === comboIdKey(other);
}

function comboLabel(combo: Combo): string {
  return `${combo.type}@${comboPointOf(combo)}x${combo.size}`;
}

/**
 * 打出 combo 后剩余手牌的最优拆法：
 * 若 combo 正好是当前最优拆法里的一个组合，直接用拆法去掉它（不重新搜索），否则重新拆牌。
 */
export function remainingDecomposition(combo: Combo, input: RuleInput): Decomposition {
  const { observation, belief, config, hand, profile } = input;
  const matched = profile.decomposition.find((part) => sameCardSet(part, combo));
  if (matched) {
    return profile.decomposition.filter((part) => part !== matched);
  }
  const playedIds = new Set(combo.cards.map((card) => card.id));
  const remaining = hand.filter((card) => !playedIds.has(card.id));
  if (remaining.length === 0) return [];
  // 控制耗时：剩余手牌较多时用贪心拆法，较少时用完整 decompose（规格 4.4 允许两者）
  if (remaining.length > config.followFullDecomposeMaxCards) {
    return greedyDecompose(remaining, observation.level, belief);
  }
  return decompose(remaining, observation.level, belief, config)[0] ?? [];
}

/** 打出 combo 后的手牌评估 */
export interface AfterPlayProfile {
  readonly decomposition: Decomposition;
  readonly S: number;
  readonly M: number;
  readonly B: number;
  readonly hands: number;
  readonly handScore: number;
}

export function afterPlayProfile(combo: Combo, input: RuleInput): AfterPlayProfile {
  const decomposition = remainingDecomposition(combo, input);
  const parts = classifyDecomposition(decomposition, input.belief, input.config);
  return {
    decomposition,
    S: parts.S,
    M: parts.M,
    B: parts.B,
    hands: parts.S + parts.M + parts.B,
    handScore: handScore(decomposition, input.belief, input.config),
  };
}

/** 被动作 a 直接触碰破坏的组合明细：原组合 + 打出后留在手里的剩余牌 */
function brokenCombosOf(
  combo: Combo,
  decomposition: Decomposition,
): Array<{ readonly part: Combo; readonly remaining: Card[] }> {
  const playedIds = new Set(combo.cards.map((card) => card.id));
  const broken: Array<{ readonly part: Combo; readonly remaining: Card[] }> = [];
  for (const part of decomposition) {
    let overlap = 0;
    const remaining: Card[] = [];
    for (const card of part.cards) {
      if (playedIds.has(card.id)) overlap += 1;
      else remaining.push(card);
    }
    if (overlap === 0 || overlap === part.cards.length) continue; // 没用到的或整手用掉的都不算拆
    broken.push({ part, remaining });
  }
  return broken;
}

/**
 * 打出 combo 会“拆掉”当前最优拆法里的哪些组合（部分占用）：返回被拆组合数与被拆炸弹数。
 * 只统计【原拆法】中直接被 actions 触碰破坏的组，不把后续 bestDecomp(hand - a) 的重新整理算成破坏。
 */
export function countBrokenCombos(
  combo: Combo,
  decomposition: Decomposition,
): { combos: number; bombs: number } {
  let combos = 0;
  let bombs = 0;
  for (const { part } of brokenCombosOf(combo, decomposition)) {
    combos += 1;
    if (isBombClass(part)) bombs += 1;
  }
  return { combos, bombs };
}

/** 被拆组合的剩余牌是否仍包含 isMaster 控制牌（如拆对王留单王、拆 AAA 出对 A 留单 A） */
function remainingStillControls(
  remaining: readonly Card[],
  level: Level,
  belief: Belief,
): boolean {
  if (remaining.length === 0) return false;
  const evaluated = evaluate([...remaining], level);
  if (evaluated) {
    if (belief.isMaster(comboFromHand(evaluated, level))) return true;
  }
  // 剩余牌无法整体成牌（如顺子被拆出 4 张）时，退化为逐张检查：任一张单张达到 isMaster 即视为仍保留控制牌
  return remaining.some((card) => {
    const point = effectiveRankValue(card.rank, level);
    const single: Combo = Object.freeze({
      type: 'single',
      cards: Object.freeze([card]),
      key: comboKey('single', 1, point),
      size: 1,
      wildUsed: isWildCard(card, level) ? 1 : 0,
    });
    return belief.isMaster(single);
  });
}

/** 拆牌统计（供跟牌公式与候选预筛使用） */
export interface BrokenComboStats {
  /** 原拆法中直接被动作触碰破坏的组合数 */
  readonly combos: number;
  /** 其中被拆掉的炸弹类组合数 */
  readonly bombs: number;
  /** 非炸弹被拆组合中「剩余部分仍含 isMaster 控制牌」的数量（拆牌惩罚减半） */
  readonly protectedHalves: number;
}

export function countBrokenCombosWithControl(
  combo: Combo,
  decomposition: Decomposition,
  level: Level,
  belief: Belief,
): BrokenComboStats {
  let combos = 0;
  let bombs = 0;
  let protectedHalves = 0;
  for (const { part, remaining } of brokenCombosOf(combo, decomposition)) {
    combos += 1;
    if (isBombClass(part)) {
      bombs += 1;
      continue;
    }
    if (remainingStillControls(remaining, level, belief)) protectedHalves += 1;
  }
  return { combos, bombs, protectedHalves };
}

// ---------------------------------------------------------------------------
// 硬规则 H1 ~ H7（规格 4.2）
// ---------------------------------------------------------------------------

/** H1：能一手出完全部手牌的组合（即使压的是对家也直接出）；找不到返回 null */
export function findWholeHandFinish(
  candidates: readonly Combo[],
  hand: readonly Card[],
): Combo | null {
  if (hand.length === 0) return null;
  return candidates.find((combo) => combo.size === hand.length) ?? null;
}

/** H2：领出时某对手只剩 1 张 → 禁止领出非大牌（非 master）的单张 */
export function filterH2(candidates: readonly Combo[], input: RuleInput): Combo[] {
  const { observation, belief, config } = input;
  if (observation.lastPlay !== null) return [...candidates];
  const risky = SEATS.some(
    (seat) => isOpponentSeat(seat) && observation.handCounts[seat] === config.h2OpponentCards,
  );
  if (!risky) return [...candidates];
  return candidates.filter((combo) => !(combo.type === 'single' && !belief.isMaster(combo)));
}

/** H3：领出时某对手只剩 2 张 → 不领非大牌（非 master）的对子 */
export function filterH3(candidates: readonly Combo[], input: RuleInput): Combo[] {
  const { observation, belief, config } = input;
  if (observation.lastPlay !== null) return [...candidates];
  const risky = SEATS.some(
    (seat) => isOpponentSeat(seat) && observation.handCounts[seat] === config.h3OpponentCards,
  );
  if (!risky) return [...candidates];
  return candidates.filter((combo) => !(combo.type === 'pair' && !belief.isMaster(combo)));
}

/**
 * H4 过桥判定：对家剩余手牌较多（> h4PartnerBridgeMinCards）且对家打出的牌不是 isMaster 大牌时，
 * 我方手里的非炸弹、非 isMaster 较小牌型可以保留在跟牌候选中参与评分（顺手过桥）；
 * 若打出后能减少自身小牌数 S，或自己总手数 ≤ h4BridgeMaxOwnHands 急需过桥。
 */
function isBridgePartnerPlay(
  combo: Combo,
  input: RuleInput,
  after?: AfterPlayProfile,
): boolean {
  const { observation, belief, config, profile } = input;
  const lastPlay = observation.lastPlay;
  if (lastPlay === null || observation.lastPlaySeat !== PARTNER_SEAT) return false;
  if (observation.handCounts[NEXT_SEAT] <= config.h4PartnerExceptionNextMaxCards) return false;
  if (observation.handCounts[PARTNER_SEAT] <= config.h4PartnerBridgeMinCards) return false;
  if (belief.isMaster(lastPlay)) return false;
  if (isBombClass(combo) || belief.isMaster(combo)) return false;
  if (profile.hands <= config.h4BridgeMaxOwnHands) return true;
  const afterProfile = after ?? afterPlayProfile(combo, input);
  return afterProfile.S < profile.S;
}

/** 对外暴露的 H4 过桥判定（供单测 / 评分复用） */
export function canBridgePartnerPlay(combo: Combo, input: RuleInput): boolean {
  return isBridgePartnerPlay(combo, input);
}

/**
 * H4：当前最大牌是对家出的 → 默认候选只留 pass（返回空数组表示只能 pass）。
 * 例外：
 * 1. 我要压的是大牌（master）且下家剩余不超过 h4PartnerExceptionNextMaxCards 张；
 * 2. 适度松绑（过桥）：对家剩余 > h4PartnerBridgeMinCards 且对家出的是非 master 小牌时，
 *    允许我方非炸弹、非 master 的较小牌型保留候选参与评分（见 isBridgePartnerPlay）。
 * （H1 的一手出完在流水线更早处已直接返回。）
 */
export function filterH4(candidates: readonly Combo[], input: RuleInput): Combo[] {
  const { observation, belief, config } = input;
  if (observation.lastPlay === null || observation.lastPlaySeat !== PARTNER_SEAT) {
    return [...candidates];
  }
  if (observation.handCounts[NEXT_SEAT] <= config.h4PartnerExceptionNextMaxCards) {
    return candidates.filter((combo) => belief.isMaster(combo));
  }
  // 对家牌多且出小牌：非控制小牌可顺手过桥（炸弹 / master / 大牌仍被排除）
  const bridge = candidates.filter((combo) => isBridgePartnerPlay(combo, input));
  if (bridge.length > 0) return bridge;
  return [];
}

/**
 * H5：不得拆炸弹当普通牌用（除非能出完；残局搜索的例外留待 M5）。
 * 炸弹牌 = 当前最优拆法中炸弹类组合的牌；打出整炸（炸弹类候选）不算拆。
 */
export function filterH5(candidates: readonly Combo[], input: RuleInput): Combo[] {
  const { hand, profile, config, context } = input;
  const bombCardIds = new Set<string>();
  for (const part of profile.decomposition) {
    if (!isBombClass(part)) continue;
    for (const card of part.cards) bombCardIds.add(card.id);
  }
  if (bombCardIds.size === 0) return [...candidates];
  const searchOverride = context.endgame && config.useSearch; // M5：残局搜索认为必要时放开
  return candidates.filter((combo) => {
    if (isBombClass(combo)) return true;
    if (combo.size === hand.length) return true;
    if (searchOverride) return true;
    return !combo.cards.some((card) => bombCardIds.has(card.id));
  });
}

/** H6：不得向对家的牌打出炸弹（H1 已在流水线更早处返回） */
export function filterH6(candidates: readonly Combo[], input: RuleInput): Combo[] {
  const { observation } = input;
  if (observation.lastPlay !== null && observation.lastPlaySeat === PARTNER_SEAT) {
    return candidates.filter((combo) => !isBombClass(combo));
  }
  return [...candidates];
}

/**
 * H7：领出严格禁炸阈值——只有领出前当前手牌总手数 R_left <= h7BombRestrictAboveHands（默认 2，
 * 即最多只剩“1 炸弹 + 1 手收尾牌”）才允许领出炸弹 / 同花顺 / 天王炸。
 * - R_left > 阈值时只保留非炸弹类候选；
 * - 若手里仍有非炸牌型（S + M > 0，哪怕当前候选集只剩炸弹类候选）也绝不放开炸弹，返回空数组，
 *   由领出流水线回退到常规牌型（保留炸弹抢回出牌权）；
 * - 只有整手牌全是炸弹类（S + M === 0，无任何常规牌型可领先）时，才兜底取最小的炸弹类。
 */
export function filterH7(candidates: readonly Combo[], input: RuleInput): Combo[] {
  if (input.observation.lastPlay !== null) return [...candidates];
  if (input.profile.hands <= input.config.h7BombRestrictAboveHands) return [...candidates];
  const nonBombs = candidates.filter((combo) => !isBombClass(combo));
  if (nonBombs.length > 0) return nonBombs;
  // 手里还有非炸牌型：严禁把炸弹 / 同花顺作为第一手领出（不因候选集只剩炸弹而放开）
  if (input.profile.S + input.profile.M > 0) return [];
  // 整手只剩炸弹类：必须出牌 → 取最小的炸弹类（4炸 < 5炸 < 同花顺 < 6炸 < … < 天王炸）
  const bombs = candidates.filter((combo) => isBombClass(combo));
  if (bombs.length === 0) return [];
  const smallest = [...bombs].sort(
    (a, b) => a.key - b.key || comboIdKey(a).localeCompare(comboIdKey(b)),
  )[0];
  return [smallest];
}

/**
 * H8（三带二保护翅膀）：还原三带二（fullHouse）的对子部分（结合逢人配有多种解释时取引擎最强解释的牌面拆分）。
 * 返回对子点数与组成对子的牌张；非三带二或无法解释时返回 null。
 */
export interface FullHouseWing {
  readonly rank: Rank;
  readonly point: number;
  readonly cards: readonly Card[];
  readonly wildUsed: number;
}

export function fullHouseWingOf(combo: Combo, level: Level): FullHouseWing | null {
  if (combo.type !== 'fullHouse' || combo.cards.length !== 5) return null;
  const wilds = combo.cards.filter((card) => isWildCard(card, level));
  const naturalsByRank = new Map<Rank, Card[]>();
  for (const card of combo.cards) {
    if (isWildCard(card, level)) continue;
    const list = naturalsByRank.get(card.rank) ?? [];
    list.push(card);
    naturalsByRank.set(card.rank, list);
  }
  const triplePoint = comboPointOf(combo);
  const tripleRank: Rank | null =
    triplePoint === LEVEL_CARD_VALUE
      ? level
      : triplePoint >= 2 && triplePoint <= 14
        ? NORMAL_RANKS[triplePoint - 2]
        : null;
  if (tripleRank === null) return null;
  const tripleNaturals = naturalsByRank.get(tripleRank) ?? [];
  if (tripleNaturals.length > 3) return null;
  const tripleNeed = 3 - tripleNaturals.length;
  const otherRanks = [...naturalsByRank.entries()].filter(([rank]) => rank !== tripleRank);
  if (otherRanks.length > 1) return null;

  if (otherRanks.length === 1) {
    const [pairRank, pairNaturals] = otherRanks[0];
    if (pairNaturals.length > 2) return null;
    const pairNeed = 2 - pairNaturals.length;
    if (tripleNeed + pairNeed !== wilds.length) return null;
    const isJokerPair = pairRank === 'smallJoker' || pairRank === 'bigJoker';
    if (isJokerPair && pairNeed > 0) return null; // 逢人配不能当王
    const cards = [...pairNaturals.slice(0, 2), ...wilds.slice(0, pairNeed)];
    return {
      rank: pairRank,
      point: effectiveRankValue(pairRank, level),
      cards: Object.freeze(cards),
      wildUsed: pairNeed,
    };
  }

  // 自然牌全部是三张本体：对子只能由两张逢人配按级牌组成（级牌对）
  if (wilds.length === tripleNeed + 2) {
    return {
      rank: level,
      point: LEVEL_CARD_VALUE,
      cards: Object.freeze(wilds.slice(0, 2)),
      wildUsed: 2,
    };
  }
  return null;
}

/**
 * 三带二的对子部分是否为受保护翅膀：王对 / 级牌对 / isMaster 大对。
 * 这类对子本身是强控制牌，不得作为普通三带二的翅膀消耗（H1 一手出完除外）。
 */
export function isProtectedWingFullHouse(combo: Combo, input: RuleInput): boolean {
  const wing = fullHouseWingOf(combo, input.observation.level);
  if (!wing) return false;
  if (wing.rank === 'smallJoker' || wing.rank === 'bigJoker') return true;
  if (wing.point >= LEVEL_CARD_VALUE) return true;
  const pairCombo: Combo = Object.freeze({
    type: 'pair',
    cards: wing.cards,
    key: comboKey('pair', 2, wing.point),
    size: 2,
    wildUsed: wing.wildUsed,
  });
  return input.belief.isMaster(pairCombo);
}

/**
 * H8：三带二不得拿 王对 / 级牌对 / isMaster 大对 当普通翅膀（候选过滤时直接剔除）；
 * 例外：H1 一手出完（combo.size === hand.length）。
 */
export function filterH8(candidates: readonly Combo[], input: RuleInput): Combo[] {
  const wholeHandFinish = input.hand.length;
  return candidates.filter(
    (combo) => combo.size === wholeHandFinish || !isProtectedWingFullHouse(combo, input),
  );
}

// ---------------------------------------------------------------------------
// 炸弹使用 allowBomb（规格 4.5）
// ---------------------------------------------------------------------------

/**
 * allowBomb(a, ctx)：炸弹类候选必须满足 a ~ d 任一条件才允许打出（H1 已在流水线更早处返回）。
 * 非炸弹候选恒返回 true。
 */
export function allowBomb(combo: Combo, input: RuleInput): boolean {
  if (!isBombClass(combo)) return true;
  const { observation, config, profile } = input;
  const after = afterPlayProfile(combo, input);
  const owner = observation.lastPlaySeat;
  const ownerIsOpponent = owner !== null && isOpponentSeat(owner);
  const ownerCards = owner !== null ? observation.handCounts[owner] : Number.POSITIVE_INFINITY;

  // a：炸后剩余手牌的估计手数 R_after ≤ bombAllowAfterHands（基本能走完）
  if (after.hands <= config.bombAllowAfterHands) return true;

  // b：对手出牌后剩余 ≤ bombAllowThreatCards，且炸后 S_after ≤ M_after + B_after + 余量（能守住领出权）
  if (
    ownerIsOpponent &&
    ownerCards <= config.bombAllowThreatCards &&
    after.S <= after.M + after.B + config.bombAllowDeficitMargin
  ) {
    return true;
  }

  // c：对手出 ≥ bombAllowBigComboSize 张的大牌型，且我 S ≥ bombAllowMinSmallCards、至少还有 2 个炸弹
  const lastPlay = observation.lastPlay;
  if (
    ownerIsOpponent &&
    lastPlay !== null &&
    lastPlay.size >= config.bombAllowBigComboSize &&
    profile.S >= config.bombAllowMinSmallCards &&
    profile.B >= config.bombAllowMinBombs
  ) {
    return true;
  }

  // d：团队名次需要：对家已出完，且炸能降低我的 R 至少 1，或拦住剩余 ≤ bombAllowBlockCards 的对手
  if (observation.handCounts[PARTNER_SEAT] === 0) {
    if (after.hands <= profile.hands - 1) return true;
    if (ownerIsOpponent && ownerCards <= config.bombAllowBlockCards) return true;
  }

  // e）PartnerFirst（对家已头游）：积极拦住剩余 <= partnerFirstBlockCards 的对手
  if (
    input.context.mode === 'PartnerFirst' &&
    ownerIsOpponent &&
    ownerCards <= config.partnerFirstBlockCards
  ) {
    return true;
  }

  // f）OppFirst 的 supporter：用炸弹为 runner（对家）保住领出权（对家估计手数已很少时果断拦下对手）
  if (
    input.context.mode === 'OppFirst' &&
    input.context.role === 'supporter' &&
    ownerIsOpponent &&
    input.context.partnerHands > 0 &&
    input.context.partnerHands <= config.oppFirstSupporterBombRunnerHands
  ) {
    return true;
  }

  return false;
}

// ---------------------------------------------------------------------------
// 打分（规格 4.3 / 4.4）
// ---------------------------------------------------------------------------

const LONG_LEAD_TYPES: ReadonlySet<ComboType> = new Set<ComboType>([
  'straight',
  'consecutivePairs',
  'steelPlate',
]);

/** 领出牌型加分：顺子 / 木板 / 钢板 / 三带二 +leadTypeBonusLong；对子 +leadTypeBonusPair */
function leadTypeBonus(combo: Combo, config: AIConfig): number {
  if (LONG_LEAD_TYPES.has(combo.type) || combo.type === 'fullHouse') return config.leadTypeBonusLong;
  if (combo.type === 'pair') return config.leadTypeBonusPair;
  return 0;
}

/** defense(c)：对手剩余不超过阈值时，多张牌型加分（与 H2 / H3 保持一致：单张不加，受 H2 过滤） */
function leadDefense(combo: Combo, input: RuleInput): number {
  const { observation, config, context } = input;
  const opponentLow = SEATS.some((seat) => {
    if (!isOpponentSeat(seat)) return false;
    const k = observation.handCounts[seat];
    return k > 0 && k <= config.leadDefenseOpponentMaxCards;
  });
  if (!opponentLow || combo.size < 2) return 0;
  // PartnerFirst（对家已头游）：防守项权重 x partnerFirstDefenseMultiplier
  const multiplier = context.mode === 'PartnerFirst' ? config.partnerFirstDefenseMultiplier : 1;
  return config.leadDefenseBonus * multiplier;
}

/** support(c)：对家只剩 1 张 → 领低单张加分；对家只剩 2 张 → 领低对子或低单张加分 */
function leadSupport(combo: Combo, input: RuleInput): number {
  const { observation, config, belief, context } = input;
  const partnerCards = observation.handCounts[PARTNER_SEAT];
  if (partnerCards <= 0) return 0;
  const lowSingle = combo.type === 'single' && !belief.isMaster(combo);
  const lowPair = combo.type === 'pair' && !belief.isMaster(combo);
  if (partnerCards === 1) return lowSingle ? config.leadSupportOneBonus : 0;
  if (partnerCards === 2) return lowPair || lowSingle ? config.leadSupportTwoBonus : 0;
  // Normal 保护模式（对家剩 3..partnerProtectCards 张）：领低单张 / 低对子小幅配合
  if (context.partnerProtect && (lowSingle || lowPair)) return config.partnerProtectSupportBonus;
  return 0;
}

/**
 * 领出打分（规格 4.3）：
 *   leadSizeWeight * cards(c)（炸弹类取 0）
 *   - leadPowerPenalty * 点数（还有小牌时越小的越先出；只剩大牌和炸弹时反过来从最大牌开始）
 *   + typeBonus[type]
 *   - leadMasterPenalty * [master 且还有小牌]
 *   - leadBombPenalty * [炸弹类 且 R_left > 阈值]（兜底项，主要由 H7 剔除）
 *   + defense(c) + support(c)
 */
export function leadScore(combo: Combo, input: RuleInput): number {
  const { config, belief, profile } = input;
  const bombClass = isBombClass(combo);
  const master = belief.isMaster(combo);
  const point = comboPointOf(combo);
  const sizeTerm = bombClass ? 0 : combo.size * config.leadSizeWeight;
  // 还有小牌（S_left > 0）时点数越小越先出；只剩大牌和炸弹时从最大牌开始连续出，保持领出权
  const powerDirection = profile.S > 0 ? 1 : -1;
  const powerTerm = -config.leadPowerPenalty * point * powerDirection;
  const typeBonus = leadTypeBonus(combo, config);
  const masterPenalty = master && profile.S > 0 ? -config.leadMasterPenalty : 0;
  const bombPenalty =
    bombClass && profile.hands > config.h7BombRestrictAboveHands ? -config.leadBombPenalty : 0;
  // OppFirst 的 runner："尽快减少手数"——每打出一张牌加分
  const shedBonus =
    input.context.mode === 'OppFirst' && input.context.role === 'runner'
      ? config.oppFirstRunnerShedBonus * combo.size
      : 0;
  return (
    sizeTerm +
    powerTerm +
    typeBonus +
    masterPenalty +
    bombPenalty +
    shedBonus +
    leadDefense(combo, input) +
    leadSupport(combo, input)
  );
}

/** 跟牌打分明细（便于调试与单测） */
export interface FollowScoreDetail {
  readonly score: number;
  readonly afterHandScore: number;
  readonly afterS: number;
  readonly afterM: number;
  readonly afterB: number;
  readonly afterHands: number;
  readonly brokenCombos: number;
  readonly brokenBombs: number;
  /** 被拆组合中「剩余部分仍含 isMaster 控制牌」的数量（拆牌惩罚减半） */
  readonly brokenProtectedHalves: number;
  /** 实际计入的拆牌惩罚（κ 部分，已应用半边控制牌减免） */
  readonly breakPenalty: number;
  readonly overshoot: number;
  readonly pWin: number;
  readonly leadValue: number;
  readonly partnerPenalty: number;
  readonly threatBonus: number;
  readonly wildSpend: number;
  readonly spendPenalty: number;
  /** OppFirst runner 的"尽快减少手数"加分 */
  readonly runnerShedBonus: number;
  /** Normal 保护模式下抢回领出权的价值 */
  readonly protectLeadValue: number;
  /** OppFirst supporter 拦截唯一剩余对手、抢回出牌权的价值 */
  readonly supporterInterceptValue: number;
}

/**
 * 跟牌打分（规格 4.4）：
 *   HandScore(bestDecomp(hand - a))
 *   + τ * pWin(a) * min(1, S_after)
 *   - κ * 被拆掉的组合数 - κ_bomb * 拆掉炸弹
 *   - ε * (a 的点数 - 最小可压点数)
 *   - π * [压的是对家的牌]
 *   + threatBonus(a)（压住剩余不超过 3 张的对手，+2 至 +4）
 *   - wildSpend(a) - spendPenalty(a)
 */
export function evaluateFollow(
  combo: Combo,
  input: RuleInput,
  minBeatingPoint: number,
): FollowScoreDetail {
  const { observation, belief, config, profile, context } = input;
  const after = afterPlayProfile(combo, input);
  // κ 只统计原拆法中直接被动作 a 触碰破坏的组；剩余部分仍含 isMaster 控制牌时该组拆牌惩罚减半
  const broken = countBrokenCombosWithControl(
    combo,
    profile.decomposition,
    observation.level,
    belief,
  );
  const breakPenalty =
    config.followBreakComboPenalty *
    Math.max(
      0,
      broken.combos -
        (1 - config.followBrokenHalfControlFactor) * broken.protectedHalves,
    );
  const pWin = belief.pWin(combo);
  const leadValue = config.followLeadValueTau * pWin * Math.min(1, after.S);
  const overshoot = Math.max(0, comboPointOf(combo) - minBeatingPoint);
  const partnerTable = observation.lastPlaySeat === PARTNER_SEAT;

  // π 倍率：Normal 保护模式 x1.5；OppFirst 的 supporter x2（更不压对家）；
  // H4 过桥候选（对家牌多且出非 master 小牌）再乘 followPartnerBridgePenaltyMultiplier，让非控制小牌可顺手过桥
  let partnerPenalty = 0;
  if (partnerTable) {
    let weight = config.followPartnerPenalty;
    if (context.mode === 'Normal' && context.partnerProtect) {
      weight *= config.partnerProtectPiMultiplier;
    }
    if (context.mode === 'OppFirst' && context.role === 'supporter') {
      weight *= config.oppFirstSupporterPiMultiplier;
    }
    if (isBridgePartnerPlay(combo, input, after)) {
      weight *= config.followPartnerBridgePenaltyMultiplier;
    }
    partnerPenalty = weight;
  }

  // threatBonus：压住剩余少的对手；PartnerFirst 时防守项权重 x partnerFirstDefenseMultiplier
  let threatBonus = 0;
  const owner = observation.lastPlaySeat;
  if (owner !== null && isOpponentSeat(owner)) {
    const k = observation.handCounts[owner];
    let base = 0;
    if (k > 0 && k <= config.threatUrgentCards) base = config.followThreatUrgentBonus;
    else if (k > 0 && k <= config.followThreatMaxCards) base = config.followThreatWarningBonus;
    const defenseMultiplier =
      context.mode === 'PartnerFirst' ? config.partnerFirstDefenseMultiplier : 1;
    threatBonus = base * defenseMultiplier;
  }

  const wildSpend = config.omega * comboWildWaste(combo);
  // PartnerFirst：炸弹使用惩罚 x partnerFirstBombPenaltyMultiplier（0.5）
  const bombPenaltyMultiplier =
    context.mode === 'PartnerFirst' ? config.partnerFirstBombPenaltyMultiplier : 1;
  const spendPenalty = isBombClass(combo)
    ? config.wB * bombPenaltyMultiplier
    : belief.isMaster(combo)
      ? config.wM
      : 0;

  // OppFirst 的 runner："尽快减少手数"——每打出一张牌加分
  const runnerShedBonus =
    context.mode === 'OppFirst' && context.role === 'runner'
      ? config.oppFirstRunnerShedBonus * combo.size
      : 0;

  // Normal 保护模式：抢回领出权（好给对家喂牌）的额外价值
  const protectLeadValue = context.partnerProtect
    ? config.partnerProtectLeadValue * pWin
    : 0;

  // OppFirst 的 supporter：面对唯一剩余对手的出牌时，鼓励拦截并抢回出牌权（喂牌给 runner）
  const supporterInterceptValue =
    context.mode === 'OppFirst' &&
    context.role === 'supporter' &&
    owner !== null &&
    isOpponentSeat(owner)
      ? config.oppFirstSupporterInterceptValue * pWin
      : 0;

  const score =
    after.handScore +
    leadValue -
    breakPenalty -
    config.followBreakBombPenalty * broken.bombs -
    config.followOvershootPenalty * overshoot -
    partnerPenalty +
    threatBonus -
    wildSpend -
    spendPenalty +
    runnerShedBonus +
    protectLeadValue +
    supporterInterceptValue;
  return {
    score,
    afterHandScore: after.handScore,
    afterS: after.S,
    afterM: after.M,
    afterB: after.B,
    afterHands: after.hands,
    brokenCombos: broken.combos,
    brokenBombs: broken.bombs,
    brokenProtectedHalves: broken.protectedHalves,
    breakPenalty,
    overshoot,
    pWin,
    leadValue,
    partnerPenalty,
    threatBonus,
    wildSpend,
    spendPenalty,
    runnerShedBonus,
    protectLeadValue,
    supporterInterceptValue,
  };
}

export function followScore(combo: Combo, input: RuleInput, minBeatingPoint: number): number {
  return evaluateFollow(combo, input, minBeatingPoint).score;
}

/**
 * 高控制力牌型（单张 / 对子 / 三张 达到 isMaster 或点数 ≥ 级牌）的 pass 失权风险：
 * 放弃跟牌等于把领出权白送给对手，按牌力给出递增的失权风险加分（基础 + isMaster 额外）。
 * 普通小牌返回 0。
 */
function highControlPassRisk(lastPlay: Combo, input: RuleInput): number {
  if (lastPlay.type !== 'single' && lastPlay.type !== 'pair' && lastPlay.type !== 'triple') {
    return 0;
  }
  const master = input.belief.isMaster(lastPlay);
  if (!master && comboPointOf(lastPlay) < LEVEL_CARD_VALUE) return 0;
  return (
    input.config.followPassRiskControlBonus +
    (master ? input.config.followPassRiskControlMasterBonus : 0)
  );
}

/**
 * passRisk：当前最大牌来自对手时的 pass 风险
 * - 该对手剩余 ≤ followPassRiskMaxOpponentCards → followPassRiskFinish（3）
 * - 对手刚出 ≥ followPassRiskBigComboMinSize 张的牌 → followPassRiskBigCombo（0.5）
 * - 高控制力牌型（单/对/三 达到 isMaster 或 ≥ 级牌）→ followPassRiskControlBonus (+ master 额外加分)
 * - 其余 0
 */
export function passRisk(input: RuleInput): number {
  const { observation, config } = input;
  const lastPlay = observation.lastPlay;
  const owner = observation.lastPlaySeat;
  if (lastPlay === null || owner === null || !isOpponentSeat(owner)) return 0;
  let risk = 0;
  const ownerCards = observation.handCounts[owner];
  if (ownerCards <= config.followPassRiskMaxOpponentCards) {
    risk = Math.max(risk, config.followPassRiskFinish);
  }
  if (lastPlay.size >= config.followPassRiskBigComboMinSize) {
    risk = Math.max(risk, config.followPassRiskBigCombo);
  }
  risk = Math.max(risk, highControlPassRisk(lastPlay, input));
  return risk;
}

/** pass 打分：HandScore(hand) - passRisk；OppFirst 的 supporter 额外 + pass 加分（更多 pass） */
export function passScore(input: RuleInput): number {
  const { context, config } = input;
  // OppFirst 的 supporter："更多 pass" 只适用于不抢队友（对家出牌）的场景；
  // 面对唯一剩余对手的出牌时绝不给 pass 加分（反而鼓励拦截，见 evaluateFollow 的 supporterInterceptValue）
  const owner = input.observation.lastPlaySeat;
  const facingOpponent = owner !== null && isOpponentSeat(owner);
  const bonus =
    context.mode === 'OppFirst' && context.role === 'supporter' && !facingOpponent
      ? config.oppFirstSupporterPassBonus
      : 0;
  // PartnerFirst：防守项权重 x partnerFirstDefenseMultiplier 同样作用于 passRisk（更积极拦住对手）
  const riskMultiplier =
    context.mode === 'PartnerFirst' ? config.partnerFirstDefenseMultiplier : 1;
  return (
    handScore(input.profile.decomposition, input.belief, input.config) -
    passRisk(input) * riskMultiplier +
    bonus
  );
}

/** 候选预筛：按廉价启发式排序后取前 followCandidateLimit 个（控制耗时） */
export function preselectFollowCandidates(
  candidates: readonly Combo[],
  input: RuleInput,
): Combo[] {
  const { config, profile, observation, belief } = input;
  const limit = Math.max(1, Math.floor(config.followCandidateLimit));
  if (candidates.length <= limit) return [...candidates];
  const before = profile.decomposition;
  const scored = candidates.map((combo) => {
    const inDecomp = before.some((part) => sameCardSet(part, combo));
    const broken = countBrokenCombosWithControl(
      combo,
      before,
      observation.level,
      belief,
    );
    const effectiveBroken = Math.max(
      0,
      broken.combos - (1 - config.followBrokenHalfControlFactor) * broken.protectedHalves,
    );
    const heuristic =
      (inDecomp ? config.followPreselectInDecompBonus : 0) -
      (isBombClass(combo) ? config.followPreselectBombPenalty : 0) -
      effectiveBroken * config.followPreselectBrokenPenalty +
      combo.size * config.followPreselectSizeBonus -
      comboPointOf(combo) * config.followPreselectPointPenalty;
    return { combo, heuristic };
  });
  scored.sort(
    (a, b) =>
      b.heuristic - a.heuristic ||
      a.combo.key - b.combo.key ||
      comboIdKey(a.combo).localeCompare(comboIdKey(b.combo)),
  );
  return scored.slice(0, limit).map((item) => item.combo);
}

/** 合法候选中“最小可压点数”（用于 ε 大炮打蚊子惩罚；无候选时为 0） */
export function minimalBeatingPoint(legal: readonly Combo[]): number {
  let min = Number.POSITIVE_INFINITY;
  for (const combo of legal) min = Math.min(min, comboPointOf(combo));
  return Number.isFinite(min) ? min : 0;
}

// ---------------------------------------------------------------------------
// 决策流水线（规格第 0 节）
// ---------------------------------------------------------------------------

export interface Decision {
  readonly action: Combo | 'pass';
  readonly reason: string;
}

/** 回退：没有候选时返回 legal 的第一个（绝不抛异常） */
function fallbackDecision(
  observation: Observation,
  legal: readonly Combo[],
  canPass: boolean,
  reason: string,
): Decision {
  if (legal.length > 0) return { action: legal[0], reason };
  if (canPass) return { action: 'pass', reason };
  const { combos } = legalActions(observation);
  if (combos.length > 0) {
    return { action: combos[0], reason: `${reason}（legal 为空，回退适配层首个合法动作）` };
  }
  return { action: 'pass', reason: `${reason}（无任何合法动作，兜底 pass）` };
}

/** 领出候选：取自 decompose 的前 K 个最优拆法里的组合（与 legal 对齐，保证合法性） */
export function leadCandidatesFromDecompositions(
  observation: Observation,
  belief: Belief,
  config: AIConfig,
  legal: readonly Combo[],
): Combo[] {
  const legalByKey = new Map<string, Combo>();
  for (const combo of legal) legalByKey.set(comboIdKey(combo), combo);
  const result: Combo[] = [];
  const seen = new Set<string>();
  const decompositions = decompose(observation.hand, observation.level, belief, config);
  for (const decomposition of decompositions) {
    for (const combo of decomposition) {
      const key = comboIdKey(combo);
      if (seen.has(key)) continue;
      const legalCombo = legalByKey.get(key);
      if (!legalCombo) continue;
      seen.add(key);
      result.push(legalCombo);
    }
  }
  return result;
}

function tieBreakLess(a: Combo, b: Combo): boolean {
  if (a.key !== b.key) return a.key < b.key;
  return comboIdKey(a).localeCompare(comboIdKey(b)) < 0;
}

/**
 * 领出严格禁炸（H7：R_left > h7BombRestrictAboveHands 且手里仍有非炸牌型）时的常规牌型兜底：
 * 当 H5（不得拆炸）因多套等价拆法把常规整组候选误判为“拆炸”而清空候选时，
 * 从 top-K 拆法的非炸弹整组（映射回 legal）或 legal 中的非炸弹常规牌型重新取候选，
 * 仍经 H2 / H3 / H8 过滤（绝不含炸弹类）。
 */
function leadingNonBombFallback(
  observation: Observation,
  belief: Belief,
  config: AIConfig,
  legal: readonly Combo[],
  input: RuleInput,
): Combo[] {
  if (observation.lastPlay !== null) return [];
  if (input.profile.hands <= config.h7BombRestrictAboveHands) return [];
  if (input.profile.S + input.profile.M <= 0) return [];
  const legalByKey = new Map<string, Combo>();
  for (const combo of legal) legalByKey.set(comboIdKey(combo), combo);
  const pool: Combo[] = [];
  const seen = new Set<string>();
  for (const decomposition of decompose(observation.hand, observation.level, belief, config)) {
    for (const combo of decomposition) {
      if (isBombClass(combo)) continue;
      const key = comboIdKey(combo);
      if (seen.has(key)) continue;
      const legalCombo = legalByKey.get(key);
      if (!legalCombo) continue;
      seen.add(key);
      pool.push(legalCombo);
    }
  }
  const candidates = pool.length > 0 ? pool : legal.filter((combo) => !isBombClass(combo));
  const filtered = filterH8(filterH3(filterH2(candidates, input), input), input);
  return filtered.filter((combo) => !isBombClass(combo));
}

/**
 * 决策流水线（规格第 0 节）：
 *   legal 为空防御 → H1 一手出完 → 领出：候选取自 top 拆法 + H5/H2/H3/H7 + leadScore；
 *   跟牌：H4/H6/H5/allowBomb 过滤 → 预筛 → followScore 与 passScore 比较；
 *   任何一步无候选都回退到 legal 的第一个。
 *   （M5 的残局搜索在此处按 context.endgame && config.useSearch 接入。）
 */
export function decideAction(
  observation: Observation,
  legal: readonly Combo[],
  canPass: boolean,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
  rng?: Rng,
): Decision {
  const hand = observation.hand;
  if (legal.length === 0) return fallbackDecision(observation, legal, canPass, '无合法候选');

  // H1：能一手出完手牌直接出（即使压的是对家）
  const finish = findWholeHandFinish(legal, hand);
  if (finish) return { action: finish, reason: `H1 一手出完：${comboLabel(finish)}` };

  const input = createRuleInput(observation, belief, config);
  const context = input.context;
  // M5：残局搜索（规格第 6 节；由 cfg.useSearch 控制）。预算内未完成任何采样 → 返回 null，降级到启发式打分。
  if (context.endgame && config.useSearch) {
    const searched = searchBest(observation, belief, config);
    if (searched) return searched;
  }
  const leading = observation.lastPlay === null;

  // M6：拟人化噪声（mistakeRate / randomBombProb > 0 时才启用；默认配置 0 → 完全走原路径）
  const noisy = config.mistakeRate > 0 || config.randomBombProb > 0;
  const noiseRng: Rng | undefined = noisy
    ? (rng ?? mulberry32(seedForObservation(observation, config.rngSeed)))
    : undefined;
  // 随机炸弹：达到概率时从合法炸弹里随机打出一手（不压对家的牌）
  if (noisy && noiseRng && config.randomBombProb > 0) {
    const roll = noiseRng();
    const partnerTable = !leading && observation.lastPlaySeat === PARTNER_SEAT;
    if (roll < config.randomBombProb && !partnerTable) {
      const bombs = legal.filter((combo) => isBombClass(combo));
      if (bombs.length > 0) {
        const pick = bombs[Math.min(bombs.length - 1, Math.floor(noiseRng() * bombs.length))];
        return { action: pick, reason: `noise: 随机炸弹 ${comboLabel(pick)}` };
      }
    }
  }

  if (leading) {
    if (legal.length === 1) {
      return { action: legal[0], reason: `legal 唯一候选：${comboLabel(legal[0])}` };
    }
    const raw = leadCandidatesFromDecompositions(observation, belief, config, legal);
    let candidates = filterH5(raw, input);
    candidates = filterH2(candidates, input);
    candidates = filterH3(candidates, input);
    candidates = filterH7(candidates, input);
    candidates = filterH8(candidates, input);
    if (candidates.length === 0) {
      // H7 严格禁炸可能清空候选（如常规整组被 H5 以拆炸剔除）：回退到常规非炸牌型领出
      candidates = leadingNonBombFallback(observation, belief, config, legal, input);
    }
    if (candidates.length === 0) {
      return fallbackDecision(observation, legal, canPass, '领出候选被硬规则清空，回退 legal[0]');
    }
    if (noisy && noiseRng && config.mistakeRate > 0 && candidates.length > 1) {
      const scored = candidates.map((combo) => ({
        action: combo as AgentAction,
        score: leadScore(combo, input),
      }));
      const picked = pickWithNoise(scored, config.mistakeRate, noiseRng);
      return {
        action: picked,
        reason: `noise: 领出 ${picked === 'pass' ? 'pass' : comboLabel(picked as Combo)}`,
      };
    }
    let best = candidates[0];
    let bestScore = leadScore(best, input);
    for (const combo of candidates.slice(1)) {
      const score = leadScore(combo, input);
      if (score > bestScore || (score === bestScore && tieBreakLess(combo, best))) {
        best = combo;
        bestScore = score;
      }
    }
    return { action: best, reason: `lead ${comboLabel(best)} score=${bestScore.toFixed(3)}` };
  }

  // ---- 跟牌 ----
  let candidates = [...legal];
  const partnerTable = observation.lastPlaySeat === PARTNER_SEAT;
  if (partnerTable) {
    candidates = filterH4(candidates, input);
    candidates = filterH6(candidates, input);
    if (candidates.length === 0) {
      if (canPass) {
        return {
          action: 'pass',
          reason: 'H4 对家出牌默认 pass（无可用例外，或例外被 H6 剔除炸弹）',
        };
      }
      return fallbackDecision(observation, legal, canPass, '对家出牌无候选且不可 pass');
    }
  }
  candidates = filterH5(candidates, input);
  candidates = filterH8(candidates, input);
  candidates = candidates.filter((combo) => !isBombClass(combo) || allowBomb(combo, input));
  if (candidates.length === 0) {
    if (canPass) return { action: 'pass', reason: 'H5 / H8 / allowBomb 剔除后无候选，pass' };
    return fallbackDecision(observation, legal, canPass, '候选被剔除且不可 pass，回退 legal[0]');
  }
  if (legal.length === 1) {
    return {
      action: candidates[0],
      reason: `legal 唯一候选（通过硬规则）：${comboLabel(candidates[0])}`,
    };
  }

  const preselected = preselectFollowCandidates(candidates, input);
  const minPoint = minimalBeatingPoint(legal);
  if (noisy && noiseRng && config.mistakeRate > 0) {
    const scored = preselected.map((combo) => ({
      action: combo as AgentAction,
      score: evaluateFollow(combo, input, minPoint).score,
    }));
    if (canPass) scored.push({ action: 'pass', score: passScore(input) });
    const picked = pickWithNoise(scored, config.mistakeRate, noiseRng);
    return {
      action: picked,
      reason: `noise: 跟牌 ${picked === 'pass' ? 'pass' : comboLabel(picked)}`,
    };
  }
  let bestCombo = preselected[0];
  let bestDetail = evaluateFollow(bestCombo, input, minPoint);
  for (const combo of preselected.slice(1)) {
    const detail = evaluateFollow(combo, input, minPoint);
    if (
      detail.score > bestDetail.score ||
      (detail.score === bestDetail.score && tieBreakLess(combo, bestCombo))
    ) {
      bestCombo = combo;
      bestDetail = detail;
    }
  }
  if (canPass) {
    const passValue = passScore(input);
    if (passValue > bestDetail.score) {
      return {
        action: 'pass',
        reason: `pass score=${passValue.toFixed(3)} > ${comboLabel(bestCombo)} score=${bestDetail.score.toFixed(3)}`,
      };
    }
  }
  return {
    action: bestCombo,
    reason: `follow ${comboLabel(bestCombo)} score=${bestDetail.score.toFixed(3)}`,
  };
}

// ---------------------------------------------------------------------------
// HeuristicAgent
// ---------------------------------------------------------------------------

export interface HeuristicAgentOptions {
  readonly name?: string;
  readonly config?: AIConfig;
  readonly belief?: Belief;
  /** 拟人化随机源（缺省用 mulberry32(config.rngSeed)；同一局面 + 同种子可复现） */
  readonly rng?: Rng;
}

/**
 * 启发式 Agent（M3：无残局搜索、无噪声）。
 * 自己维护 Belief（decide 时先 belief.update(obs)）；decide 额外返回 reason，便于调试与单测。
 */
export class HeuristicAgent implements Agent {
  readonly name: string;
  private readonly config: AIConfig;
  private readonly belief: Belief;
  /** 可选显式随机源；缺省时每次决策按「Observation 指纹 + config.rngSeed」构造随机源（无状态、可复现） */
  private readonly rng: Rng | undefined;

  constructor(options: HeuristicAgentOptions = {}) {
    this.name = options.name ?? 'HeuristicAgent';
    this.config = options.config ?? DEFAULT_AI_CONFIG;
    this.belief = options.belief ?? new Belief(this.config);
    this.rng = options.rng;
  }

  /** 当前记牌状态（测试 / 调试用途） */
  get currentBelief(): Belief {
    return this.belief;
  }

  /** 完整决策（含 reason 字符串，仅用于调试） */
  decide(observation: Observation, legal: readonly Combo[], canPass: boolean): Decision {
    this.belief.update(observation);
    return decideAction(observation, legal, canPass, this.belief, this.config, this.rng);
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    return this.decide(observation, legal, canPass).action;
  }

  /**
   * 进贡（模块 E，规格第 5 节）：同点数多张时选拿掉后 HandScore 最高的那张。
   * teamCooperation = false（M3 基线）时退化为 M3 行为：返回合法集合的第一个。
   */
  chooseTribute(observation: Observation, options: readonly Card[]): Card {
    if (options.length === 0) throw new Error('HeuristicAgent.chooseTribute: 可选集合为空');
    if (!this.config.teamCooperation) return options[0];
    this.belief.update(observation);
    return chooseTributeCard(observation, options, this.belief, this.config);
  }

  /**
   * 还贡（模块 E，规格第 5 节）：returnScore = HandScore(hand - c) + 权重 × isolation(c)。
   * teamCooperation = false（M3 基线）时退化为 M3 行为：返回合法集合的第一个。
   */
  chooseReturn(observation: Observation, options: readonly Card[]): Card {
    if (options.length === 0) throw new Error('HeuristicAgent.chooseReturn: 可选集合为空');
    if (!this.config.teamCooperation) return options[0];
    this.belief.update(observation);
    return chooseReturnCard(observation, options, this.belief, this.config);
  }
}