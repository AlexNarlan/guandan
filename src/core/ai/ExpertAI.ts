/**
 * 高级 AI（大师）：记牌器倒推 + 带负向推理的 PIMC 蒙特卡洛模拟
 *
 * 合规性：
 * - 未知牌池 = 完整两副牌 − 自己手牌 − 场上所有已打出的明牌；
 * - 只从“未知牌池”中按各家剩余张数采样假想手牌，绝不读取真实手牌；
 * - Pass 负向推理只使用公开的 Pass 历史：若某家在面对单张 A / 对 K 等
 *   非队友牌型时主动 Pass，则采样时降低其持有更大单牌 / 对子的权重；
 * - 采样世界数提高至 40~60 组（默认 48），默认单步预算 120ms、硬上限 250ms；
 * - 保守覆盖：以中级策略推荐走法为强先验，只有替代走法推演胜率显著高出
 *   阈值（默认 5%）才切换，避免采样噪声破坏 2v2 默契配合；
 * - 推演使用近似中级策略的轻量 Rollout 评估候选出牌的胜率与手数期望。
 */

import { BOMB_TIER } from '../types';
import type { Card, EvaluatedHand, Level, NormalRank, Rank } from '../types';
import { effectiveRankValue, evaluate, evaluateAs, isWildCard } from '../CardEvaluator';
import { SEATS, createDeck, nextSeat, partnerOf, teamOf } from '../Deck';
import type { Seat, Team } from '../Deck';
import {
  bombBeats,
  bombCandidates,
  candidateKey,
  nonBombCandidatesOfKind,
  profileHand,
} from './candidates';
import type { HandProfile, PlayCandidate } from './candidates';
import { collectFollowChoices, collectLeadChoices, decideMediumAI } from './MediumAI';
import type { AIDecision, AIPlayerObservation } from './types';

export interface ExpertAIOptions {
  /** PIMC 采样世界数（40~60，默认 48） */
  readonly samples?: number;
  /** 单步耗时上限（毫秒，默认 120，硬上限 250） */
  readonly timeBudgetMs?: number;
  /** 替代走法需要超过中级基线的胜率阈值（默认 0.05，即 5%） */
  readonly switchThreshold?: number;
  /** 是否启用 Pass 负向推理采样（默认 true） */
  readonly usePassInference?: boolean;
  /** 随机数源（测试可注入确定性 RNG） */
  readonly rng?: () => number;
}

function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/**
 * 记牌器倒推：完整牌库 − 自己手牌 − 场上已打出的明牌 = 未知牌池。
 * 只使用公开信息与自己的手牌，绝不接触其他玩家真实手牌。
 */
export function computeUnknownPool(observation: AIPlayerObservation): Card[] {
  const seen = new Set<string>();
  for (const card of observation.playedCards) seen.add(card.id);
  for (const card of observation.hand) seen.add(card.id);
  return createDeck().filter((card) => !seen.has(card.id));
}

/** 某座位基于公开 Pass 历史得到的牌力否定约束 */
interface PassConstraint {
  /** 面对单张阈值：更低权重持有“有效点数更大”的牌 */
  singleThreshold: number | null;
  /** 面对对子阈值：更低权重持有更大点数的牌（对子概率惩罚） */
  pairThreshold: number | null;
}

function buildPassConstraints(
  observation: AIPlayerObservation,
): Partial<Record<Seat, PassConstraint>> {
  const constraints: Partial<Record<Seat, PassConstraint>> = {};
  for (const record of observation.passHistory) {
    const seat = record.player;
    if (seat === observation.self) continue;
    if (record.facedBy === null) continue;
    // 面对队友出牌时的 Pass 属于 2v2 默契让路，不泄露牌力
    if (record.facedBy === partnerOf(seat)) continue;
    const value = record.faced.value;
    const existing = constraints[seat] ?? { singleThreshold: null, pairThreshold: null };
    if (record.faced.kind === 'single') {
      if (existing.singleThreshold === null || value > existing.singleThreshold) {
        constraints[seat] = { ...existing, singleThreshold: value };
      }
    } else if (record.faced.kind === 'pair') {
      if (existing.pairThreshold === null || value > existing.pairThreshold) {
        constraints[seat] = { ...existing, pairThreshold: value };
      }
    }
  }
  return constraints;
}

function weightForConstraint(
  card: Card,
  level: Level,
  constraint: PassConstraint | undefined,
): number {
  if (!constraint) return 1;
  const value = effectiveRankValue(card.rank, level);
  let weight = 1;
  if (constraint.singleThreshold !== null && value > constraint.singleThreshold) {
    // 面对单张 A 等大单主动 Pass：持有更大单牌的权重显著降低
    weight *= 0.15;
  }
  if (constraint.pairThreshold !== null && value > constraint.pairThreshold) {
    // 面对对 K 等大对主动 Pass：高点数牌权重适度降低（组成更大对子概率下降）
    weight *= 0.35;
  }
  return Math.max(weight, 0.01);
}

function drawWeightedCard(
  remaining: Card[],
  level: Level,
  constraint: PassConstraint | undefined,
  rng: () => number,
): Card {
  if (!constraint || remaining.length === 1) {
    const index = Math.min(remaining.length - 1, Math.floor(rng() * remaining.length));
    return remaining.splice(index, 1)[0];
  }
  const weights = new Array<number>(remaining.length);
  let total = 0;
  for (let index = 0; index < remaining.length; index += 1) {
    const weight = weightForConstraint(remaining[index], level, constraint);
    weights[index] = weight;
    total += weight;
  }
  let roll = rng() * total;
  let chosen = remaining.length - 1;
  for (let index = 0; index < remaining.length; index += 1) {
    roll -= weights[index];
    if (roll <= 0) {
      chosen = index;
      break;
    }
  }
  return remaining.splice(chosen, 1)[0];
}

/**
 * 从未知牌池按各家剩余张数采样一组假想对手手牌。
 * 启用 Pass 负向推理时，根据公开 Pass 历史对高牌分配施加权重惩罚。
 */
export function sampleOpponentHands(
  observation: AIPlayerObservation,
  pool: readonly Card[],
  rng: () => number,
  usePassInference = true,
): Record<Seat, Card[]> | null {
  const constraints = usePassInference ? buildPassConstraints(observation) : {};
  const others = SEATS.filter((seat) => seat !== observation.self);
  const totalNeeded = others.reduce(
    (sum, seat) => sum + Math.max(0, observation.handCounts[seat] ?? 0),
    0,
  );
  if (pool.length === 0 && totalNeeded > 0) return null;

  // 优先处理带 Pass 约束的座位（先满足约束，剩余牌再分给无约束座位）
  const ordered = [...others].sort((a, b) => {
    const aConstrained = constraints[a] ? 1 : 0;
    const bConstrained = constraints[b] ? 1 : 0;
    if (aConstrained !== bConstrained) return bConstrained - aConstrained;
    return (observation.handCounts[a] ?? 0) - (observation.handCounts[b] ?? 0);
  });

  const remaining = [...pool];
  const hands: Record<Seat, Card[]> = { north: [], south: [], east: [], west: [] };
  let duplicateCounter = 0;
  for (const seat of ordered) {
    const count = Math.max(0, observation.handCounts[seat] ?? 0);
    const constraint = constraints[seat];
    for (let index = 0; index < count; index += 1) {
      if (remaining.length > 0) {
        hands[seat].push(drawWeightedCard(remaining, observation.level, constraint, rng));
      } else {
        const base = pool[duplicateCounter % pool.length];
        duplicateCounter += 1;
        hands[seat].push({ ...base, id: `${base.id}#sampled-${duplicateCounter}` });
      }
    }
  }
  return hands;
}

// ---------------------------------------------------------------------------
// 轻量推演（Rollout）：近似中级策略（不压队友 / 留炸 / 顶牌）
// ---------------------------------------------------------------------------

interface SimState {
  hands: Record<Seat, Card[]>;
  profiles: Partial<Record<Seat, HandProfile>>;
  turn: Seat;
  lastPlay: EvaluatedHand | null;
  lastMoveBy: Seat | null;
  passes: number;
}

function bombTierOfSize(size: number) {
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

function quickHand(
  kind: EvaluatedHand['kind'],
  cards: readonly Card[],
  value: number,
  bombTier: EvaluatedHand['bombTier'],
  mainRank: Rank,
): EvaluatedHand {
  return {
    kind,
    cards: [...cards],
    length: cards.length,
    mainRank,
    value,
    bombTier,
    wildAssignments: [],
  };
}

function quickSingle(card: Card, level: Level): EvaluatedHand {
  return quickHand('single', [card], effectiveRankValue(card.rank, level), BOMB_TIER.NONE, card.rank);
}

function quickFromCandidate(candidate: PlayCandidate): EvaluatedHand {
  return quickHand(
    candidate.kind,
    candidate.cards,
    candidate.value,
    candidate.bombTier,
    candidate.mainRank,
  );
}

function getProfile(state: SimState, seat: Seat, level: Level): HandProfile {
  const cached = state.profiles[seat];
  if (cached) return cached;
  const profile = profileHand(state.hands[seat], level);
  state.profiles[seat] = profile;
  return profile;
}

function nextActiveSeat(state: SimState, from: Seat): Seat {
  let seat = nextSeat(from);
  for (let guard = 0; guard < 4; guard += 1) {
    if (state.hands[seat].length > 0) return seat;
    seat = nextSeat(seat);
  }
  return from;
}

function applyPlayToState(
  state: SimState,
  seat: Seat,
  cards: readonly Card[],
  hand: EvaluatedHand,
): void {
  const list = state.hands[seat];
  for (const card of cards) {
    const index = list.findIndex((item) => item.id === card.id);
    if (index >= 0) list.splice(index, 1);
  }
  state.profiles[seat] = undefined;
  state.lastPlay = hand;
  state.lastMoveBy = seat;
  state.passes = 0;
  state.turn = nextActiveSeat(state, seat);
}

function applyPassToState(state: SimState, seat: Seat): void {
  state.passes += 1;
  const activeCount = SEATS.filter((item) => state.hands[item].length > 0).length;
  const lastBy = state.lastMoveBy;
  if (lastBy === null) {
    state.turn = nextActiveSeat(state, seat);
    return;
  }
  const winnerFinished = state.hands[lastBy].length === 0;
  const passesNeeded = winnerFinished ? activeCount : activeCount - 1;
  if (state.passes >= passesNeeded) {
    let leader: Seat;
    if (winnerFinished) {
      const partner = partnerOf(lastBy);
      leader = state.hands[partner].length > 0 ? partner : nextActiveSeat(state, lastBy);
    } else {
      leader = lastBy;
    }
    state.lastPlay = null;
    state.lastMoveBy = null;
    state.passes = 0;
    state.turn = leader;
  } else {
    state.turn = nextActiveSeat(state, seat);
  }
}

/**
 * 轻量领出：贴近中级 AI 的正常出牌习惯——
 * - 优先清理低点数非控制牌组，整组打出（三张按三张出、对子按对子出，不拆三张成对子）；
 * - 逢人配保留作控制牌，不当作普通单张 15 乱出；
 * - 只有手里只剩炸弹 / 逢人配时才退而求其次。
 */
function pickLead(profile: HandProfile, level: Level): { cards: Card[]; hand: EvaluatedHand } {
  interface LeadOption {
    readonly cards: Card[];
    readonly hand: EvaluatedHand;
    readonly value: number;
    readonly kindWeight: number;
  }
  const options: LeadOption[] = [];
  const pushOption = (
    kind: EvaluatedHand['kind'],
    cards: Card[],
    value: number,
    mainRank: Rank,
    kindWeight: number,
  ): void => {
    options.push({
      cards,
      hand: quickHand(kind, cards, value, BOMB_TIER.NONE, mainRank),
      value,
      kindWeight,
    });
  };

  for (const [rank, group] of profile.byRank) {
    if (group.length >= 4) continue; // 炸弹保留，不主动拆
    const value = effectiveRankValue(rank, level);
    if (group.length === 3) {
      pushOption('triple', group.slice(0, 3), value, rank, 2);
    } else if (group.length === 2) {
      pushOption('pair', group.slice(0, 2), value, rank, 1);
    } else {
      pushOption('single', group.slice(0, 1), value, rank, 0);
    }
  }

  // 王：成对按对子出，余单按单张出（王天然是控制牌）
  const pushJokers = (list: readonly Card[], rank: Rank, value: number): void => {
    if (list.length >= 2) {
      pushOption('pair', list.slice(0, 2), value, rank, 1);
      if (list.length % 2 === 1) pushOption('single', list.slice(-1), value, rank, 0);
    } else if (list.length === 1) {
      pushOption('single', [list[0]], value, rank, 0);
    }
  };
  pushJokers(profile.smallJokers, 'smallJoker', 16);
  pushJokers(profile.bigJokers, 'bigJoker', 17);

  if (options.length === 0) {
    // 只剩炸弹与 / 或逢人配：优先出最小炸弹；否则只能把逢人配当单张打出
    let bestRank: NormalRank | null = null;
    let bestValue = Infinity;
    for (const [rank, group] of profile.byRank) {
      if (group.length < 4) continue;
      const value = effectiveRankValue(rank, level);
      if (value < bestValue) {
        bestValue = value;
        bestRank = rank;
      }
    }
    if (bestRank) {
      const cards = (profile.byRank.get(bestRank) ?? []).slice(0, 8);
      return {
        cards,
        hand: quickHand('bomb', cards, bestValue, bombTierOfSize(cards.length), bestRank),
      };
    }
    const card = profile.wilds[0] ?? profile.hand[0];
    return { cards: [card], hand: quickSingle(card, level) };
  }

  options.sort((a, b) => {
    const aControl = a.value >= 14 ? 1 : 0;
    const bControl = b.value >= 14 ? 1 : 0;
    if (aControl !== bControl) return aControl - bControl;
    if (a.value !== b.value) return a.value - b.value;
    if (a.kindWeight !== b.kindWeight) return a.kindWeight - b.kindWeight;
    return b.cards.length - a.cards.length;
  });
  const best = options[0];
  return { cards: best.cards, hand: best.hand };
}


/** 轻量跟牌：不压队友、最小化消耗、对手 ≤6 张才动炸弹 */
function rolloutFollow(
  state: SimState,
  seat: Seat,
  level: Level,
): { cards: Card[]; hand: EvaluatedHand } | null {
  const lastPlay = state.lastPlay;
  if (!lastPlay) return null;
  const partner = partnerOf(seat);
  if (state.lastMoveBy === partner) return null;

  const profile = getProfile(state, seat, level);
  let danger5 = false;
  let danger6 = false;
  for (const other of SEATS) {
    if (other === seat || other === partner) continue;
    const count = state.hands[other].length;
    if (count > 0 && count <= 6) danger6 = true;
    if (count > 0 && count <= 5) danger5 = true;
  }

  if (lastPlay.bombTier > BOMB_TIER.NONE) {
    const bombs = bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb));
    if (bombs.length === 0) return null;
    bombs.sort((a, b) => {
      if (a.bombTier !== b.bombTier) return a.bombTier - b.bombTier;
      if (a.value !== b.value) return a.value - b.value;
      return a.wildsUsed - b.wildsUsed;
    });
    const pick = bombs[0];
    if (danger6 || profile.hand.length <= 7) {
      return { cards: [...pick.cards], hand: quickFromCandidate(pick) };
    }
    return null;
  }

  const sameKind = nonBombCandidatesOfKind(lastPlay.kind, profile).filter(
    (candidate) => candidate.length === lastPlay.length && candidate.value > lastPlay.value,
  );
  if (sameKind.length > 0) {
    if (danger5) {
      sameKind.sort((a, b) => {
        if (b.value !== a.value) return b.value - a.value;
        return a.wildsUsed - b.wildsUsed;
      });
    } else {
      sameKind.sort((a, b) => {
        if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
        if (a.value !== b.value) return a.value - b.value;
        return a.length - b.length;
      });
    }
    const pick = sameKind[0];
    return { cards: [...pick.cards], hand: quickFromCandidate(pick) };
  }

  const bombs = bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb));
  if (bombs.length > 0) {
    bombs.sort((a, b) => {
      if (a.bombTier !== b.bombTier) return a.bombTier - b.bombTier;
      if (a.value !== b.value) return a.value - b.value;
      return a.wildsUsed - b.wildsUsed;
    });
    const pick = bombs[0];
    const remaining = profile.hand.length - pick.cards.length;
    if (danger6 || remaining <= 2) {
      return { cards: [...pick.cards], hand: quickFromCandidate(pick) };
    }
  }
  return null;
}

interface RolloutOutcome {
  readonly winnerTeam: Team;
  readonly selfRemaining: number;
  readonly oppRemaining: number;
}

/** 仅统计两名真实对手（非自己、非对家）的剩余手牌数之和 */
function remainingOfOpponents(state: SimState, self: Seat): number {
  const partner = partnerOf(self);
  let total = 0;
  for (const seat of SEATS) {
    if (seat === self || seat === partner) continue;
    total += state.hands[seat].length;
  }
  return total;
}

function simulateFromCandidate(
  observation: AIPlayerObservation,
  sample: Record<Seat, Card[]>,
  candidate: PlayCandidate | null,
  level: Level,
): RolloutOutcome {
  const hands: Record<Seat, Card[]> = {
    north: [...sample.north],
    east: [...sample.east],
    south: [...sample.south],
    west: [...sample.west],
  };
  hands[observation.self] = [...observation.hand];

  const state: SimState = {
    hands,
    profiles: {},
    turn: observation.self,
    lastPlay: observation.lastPlay,
    lastMoveBy: observation.lastMoveBy,
    passes: Math.max(0, observation.consecutivePasses),
  };

  if (candidate === null) {
    applyPassToState(state, observation.self);
  } else {
    applyPlayToState(state, observation.self, candidate.cards, quickFromCandidate(candidate));
    if (state.hands[observation.self].length === 0) {
      return {
        winnerTeam: teamOf(observation.self),
        selfRemaining: 0,
        oppRemaining: remainingOfOpponents(state, observation.self),
      };
    }
  }

  let moves = 0;
  while (moves < 240) {
    moves += 1;
    const turn = state.turn;
    if (state.hands[turn].length === 0) {
      state.turn = nextActiveSeat(state, turn);
      continue;
    }
    if (state.lastPlay === null) {
      const profile = getProfile(state, turn, level);
      const choice = pickLead(profile, level);
      applyPlayToState(state, turn, choice.cards, choice.hand);
    } else {
      const choice = rolloutFollow(state, turn, level);
      if (choice) applyPlayToState(state, turn, choice.cards, choice.hand);
      else applyPassToState(state, turn);
    }
    if (state.hands[turn].length === 0) {
      return {
        winnerTeam: teamOf(turn),
        selfRemaining: state.hands[observation.self].length,
        oppRemaining: remainingOfOpponents(state, observation.self),
      };
    }
  }

  // 极端长局兜底：按剩余牌数判定
  const selfRemaining = state.hands[observation.self].length;
  const oppRemaining = remainingOfOpponents(state, observation.self);
  const selfTeam = teamOf(observation.self);
  const opponentTeam: Team = selfTeam === 'northSouth' ? 'eastWest' : 'northSouth';
  let selfTeamRemaining = selfRemaining;
  let oppTeamRemaining = 0;
  for (const seat of SEATS) {
    if (teamOf(seat) === selfTeam) selfTeamRemaining += seat === observation.self ? 0 : state.hands[seat].length;
    else oppTeamRemaining += state.hands[seat].length;
  }
  return {
    winnerTeam: selfTeamRemaining <= oppTeamRemaining ? selfTeam : opponentTeam,
    selfRemaining,
    oppRemaining,
  };
}


// ---------------------------------------------------------------------------
// PIMC：候选枚举 + 假想手牌分配 + 胜率 / 手数期望评估
// ---------------------------------------------------------------------------

interface PimcOption {
  readonly key: string;
  readonly candidate: PlayCandidate | null;
  readonly decision: AIDecision;
}

function candidateFromDecision(
  observation: AIPlayerObservation,
  decision: AIDecision,
): PlayCandidate | null {
  if (decision.type !== 'play') return null;
  const cards = decision.cards;
  if (cards.length === 0) return null;
  const evaluated = decision.kind
    ? evaluateAs(cards, observation.level, decision.kind)
    : evaluate(cards, observation.level);
  if (!evaluated) return null;
  return {
    cards,
    kind: evaluated.kind,
    length: evaluated.length,
    value: evaluated.value,
    bombTier: evaluated.bombTier,
    wildsUsed: cards.filter((card) => isWildCard(card, observation.level)).length,
    mainRank: evaluated.mainRank,
  };
}

function buildPimcOptions(
  observation: AIPlayerObservation,
  medium: AIDecision,
): PimcOption[] {
  const options: PimcOption[] = [];
  const seen = new Set<string>();
  const addCandidate = (candidate: PlayCandidate): void => {
    const key = candidateKey(candidate);
    if (seen.has(key)) return;
    seen.add(key);
    options.push({
      key,
      candidate,
      decision: { type: 'play', cards: candidate.cards, kind: candidate.kind },
    });
  };
  const addPass = (): void => {
    if (seen.has('pass')) return;
    seen.add('pass');
    options.push({ key: 'pass', candidate: null, decision: { type: 'pass' } });
  };

  const mediumCandidate = candidateFromDecision(observation, medium);
  if (mediumCandidate) addCandidate(mediumCandidate);
  else if (medium.type === 'pass') addPass();
  else return []; // 无法还原中级基线（理论上不会发生），直接回退中级策略

  if (!observation.lastPlay) {
    const choices = collectLeadChoices(observation);
    for (const choice of choices) {
      if (options.length >= 3) break;
      addCandidate(choice);
    }
    return options;
  }

  // 跟牌：Pass 永远是候选之一
  addPass();
  const choices = collectFollowChoices(observation);
  if (!choices) return options;

  const mediumKey = mediumCandidate ? candidateKey(mediumCandidate) : '';
  const sameSorted = [...choices.sameKind].sort((a, b) => {
    if (a.bombTier !== b.bombTier) return a.bombTier - b.bombTier;
    if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
    if (a.value !== b.value) return a.value - b.value;
    return a.length - b.length;
  });
  const different = (candidate: PlayCandidate): boolean => candidateKey(candidate) !== mediumKey;
  const alt = sameSorted.find(different);
  if (alt && options.length < 4) addCandidate(alt);
  const largest = [...sameSorted].reverse().find(different);
  if (largest && options.length < 4) addCandidate(largest);
  if (choices.bombs.length > 0 && options.length < 4) {
    const bestBomb = [...choices.bombs].sort((a, b) => {
      if (a.bombTier !== b.bombTier) return a.bombTier - b.bombTier;
      if (a.value !== b.value) return a.value - b.value;
      return a.wildsUsed - b.wildsUsed;
    })[0];
    addCandidate(bestBomb);
  }
  return options.slice(0, 4);
}


function shouldRunPimc(observation: AIPlayerObservation, options: readonly PimcOption[]): boolean {
  if (options.length < 2) return false;
  // 只看两名真实对手（不含对家），避免被队友剩牌少误触发推演
  const otherActive = SEATS.filter(
    (seat) =>
      seat !== observation.self &&
      seat !== observation.partner &&
      (observation.handCounts[seat] ?? 0) > 0,
  );
  const minOther =
    otherActive.length > 0
      ? Math.min(...otherActive.map((seat) => observation.handCounts[seat] ?? 0))
      : 0;
  if (minOther <= 12 || observation.hand.length <= 12) return true;
  // 有多种不同牌型的候选出牌（如常规牌型与炸弹并存）时也进行推演
  const playKinds = new Set<string>();
  for (const option of options) {
    if (option.candidate) playKinds.add(option.candidate.kind);
  }
  return playKinds.size >= 2;
}

function rolloutPayoff(observation: AIPlayerObservation, outcome: RolloutOutcome): number {
  const win = outcome.winnerTeam === teamOf(observation.self);
  // 胜率为主，同时体现手数期望：自己剩牌越少、对手剩牌越多越好
  return (win ? 10000 : 0) - 10 * outcome.selfRemaining + outcome.oppRemaining;
}

/**
 * 高级 AI 决策入口：记牌器倒推 + PIMC 推演。
 * 只接收严格只读的 AIPlayerObservation。
 */
export function decideExpertAI(
  observation: AIPlayerObservation,
  options: ExpertAIOptions = {},
): AIDecision {
  if (observation.hand.length === 0) return { type: 'pass' };
  const medium = decideMediumAI(observation);

  // 不压队友场合直接沿用中级策略（Pass 或直接走完），不做无谓推演
  if (observation.lastPlay && observation.lastMoveBy === observation.partner) {
    return medium;
  }

  // 能一手走完直接走完
  if (medium.type === 'play' && medium.cards.length === observation.hand.length) {
    return medium;
  }

  // 对手报单 / 少牌（≤5 张）时沿用中级策略的顶牌卡死规则，绝不放小牌或 Pass
  const dangerousOpponent = SEATS.some(
    (seat) =>
      seat !== observation.self &&
      seat !== observation.partner &&
      (observation.handCounts[seat] ?? 0) > 0 &&
      (observation.handCounts[seat] ?? 0) <= 5,
  );
  if (dangerousOpponent) return medium;

  const pimcOptions = buildPimcOptions(observation, medium);
  if (!shouldRunPimc(observation, pimcOptions)) return medium;

  // 采样世界数 40~60（默认 48）；单步预算 120ms，硬上限 250ms
  const sampleCount = Math.max(40, Math.min(60, Math.floor(options.samples ?? 48)));
  const budgetMs = Math.max(20, Math.min(250, options.timeBudgetMs ?? 120));
  const switchThreshold = Math.max(0, Math.min(1, options.switchThreshold ?? 0.05));
  const usePassInference = options.usePassInference ?? true;
  const rng = options.rng ?? Math.random;

  const pool = computeUnknownPool(observation);
  const samples: Array<Record<Seat, Card[]>> = [];
  for (let index = 0; index < sampleCount; index += 1) {
    const sample = sampleOpponentHands(observation, pool, rng, usePassInference);
    if (!sample) break;
    samples.push(sample);
  }
  if (samples.length === 0) return medium;

  const selfTeam = teamOf(observation.self);
  const totals = new Array<number>(pimcOptions.length).fill(0);
  const counts = new Array<number>(pimcOptions.length).fill(0);
  const wins = new Array<number>(pimcOptions.length).fill(0);
  const deadline = nowMs() + budgetMs;
  let timeUp = false;

  for (const sample of samples) {
    for (let index = 0; index < pimcOptions.length; index += 1) {
      if (nowMs() > deadline) {
        timeUp = true;
        break;
      }
      const outcome = simulateFromCandidate(
        observation,
        sample,
        pimcOptions[index].candidate,
        observation.level,
      );
      counts[index] += 1;
      totals[index] += rolloutPayoff(observation, outcome);
      if (outcome.winnerTeam === selfTeam) wins[index] += 1;
    }
    if (timeUp) break;
  }

  if (counts[0] === 0) return medium;
  const baselineWinRate = wins[0] / counts[0];

  // 以胜率为主、手数期望（payoff 均值）为平局判定，选出最佳替代走法
  let bestIndex = -1;
  let bestWinRate = Number.NEGATIVE_INFINITY;
  let bestAverage = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < pimcOptions.length; index += 1) {
    if (counts[index] === 0) continue;
    const winRate = wins[index] / counts[index];
    const average = totals[index] / counts[index];
    if (
      winRate > bestWinRate + 1e-9 ||
      (Math.abs(winRate - bestWinRate) <= 1e-9 && average > bestAverage)
    ) {
      bestWinRate = winRate;
      bestAverage = average;
      bestIndex = index;
    }
  }
  if (bestIndex <= 0) return medium;

  // 保守覆盖原则：替代走法胜率必须显著超过中级基线（默认 5%）才切换
  if (bestWinRate - baselineWinRate >= switchThreshold - 1e-9) {
    return pimcOptions[bestIndex].decision;
  }
  return medium;
}

