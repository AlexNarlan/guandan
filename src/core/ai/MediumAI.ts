/**
 * 中级 AI（老手）：最优拆牌 + 2v2 协同策略
 *
 * 核心规则：
 * 1. 领出：基于 HandDecomposer 的最优拆牌结构，优先清理孤立小单 / 小对与
 *    低点数散牌，保留控制牌（王、级牌、A）与炸弹；
 * 2. 不压队友：桌面最大牌属于对家时原则上 Pass 让路（除非自己能直接走完）；
 * 3. 阻击对手：对手（尤其下家）剩余 ≤5 张时果断顶大牌卡死；对手 ≤6 张时
 *    才考虑动用炸弹 / 同花顺；
 * 4. 留炸：只有对手快跑（≤6 张）或自己两手内可走完冲刺时才出炸弹；
 * 5. 智能还贡 / 双贡优先挑牌（见 HandDecomposer.chooseSmartReturnCard /
 *    chooseSmartPriorityCard：试算还出 / 收入候选牌后的整手估值）。
 *
 * 所有策略函数只接收严格只读的 AIPlayerObservation，绝不接触其他玩家手牌。
 */

import { BOMB_TIER } from '../types';
import type { Card, EvaluatedHand, Level } from '../types';
import { canBeat, evaluateAll, isWildCard } from '../CardEvaluator';
import { SEATS } from '../Deck';
import type { Seat } from '../Deck';
import { decideBasicBot } from '../BasicBot';
import { decomposeHand } from './HandDecomposer';
import type { HandDecomposition } from './HandDecomposer';
import {
  bombBeats,
  bombCandidates,
  candidateBeats,
  candidateKey,
  nonBombCandidatesOfKind,
  profileHand,
} from './candidates';
import type { PlayCandidate } from './candidates';
import type { AIDecision, AIPlayerObservation } from './types';

const PASS_DECISION: AIDecision = { type: 'pass' };

function playDecision(candidate: PlayCandidate): AIDecision {
  return { type: 'play', cards: candidate.cards, kind: candidate.kind };
}

/** 对手座位（排除自己与对家） */
function opponentSeats(observation: AIPlayerObservation): Seat[] {
  return SEATS.filter((seat) => seat !== observation.self && seat !== observation.partner);
}

function handSizeOf(observation: AIPlayerObservation, seat: Seat): number {
  if (seat === observation.self) return observation.hand.length;
  return observation.handCounts[seat] ?? 0;
}

function removeCards(hand: readonly Card[], cards: readonly Card[]): Card[] {
  const ids = new Set(cards.map((card) => card.id));
  return hand.filter((card) => !ids.has(card.id));
}

/** 打出某组牌后，剩余手牌的最优拆牌手数 */
export function remainingHandCount(
  hand: readonly Card[],
  cards: readonly Card[],
  level: Level,
): number {
  return decomposeHand(removeCards(hand, cards), level).handCount;
}

/** 领出候选：来自最优拆牌的各个牌组（保证候选彼此不重叠、决策连贯） */
export function collectLeadChoices(observation: AIPlayerObservation): PlayCandidate[] {
  const decomposition = decomposeHand(observation.hand, observation.level);
  const candidates: PlayCandidate[] = decomposition.groups.map((group) => ({
    cards: group.cards,
    kind: group.kind,
    length: group.cards.length,
    value: group.value,
    bombTier: group.bombTier,
    wildsUsed: group.wildsUsed,
    mainRank: group.hand.mainRank,
  }));
  return rankLeadChoices(candidates);
}

/** 领出候选的排序：优先低价值孤立小单 / 小对，保留控制牌、逢人配与炸弹 */
export function rankLeadChoices(candidates: readonly PlayCandidate[]): PlayCandidate[] {
  const kindWeight = (candidate: PlayCandidate): number => {
    switch (candidate.kind) {
      case 'single':
        return 0;
      case 'pair':
        return 1;
      case 'straight':
      case 'consecutivePairs':
      case 'steelPlate':
      case 'triple':
        return 2;
      case 'fullHouse':
        return 3;
      default:
        return 9;
    }
  };
  return [...candidates].sort((a, b) => {
    const aControl = a.bombTier > BOMB_TIER.NONE || a.value >= 14 ? 1 : 0;
    const bControl = b.bombTier > BOMB_TIER.NONE || b.value >= 14 ? 1 : 0;
    if (aControl !== bControl) return aControl - bControl;
    if (a.wildsUsed !== b.wildsUsed) return a.wildsUsed - b.wildsUsed;
    if (a.value !== b.value) return a.value - b.value;
    const kindDiff = kindWeight(a) - kindWeight(b);
    if (kindDiff !== 0) return kindDiff;
    return b.length - a.length;
  });
}

function chooseLead(observation: AIPlayerObservation): AIDecision {
  const hand = observation.hand;
  if (hand.length === 0) return PASS_DECISION;

  // 整手牌可以一次走完：直接出完
  if (hand.length <= 8) {
    const all = evaluateAll(hand, observation.level);
    if (all.length > 0) {
      return { type: 'play', cards: all[0].cards, kind: all[0].kind };
    }
  }

  const choices = collectLeadChoices(observation);
  if (choices.length === 0) {
    return decideBasicBot({ hand, level: observation.level, lastPlay: null });
  }
  const nonBomb = choices.filter((candidate) => candidate.bombTier === BOMB_TIER.NONE);
  const pool = nonBomb.length > 0 ? nonBomb : choices;
  return playDecision(pool[0]);
}

export interface FollowChoices {
  readonly sameKind: PlayCandidate[];
  readonly bombs: PlayCandidate[];
}

/** 跟牌候选：同牌型可压过的牌 + 可压过的炸弹 */
export function collectFollowChoices(observation: AIPlayerObservation): FollowChoices | null {
  const lastPlay = observation.lastPlay;
  if (!lastPlay) return null;
  const profile = profileHand(observation.hand, observation.level);
  if (lastPlay.bombTier > BOMB_TIER.NONE) {
    return {
      sameKind: [],
      bombs: bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb)),
    };
  }
  const sameKind = nonBombCandidatesOfKind(lastPlay.kind, profile).filter(
    (candidate) => candidate.length === lastPlay.length && candidate.value > lastPlay.value,
  );
  const bombs = bombCandidates(profile).filter((bomb) => bombBeats(lastPlay, bomb));
  return { sameKind, bombs };
}

/** 候选是否破坏了手里已有的炸弹 / 关键结构 */
function structureBreakPenalty(
  candidate: PlayCandidate,
  decomposition: HandDecomposition,
): number {
  const ids = new Set(candidate.cards.map((card) => card.id));
  let breaksBomb = false;
  let breaksStructure = false;
  for (const group of decomposition.groups) {
    const overlap = group.cards.filter((card) => ids.has(card.id)).length;
    if (overlap === 0) continue;
    // 候选恰好就是该完整牌组，不算破坏
    if (overlap === group.cards.length && candidate.cards.length === group.cards.length) continue;
    if (group.isBomb) breaksBomb = true;
    else if (
      group.kind === 'straight' ||
      group.kind === 'consecutivePairs' ||
      group.kind === 'steelPlate' ||
      group.kind === 'fullHouse'
    ) {
      breaksStructure = true;
    }
  }
  if (breaksBomb) return 2;
  if (breaksStructure) return 1;
  return 0;
}

/** 整手牌能否一次性打出并压过桌面 */
function findWholeHandFinish(observation: AIPlayerObservation): PlayCandidate | null {
  const hand = observation.hand;
  if (hand.length === 0 || hand.length > 8) return null;
  const lastPlay = observation.lastPlay;
  const interpretations = evaluateAll(hand, observation.level);
  if (interpretations.length === 0) return null;
  let chosen: EvaluatedHand | null = null;
  if (lastPlay) {
    const winners = interpretations.filter((candidate) => canBeat(candidate, lastPlay));
    if (winners.length === 0) return null;
    chosen = winners[winners.length - 1];
  } else {
    chosen = interpretations[0];
  }
  return {
    cards: hand,
    kind: chosen.kind,
    length: chosen.length,
    value: chosen.value,
    bombTier: chosen.bombTier,
    wildsUsed: hand.filter((card) => isWildCard(card, observation.level)).length,
    mainRank: chosen.mainRank,
  };
}


function chooseFollow(observation: AIPlayerObservation): AIDecision {
  const lastPlay = observation.lastPlay;
  if (!lastPlay) return chooseLead(observation);
  const hand = observation.hand;
  const lastByPartner = observation.lastMoveBy === observation.partner;

  // 1. 能一手走完优先（即便桌面是对家的牌，只要自己能直接走完）
  const finish = findWholeHandFinish(observation);
  if (finish) return playDecision(finish);

  // 2. 不压队友：桌面最大牌属于对家时 Pass 让路
  if (lastByPartner) return PASS_DECISION;

  const opponents = opponentSeats(observation);
  const activeOpponents = opponents.filter((seat) => handSizeOf(observation, seat) > 0);
  const danger5 = activeOpponents.some((seat) => handSizeOf(observation, seat) <= 5);
  const danger6 = activeOpponents.some((seat) => handSizeOf(observation, seat) <= 6);

  const decomposition = decomposeHand(hand, observation.level);
  const choices = collectFollowChoices(observation);
  if (!choices) return PASS_DECISION;

  // 3. 同牌型跟牌
  if (choices.sameKind.length > 0) {
    const scored = choices.sameKind.map((candidate) => ({
      candidate,
      penalty: structureBreakPenalty(candidate, decomposition),
    }));
    if (danger5) {
      // 阻击：果断顶大牌卡死，绝不放小牌（尽量不拆炸弹；若只能拆炸弹则改走炸弹逻辑）
      scored.sort((a, b) => {
        const aBreaksBomb = a.penalty >= 2 ? 1 : 0;
        const bBreaksBomb = b.penalty >= 2 ? 1 : 0;
        if (aBreaksBomb !== bBreaksBomb) return aBreaksBomb - bBreaksBomb;
        if (b.candidate.value !== a.candidate.value) return b.candidate.value - a.candidate.value;
        if (a.candidate.wildsUsed !== b.candidate.wildsUsed) {
          return a.candidate.wildsUsed - b.candidate.wildsUsed;
        }
        return a.penalty - b.penalty;
      });
      const top = scored[0];
      const finishesSoon = remainingHandCount(hand, top.candidate.cards, observation.level) <= 1;
      if (top.penalty < 2 || finishesSoon) return playDecision(top.candidate);
      // 只能拆炸弹硬顶时，落入下方炸弹逻辑（整炸卡死更优）
    } else {
      scored.sort((a, b) => {
        if (a.penalty !== b.penalty) return a.penalty - b.penalty;
        if (a.candidate.wildsUsed !== b.candidate.wildsUsed) {
          return a.candidate.wildsUsed - b.candidate.wildsUsed;
        }
        if (a.candidate.value !== b.candidate.value) return a.candidate.value - b.candidate.value;
        return a.candidate.length - b.candidate.length;
      });
      const best = scored[0];
      const breaksBomb = best.penalty >= 2;
      const finishesSoon = remainingHandCount(hand, best.candidate.cards, observation.level) <= 1;
      if (!breaksBomb || finishesSoon) {
        return playDecision(best.candidate);
      }
      // 不紧急且会拆炸弹：放弃用同牌型硬跟，转入炸弹评估（通常 Pass 保留炸弹）
    }
    scored.sort((a, b) => {
      if (a.penalty !== b.penalty) return a.penalty - b.penalty;
      if (a.candidate.wildsUsed !== b.candidate.wildsUsed) {
        return a.candidate.wildsUsed - b.candidate.wildsUsed;
      }
      if (a.candidate.value !== b.candidate.value) return a.candidate.value - b.candidate.value;
      return a.candidate.length - b.candidate.length;
    });
    const best = scored[0];
    const breaksBomb = best.penalty >= 2;
    const finishesSoon = remainingHandCount(hand, best.candidate.cards, observation.level) <= 1;
    if (!breaksBomb || finishesSoon) {
      return playDecision(best.candidate);
    }
    // 不紧急且会拆炸弹：放弃用同牌型硬跟，转入炸弹评估（通常 Pass 保留炸弹）
  }

  // 4. 炸弹：只在对手快跑（≤6 张）或自己两手内可走完冲刺时使用
  if (choices.bombs.length > 0) {
    const bombOptions = choices.bombs
      .map((candidate) => ({
        candidate,
        remaining: remainingHandCount(hand, candidate.cards, observation.level),
      }))
      .sort((a, b) => {
        if (a.candidate.bombTier !== b.candidate.bombTier) {
          return a.candidate.bombTier - b.candidate.bombTier;
        }
        if (a.candidate.value !== b.candidate.value) return a.candidate.value - b.candidate.value;
        if (a.candidate.wildsUsed !== b.candidate.wildsUsed) {
          return a.candidate.wildsUsed - b.candidate.wildsUsed;
        }
        return a.remaining - b.remaining;
      });
    if (danger6) return playDecision(bombOptions[0].candidate);
    const sprint = bombOptions.find((option) => option.remaining <= 1);
    if (sprint) return playDecision(sprint.candidate);
  }

  return PASS_DECISION;
}

/** 中级 AI 决策入口：只接收严格只读观测 */
export function decideMediumAI(observation: AIPlayerObservation): AIDecision {
  if (observation.hand.length === 0) return PASS_DECISION;
  if (!observation.lastPlay) return chooseLead(observation);
  return chooseFollow(observation);
}

/** 供高级 AI / 测试使用的合法候选汇总（不含 Pass） */
export function collectLegalCandidates(observation: AIPlayerObservation): PlayCandidate[] {
  if (!observation.lastPlay) return collectLeadChoices(observation);
  const choices = collectFollowChoices(observation);
  if (!choices) return [];
  const lastPlay = observation.lastPlay;
  const nonBomb = choices.sameKind.filter((candidate) => candidateBeats(candidate, lastPlay));
  const seen = new Set<string>();
  const result: PlayCandidate[] = [];
  for (const candidate of [...nonBomb, ...choices.bombs]) {
    const key = candidateKey(candidate);
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(candidate);
  }
  return result;
}

