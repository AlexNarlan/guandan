/**
 * 模块 E：进贡与还贡（规格第 5 节）
 *
 * - 进贡：规则指定必须进的牌（最大的非配牌）；若同点数有多张可选，
 *   选拿掉之后 HandScore 最高的那张（即不破坏同花顺 / 顺子潜力的那张）。
 * - 还贡：从合法集合（点数不大于 10 的牌）里选：
 *     returnScore(c) = HandScore(hand - c) + returnIsolationWeight × isolation(c)
 *   即还出对自己影响最小、最孤立的牌；并列时选点数最小的（再按牌 id 确定性决胜）。
 *
 * 抗贡、谁先出牌由引擎处理；本模块只负责“从合法候选里挑一张”。
 */

import { effectiveRankValue, isJokerRank, naturalValue } from '../CardEvaluator';
import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import { bestDecomposition, handScore } from './decompose';
import type { Belief } from './belief';
import type { Card, Observation } from './types';

/**
 * 孤立度（越高越“孤立”，越适合还出去）：
 * 1. 手里没有同点数的其他牌 → + isolationNoSameRankBonus（没有对子 / 三条 / 炸弹潜力）；
 * 2. 手里没有相邻点数（±1）的其他牌 → + isolationNoNeighbourBonus（不参与顺子 / 木板 / 钢板）；
 * 3. 同花色 ±2 点内没有其他牌 → + isolationNoSuitNeighbourBonus（不参与同花顺）。
 */
export function isolationOfCard(
  card: Card,
  hand: readonly Card[],
  config: AIConfig = DEFAULT_AI_CONFIG,
): number {
  let isolation = 0;
  const others = hand.filter((item) => item.id !== card.id);
  if (!others.some((item) => item.rank === card.rank)) {
    isolation += config.isolationNoSameRankBonus;
  }
  if (!isJokerRank(card.rank)) {
    const value = naturalValue(card.rank);
    const hasRankNeighbour = others.some(
      (item) => !isJokerRank(item.rank) && Math.abs(naturalValue(item.rank) - value) === 1,
    );
    if (!hasRankNeighbour) isolation += config.isolationNoNeighbourBonus;
    const hasSuitNeighbour =
      card.suit !== null &&
      others.some(
        (item) =>
          item.suit === card.suit &&
          !isJokerRank(item.rank) &&
          Math.abs(naturalValue(item.rank) - value) <= 2,
      );
    if (!hasSuitNeighbour) isolation += config.isolationNoSuitNeighbourBonus;
  }
  return isolation;
}

/** 还贡评分：HandScore(hand - card) + returnIsolationWeight × isolation(card) */
export function returnScore(
  card: Card,
  hand: readonly Card[],
  level: Observation['level'],
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): number {
  const remaining = hand.filter((item) => item.id !== card.id);
  const decomposition =
    remaining.length === 0 ? [] : bestDecomposition(remaining, level, belief, config);
  return (
    handScore(decomposition, belief, config) +
    config.returnIsolationWeight * isolationOfCard(card, hand, config)
  );
}

/** 进贡选择：options 为规则指定的“必须进贡的牌”（同点数的多张） */
export function chooseTributeCard(
  observation: Observation,
  options: readonly Card[],
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): Card {
  if (options.length === 0) throw new Error('chooseTributeCard: 可选集合为空');
  if (options.length === 1) return options[0];
  const hand = observation.hand;
  const level = observation.level;
  let best = options[0];
  let bestScore = Number.NEGATIVE_INFINITY;
  for (const card of options) {
    const remaining = hand.filter((item) => item.id !== card.id);
    const decomposition =
      remaining.length === 0 ? [] : bestDecomposition(remaining, level, belief, config);
    const score = handScore(decomposition, belief, config);
    if (score > bestScore + 1e-9) {
      best = card;
      bestScore = score;
    }
  }
  return best;
}

/** 还贡选择：options 为规则指定的合法集合（点数 ≤10 的非逢人配牌，兜底由 TributeManager 决定） */
export function chooseReturnCard(
  observation: Observation,
  options: readonly Card[],
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
): Card {
  if (options.length === 0) throw new Error('chooseReturnCard: 可选集合为空');
  if (options.length === 1) return options[0];
  const hand = observation.hand;
  const level = observation.level;
  let best = options[0];
  let bestScore = returnScore(best, hand, level, belief, config);
  for (const card of options.slice(1)) {
    const score = returnScore(card, hand, level, belief, config);
    if (score > bestScore + 1e-9) {
      best = card;
      bestScore = score;
      continue;
    }
    if (Math.abs(score - bestScore) <= 1e-9) {
      // 并列时选点数最小的（再按牌 id 确定性决胜）
      const cardPoint = effectiveRankValue(card.rank, level);
      const bestPoint = effectiveRankValue(best.rank, level);
      if (cardPoint < bestPoint || (cardPoint === bestPoint && card.id < best.id)) {
        best = card;
        bestScore = score;
      }
    }
  }
  return best;
}
