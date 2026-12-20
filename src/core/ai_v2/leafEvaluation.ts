/**
 * 叶子估值（规格第 6 节）——独立文件，便于整体替换
 *
 * - 终局：团队名次的升级数 × searchTerminalUpgradeWeight
 *   （MAX 方 = 我 0 + 对家 2：我方赢 → +升级数，输 → −升级数；权重放大使终局绝对主导叶子值）；
 * - 未终局：MAX 方两手 HandScore 之和 − MIN 方（对手 1、3）两手 HandScore 之和；
 * - 【硬约束】叶子里的拆牌一律使用 greedyDecompose，绝不调用 DFS 版 decompose。
 */

import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import { greedyDecompose, handScore } from './decompose';
import { isOpponentSeat } from './seats';
import type { GameSimulator } from './simulator';
import type { Belief } from './belief';
import type { Card, Seat } from './types';

/** 叶子估值缓存：手牌签名 → HandScore（一次搜索内 belief / 级牌固定，可安全复用） */
export type LeafScoreCache = Map<string, number>;

const SEATS_ORDER: readonly Seat[] = [0, 1, 2, 3];

function handKey(cards: readonly Card[]): string {
  return cards
    .map((card) => card.id)
    .sort()
    .join(',');
}

function scoreHand(
  hand: readonly Card[],
  level: GameSimulator['level'],
  belief: Belief,
  config: AIConfig,
  cache?: LeafScoreCache,
): number {
  if (hand.length === 0) return 0;
  const key = handKey(hand);
  const cached = cache?.get(key);
  if (cached !== undefined) return cached;
  const decomposition = greedyDecompose(hand, level, belief);
  const score = handScore(decomposition, belief, config);
  cache?.set(key, score);
  return score;
}

/**
 * 叶子估值：
 * @param sim   当前（完全信息采样世界中的）局面模拟器
 * @param belief 根节点的记牌状态（只用于 HandScore 的 isMaster 判定）
 * @param cache 可选的叶子分缓存（跨节点复用同一手牌的贪心估值）
 */
export function evaluateLeaf(
  sim: GameSimulator,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
  cache?: LeafScoreCache,
): number {
  const terminal = sim.terminalValue();
  if (terminal !== null) return terminal * config.searchTerminalUpgradeWeight;

  let value = 0;
  for (const seat of SEATS_ORDER) {
    const score = scoreHand(sim.handOf(seat), sim.level, belief, config, cache);
    value += isOpponentSeat(seat) ? -score : score;
  }
  return value;
}
