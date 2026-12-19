/**
 * 中级 AI（老手）：浅层 PIMC（16 组世界 / 40ms / 均匀采样 / 前 2~3 个常规候选）
 *
 * 与高级 AI 共用同一套 PIMC 搜索引擎（PimcEngine）：
 * - 中级档只降低算力梯度与候选维度，不做任何经验规则短路；
 * - 模型、推演与计分逻辑全部与高级档一致，仅 Pass 负向推理保持关闭（均匀采样）；
 * - 所有策略函数只接收严格只读的 AIPlayerObservation，绝不接触其他玩家手牌。
 */

import {
  MEDIUM_PIMC_CONFIG,
  collectFollowChoices,
  collectLeadChoices,
  collectLegalCandidates,
  rankLeadChoices,
  remainingHandCount,
  runPimcDecision,
} from './PimcEngine';
import type { AIDecision, AIPlayerObservation } from './types';

export {
  collectFollowChoices,
  collectLeadChoices,
  collectLegalCandidates,
  rankLeadChoices,
  remainingHandCount,
};

/** 中级 AI 决策入口：浅层 PIMC，只接收严格只读观测 */
export function decideMediumAI(observation: AIPlayerObservation): AIDecision {
  return runPimcDecision(observation, MEDIUM_PIMC_CONFIG);
}
