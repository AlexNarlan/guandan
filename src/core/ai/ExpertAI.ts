/**
 * 高级 AI（大师）：深层完全体 PIMC（60 组世界 / 160ms 预算 / 硬上限 250ms）
 *
 * 与中级 AI 共用同一套 PIMC 搜索引擎（PimcEngine）：
 * - 高级档开启 Pass 负向推理、扩充多维度战略候选池（最多 5~6 个候选）；
 * - 彻底删除“对手 ≤5 张直接退回中级”等跨级短路：除唯一动作或队友出牌且
 *   自己无法一手走完外，每一手都实打实运行深层 PIMC 搜索；
 * - 取消对中级基线的保守切换阈值，直接按多世界模拟的胜率与净收益选优，
 *   让残局避让小单、控炸留后手等行为通过胜率推演自然涌现。
 */

import { EXPERT_PIMC_CONFIG, computeUnknownPool, runPimcDecision, sampleOpponentHands } from './PimcEngine';
import type { AIDecision, AIPlayerObservation } from './types';

export { computeUnknownPool, sampleOpponentHands };

export interface ExpertAIOptions {
  /** 覆盖 PIMC 采样世界数（默认 60） */
  readonly samples?: number;
  /** 覆盖单步时间预算（毫秒，默认 160，硬上限 250） */
  readonly timeBudgetMs?: number;
  /** 是否启用 Pass 负向推理采样（默认 true） */
  readonly usePassInference?: boolean;
  /** 随机数源（测试可注入确定性 RNG） */
  readonly rng?: () => number;
}

/** 高级 AI 决策入口：深层完全体 PIMC，只接收严格只读观测 */
export function decideExpertAI(
  observation: AIPlayerObservation,
  options: ExpertAIOptions = {},
): AIDecision {
  return runPimcDecision(observation, EXPERT_PIMC_CONFIG, options);
}
