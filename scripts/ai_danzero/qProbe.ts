/// <reference types="node" />
/**
 * E2c Q 校准采样（基准侧）：包裹 Agent，在每次决策后用与旧大师相同的编码口径
 * 计算「全部候选动作」的 Q，记录 maxQ 与所选项的 Q（**不改动内层 Agent 的行为**）。
 *
 * 用途：把 Q 与对局真实终局升级分（±1/2/3）对照，输出偏差 / MAE / Spearman / 分桶校准曲线，
 * 并按「该决策方最终是胜方还是负方」分组（检验 max Q 的乐观偏差与行动方偏差）。
 */

import { encodeAction, encodeState } from '../../src/core/ai_danzero/DanZeroEncoder';
import { stableActionKey } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import type { Agent, AgentAction, Card, Combo, Observation, Seat } from '../../src/core/ai_v2/types';

export interface QCalibSample {
  readonly seat: Seat;
  readonly maxQ: number;
  readonly chosenQ: number;
}

export interface QProbeSink {
  readonly samples: QCalibSample[];
}

/** 包裹 Agent：先让内层决策，再补算一次全候选 Q（只记录，不改变动作） */
export function wrapAgentWithQProbe(
  agent: Agent,
  seat: Seat,
  model: DanZeroModel,
  useMinusOneForPassOnly: boolean | undefined,
  sink: QProbeSink,
): Agent {
  const encodeOptions =
    useMinusOneForPassOnly === undefined ? undefined : { useMinusOneForPassOnly };
  return {
    name: agent.name,
    chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
      const action = agent.chooseAction(observation, legal, canPass);
      const candidates: (Combo | 'pass')[] = [...legal];
      if (canPass) candidates.push('pass');
      if (candidates.length === 0) return action;
      try {
        const state = encodeState(observation, undefined, encodeOptions);
        const qs = model.predictBatchWithSharedState(
          state,
          candidates.map((candidate) => encodeAction(candidate)),
        );
        const chosenKey = stableActionKey(action);
        let maxQ = Number.NEGATIVE_INFINITY;
        let chosenQ = Number.NaN;
        for (let i = 0; i < qs.length; i += 1) {
          if (qs[i] > maxQ) maxQ = qs[i];
          if (stableActionKey(candidates[i]) === chosenKey) chosenQ = qs[i];
        }
        if (!Number.isFinite(chosenQ)) chosenQ = maxQ;
        sink.samples.push({ seat, maxQ, chosenQ });
      } catch {
        // 采样异常不影响对局；丢弃该样本
      }
      return action;
    },
    chooseTribute(observation: Observation, options: readonly Card[]): Card {
      return agent.chooseTribute(observation, options);
    },
    chooseReturn(observation: Observation, options: readonly Card[]): Card {
      return agent.chooseReturn(observation, options);
    },
  };
}
