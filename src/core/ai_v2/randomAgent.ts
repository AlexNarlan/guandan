/**
 * 随机 Agent（v0 基线）
 *
 * 行为：
 * - 出牌：从 legal 中均匀随机选一手；canPass 为真时按配置概率选择 pass；
 * - 进贡 / 还贡：从规则给定的合法集合中等概率随机选一张。
 *
 * 随机源可注入（mulberry32 等），固定种子下决策完全可复现。
 * 该 Agent 只接收 Observation 与合法集合，不读取任何隐藏信息。
 */

import type { Rng } from '../Deck';
import type { Agent, AgentAction, Card, Combo, Observation } from './types';

export interface RandomAgentOptions {
  /** 随机数源（返回 [0, 1)）；缺省 Math.random */
  readonly rng?: Rng;
  /** canPass 为真时直接选择 pass 的概率（默认 0.25） */
  readonly passProbability?: number;
  readonly name?: string;
}

export const DEFAULT_RANDOM_PASS_PROBABILITY = 0.25;

function pickRandom<T>(items: readonly T[], rng: Rng, label: string): T {
  if (items.length === 0) throw new Error(`${label}: 可选集合为空，无法选择`);
  const index = Math.floor(rng() * items.length);
  const clamped = Math.min(items.length - 1, Math.max(0, index));
  return items[clamped];
}

export class RandomAgent implements Agent {
  readonly name: string;
  private readonly rng: Rng;
  private readonly passProbability: number;

  constructor(options: RandomAgentOptions = {}) {
    this.name = options.name ?? 'RandomAgent';
    this.rng = options.rng ?? Math.random;
    this.passProbability = options.passProbability ?? DEFAULT_RANDOM_PASS_PROBABILITY;
  }

  chooseAction(
    _observation: Observation,
    legal: readonly Combo[],
    canPass: boolean,
  ): AgentAction {
    if (legal.length === 0) {
      if (canPass) return 'pass';
      throw new Error('RandomAgent: legal 为空且不允许 pass，无法行动');
    }
    if (canPass && this.rng() < this.passProbability) return 'pass';
    return pickRandom(legal, this.rng, 'RandomAgent.chooseAction');
  }

  chooseTribute(_observation: Observation, options: readonly Card[]): Card {
    return pickRandom(options, this.rng, 'RandomAgent.chooseTribute');
  }

  chooseReturn(_observation: Observation, options: readonly Card[]): Card {
    return pickRandom(options, this.rng, 'RandomAgent.chooseReturn');
  }
}
