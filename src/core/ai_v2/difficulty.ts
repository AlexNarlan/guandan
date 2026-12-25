/**
 * 模块 G：难度档与拟人化（规格第 7 节）
 *
 * 三档难度（简单 / 普通 / 困难）全部落到 AIConfig（不写死魔数）：
 * | 难度 | 记牌 counting | 配合 teamCooperation | 残局搜索 useSearch(K) | 失误率 mistakeRate | 随机炸弹 randomBombProb | 思考延迟 |
 * | 简单 | false | false | false (20) | 0.15 | 0.20 | 800~1500ms |
 * | 普通 | true  | true  | false (50) | 0.05 | 0    | 500~1200ms |
 * | 困难 | true  | true  | true (100) | 0    | 0    | 500~1000ms |
 *
 * - pickWithNoise：在按启发式分数排序的前 3 个候选中按失误率随机选一个，用于拟人化；
 * - suggestedDelayMs：仅返回建议思考延迟毫秒数（不创建定时器、不睡眠阻塞；由界面层决定如何使用）。
 */

import type { Rng } from '../Deck';
import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import type { AgentAction } from './types';

/** 难度档 */
export type Difficulty = 'easy' | 'normal' | 'hard';

export const DIFFICULTIES: readonly Difficulty[] = ['easy', 'normal', 'hard'];

/** 界面展示用难度名（简单 / 普通 / 困难） */
export const DIFFICULTY_LABELS: Readonly<Record<Difficulty, string>> = Object.freeze({
  easy: '简单',
  normal: '普通',
  hard: '困难',
});

/**
 * 界面可选 AI 档位（第四档 = DanZero 纯二进制 Q 网络；第五档 = 新大师 树搜索版）：
 * - easy / normal / hard：ai_v2 启发式三档（见上表）；
 * - danzero：大师 · DanZero (神经网络)，由 DanZeroAgent 批量前向推演驱动；
 * - danzeroSearch：新大师 · DanZero (树搜索)，由 DanZeroSearchAgent 异步驱动
 *   （NN + PIMC 树搜索 + 残局 rollout 改判层；WASM SIMD 加速 + WorkerPool 多核 + 主线程内联回退）；
 * 进还贡与模型未就绪时的回退沿用困难档启发式配置。
 */
export type AiTier = Difficulty | 'danzero' | 'danzeroSearch';

/** 设置面板下拉框选项顺序：简单 → 普通 → 困难 → 大师 DanZero → 新大师 DanZero 树搜索 */
export const AI_TIER_OPTIONS: readonly AiTier[] = Object.freeze([
  'easy',
  'normal',
  'hard',
  'danzero',
  'danzeroSearch',
]);

/** 设置面板下拉框文案 */
export const AI_TIER_LABELS: Readonly<Record<AiTier, string>> = Object.freeze({
  easy: DIFFICULTY_LABELS.easy,
  normal: DIFFICULTY_LABELS.normal,
  hard: DIFFICULTY_LABELS.hard,
  danzero: '大师 · DanZero (神经网络)',
  danzeroSearch: '新大师 · DanZero (树搜索)',
});

/** 档位对应的启发式难度：DanZero 档位沿用困难档配置（回退策略 / 进还贡 / 思考节拍） */
export function heuristicDifficultyOf(tier: AiTier): Difficulty {
  return tier === 'danzero' || tier === 'danzeroSearch' ? 'hard' : tier;
}

/** 各难度档相对基础配置的覆盖项（按规格第 7 节表格） */
export const DIFFICULTY_OVERRIDES: Readonly<Record<Difficulty, Partial<AIConfig>>> = Object.freeze({
  easy: Object.freeze({
    counting: false,
    teamCooperation: false,
    useSearch: false,
    searchSamples: 20,
    mistakeRate: 0.15,
    randomBombProb: 0.2,
    thinkingDelayMinMs: 800,
    thinkingDelayMaxMs: 1500,
  }),
  normal: Object.freeze({
    counting: true,
    teamCooperation: true,
    useSearch: false,
    searchSamples: 50,
    mistakeRate: 0.05,
    randomBombProb: 0,
    thinkingDelayMinMs: 500,
    thinkingDelayMaxMs: 1200,
  }),
  hard: Object.freeze({
    counting: true,
    teamCooperation: true,
    useSearch: true,
    searchSamples: 100,
    mistakeRate: 0,
    randomBombProb: 0,
    thinkingDelayMinMs: 500,
    thinkingDelayMaxMs: 1000,
  }),
});

/**
 * 按难度档生成 AIConfig（覆盖在 base 之上；base 可传入调参后的配置，难度档字段仍按第 7 节覆盖）。
 */
export function configForDifficulty(
  difficulty: Difficulty,
  base: AIConfig = DEFAULT_AI_CONFIG,
): Readonly<AIConfig> {
  return Object.freeze({ ...base, ...DIFFICULTY_OVERRIDES[difficulty] });
}

/** 三档难度基于默认参数的完整配置（只读单例） */
export const DIFFICULTY_CONFIGS: Readonly<Record<Difficulty, Readonly<AIConfig>>> = Object.freeze({
  easy: configForDifficulty('easy'),
  normal: configForDifficulty('normal'),
  hard: configForDifficulty('hard'),
});

/** 候选打分（用于 pickWithNoise） */
export interface ScoredAction {
  readonly action: AgentAction;
  readonly score: number;
}

/**
 * 拟人化选牌（规格第 7 节）：在前 3 个候选中按失误率随机选。
 * - 候选按 score 降序（同分保持输入顺序，稳定排序）；
 * - 以概率 mistakeRate 发生“失误”：从前 3 个候选（含最优）里均匀随机选一个；
 * - 否则返回最优候选；mistakeRate ≤ 0 或只有一个候选时不消耗 rng。
 */
export function pickWithNoise(
  candidates: readonly ScoredAction[],
  mistakeRate: number,
  rng: Rng,
): AgentAction {
  if (candidates.length === 0) {
    throw new Error('pickWithNoise: 候选集合为空');
  }
  const ordered = candidates
    .map((item, index) => ({ item, index }))
    .sort((a, b) => b.item.score - a.item.score || a.index - b.index)
    .map((entry) => entry.item);
  const best = ordered[0].action;
  if (mistakeRate <= 0 || ordered.length === 1) return best;
  const roll = rng();
  if (roll >= mistakeRate) return best;
  // 失误：从前 3 个候选里排除最优，随机选一个
  // 失误：在前 3 个候选（含最优）里均匀随机选一个
  const pool = ordered.slice(0, Math.min(3, ordered.length));
  const pick = Math.min(pool.length - 1, Math.floor(rng() * pool.length));
  return pool[Math.max(0, pick)].action;
}

/**
 * 建议思考延迟（毫秒）：仅返回数值，不阻塞 AI 计算、不创建定时器；如何使用由调用方（界面层）决定。
 * 延迟区间取自对应难度档配置（thinkingDelayMinMs ~ thinkingDelayMaxMs），rng 固定种子时可复现。
 */
export function suggestedDelayMs(difficulty: Difficulty, rng: Rng): number {
  const config = DIFFICULTY_CONFIGS[difficulty];
  const min = Math.max(0, config.thinkingDelayMinMs);
  const max = Math.max(min, config.thinkingDelayMaxMs);
  const span = max - min;
  if (span <= 0) return Math.round(min);
  const value = min + rng() * span;
  return Math.min(max, Math.max(min, Math.round(value)));
}
