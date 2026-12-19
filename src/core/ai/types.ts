/**
 * AI 类型与“绝对不作弊”观测接口
 *
 * 设计要点（第 4B 阶段核心约束）：
 * 1. AIPlayerObservation 只包含公开信息 + 当前 AI 自己的手牌：
 *    - 自己手牌、当前级数、自己的座位与队友方位；
 *    - 场上所有已打出的明牌历史；
 *    - 各家剩余手牌张数（不含具体牌面）；
 *    - 当前桌面牌型与出牌人。
 *    不包含其余任何玩家的真实手牌，也不包含 GameRound 等全局牌局对象。
 * 2. 所有 AI 策略函数只接收 AIPlayerObservation（类型层面物理锁死）：
 *    策略实现内部无法访问完整牌局或其他玩家的手牌。
 */

import type { Card, EvaluatedHand, Level, PatternKind } from '../types';
import type { Seat } from '../Deck';

/** AI 难度三档：初级（新手陪练）/ 中级（老手）/ 高级（大师） */
export type AIDifficulty = 'novice' | 'medium' | 'expert';

export const AI_DIFFICULTIES: readonly AIDifficulty[] = ['novice', 'medium', 'expert'];

export const AI_DIFFICULTY_LABELS: Record<AIDifficulty, string> = {
  novice: '初级',
  medium: '中级',
  expert: '高级',
};

/**
 * 一条公开的 Pass 记录：某玩家面对桌面上的某手牌时选择不出。
 * 这是牌桌上所有人都能看到的公开信息，用于高级 AI 的负向推理采样。
 */
export interface PublicPassRecord {
  /** 选择 Pass 的玩家 */
  readonly player: Seat;
  /** 当时桌面上的最大牌型 */
  readonly faced: EvaluatedHand;
  /** 当时桌面最大牌型的出牌人 */
  readonly facedBy: Seat | null;
}

/**
 * 严格只读的 AI 观测接口（严禁作弊）。
 *
 * 所有字段均为 readonly，且只暴露合规信息；不得扩展出其他玩家手牌 /
 * 完整牌局对象 / 未公开的进还贡信息等字段。
 */
export interface AIPlayerObservation {
  /** 当前所打级数 */
  readonly level: Level;
  /** 当前 AI 自己的座位 */
  readonly self: Seat;
  /** 队友（对家）方位 */
  readonly partner: Seat;
  /** 当前 AI 自己的手牌（只读） */
  readonly hand: readonly Card[];
  /** 各家剩余手牌张数（0 表示已出完 / 已离场） */
  readonly handCounts: Readonly<Record<Seat, number>>;
  /** 场上所有已打出的明牌历史（按时间顺序） */
  readonly playedCards: readonly Card[];
  /** 公开的 Pass 历史（用于高级 AI 负向推理采样，不含任何隐藏牌面） */
  readonly passHistory: readonly PublicPassRecord[];
  /** 当前桌面最大牌型；null 表示轮到自己领出 */
  readonly lastPlay: EvaluatedHand | null;
  /** 当前桌面最大牌型的出牌人；null 表示无人出牌（轮到自己领出） */
  readonly lastMoveBy: Seat | null;
  /** 当前桌面牌之后已连续 Pass 的次数（公开信息；轮到自己领出时为 0） */
  readonly consecutivePasses: number;
}

/** AI 决策：出牌（可指定牌型解释）或 Pass */
export type AIDecision =
  | {
      readonly type: 'play';
      readonly cards: readonly Card[];
      /** 可选的牌型解释（领出时用于明确意图，避免被引擎按更强解释处理） */
      readonly kind?: PatternKind;
    }
  | { readonly type: 'pass' };

/** 所有 AI 策略的统一签名：只能接收严格只读观测 */
export type AIStrategy = (observation: AIPlayerObservation) => AIDecision;
