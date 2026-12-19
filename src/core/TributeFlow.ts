/**
 * 进贡交互流程状态机（纯逻辑，可单测）
 *
 * 把“人类需要还贡 / 双贡优先挑选 / 全 AI 自动结算”统一抽象成三阶段：
 * - return   ：人类是收贡方，需要从手牌中挑选一张合法还贡牌；
 * - priority ：人类是双贡中的进贡大牌者，需要在两位赢家的还牌中优先挑选一张；
 * - summary  ：进贡与还贡全部完成，界面展示明细并等待“开始本局”。
 *
 * 人类不可能同时是收贡方与进贡方，因此每局至多一次人类决策。
 */

import { formatCard, seatLabel } from './Deck';
import type { Seat } from './Deck';
import type { RoundResult } from './GameRound';
import {
  beginTribute,
  completeTribute,
  previewReturnCards,
  returnableCards,
} from './TributeManager';
import type {
  TributeChoiceStrategies,
  TributeChoices,
  TributeContext,
  TributeSettlement,
} from './TributeManager';
import type { Card, Level } from './types';

export type TributeFlowStage = 'return' | 'priority' | 'summary';

export interface TributeFlowInit {
  readonly previousResult: RoundResult;
  readonly hands: Record<Seat, readonly Card[]>;
  readonly level: Level;
  readonly roundNumber: number;
  readonly humanSeat: Seat;
  readonly strategy?: TributeChoiceStrategies;
}

export interface TributeFlowState {
  readonly roundNumber: number;
  readonly level: Level;
  readonly humanSeat: Seat;
  readonly context: TributeContext;
  readonly stage: TributeFlowStage;
  /** 阶段为 summary 时的最终结算结果 */
  readonly settlement: TributeSettlement | null;
  /** return：全部合法还贡牌；priority：两位赢家还出的两张牌（按 returnSeats 顺序） */
  readonly options: readonly Card[];
  /** priority：options 各自对应的还牌来源座位（头游 / 二游） */
  readonly optionSources: readonly Seat[];
  /** priority：已按默认策略确定的赢家还牌，结算时一并提交 */
  readonly aiReturns: Partial<Record<Seat, Card>>;
  /** 创建流程时注入的 AI 选择策略（确认结算时作为默认策略，保证智能还贡 / 挑牌生效） */
  readonly strategy: TributeChoiceStrategies;
  /** 当前玩家点选的牌 id */
  readonly selectedId: string | null;
}

/**
 * 进入进贡阶段：
 * - 抗贡 / 全 AI：直接完成结算进入 summary；
 * - 人类需要还贡：进入 return，options 为全部合法可还牌；
 * - 人类是双贡进贡大牌者：先按默认策略算出两位赢家的还牌，进入 priority。
 */
export function createTributeFlow(init: TributeFlowInit): TributeFlowState {
  const { humanSeat, level, roundNumber, strategy = {} } = init;
  const context = beginTribute({
    previousResult: init.previousResult,
    hands: init.hands,
    level,
  });
  const base = {
    roundNumber,
    level,
    humanSeat,
    context,
    optionSources: [] as Seat[],
    aiReturns: {} as Partial<Record<Seat, Card>>,
    strategy,
    selectedId: null,
  };

  if (context.resisted) {
    const settlement = completeTribute(context, {}, strategy);
    return { ...base, stage: 'summary', settlement, options: [] };
  }

  // 1. 人类需要还贡
  if (context.returnSeats.includes(humanSeat)) {
    const options = returnableCards(context.hands[humanSeat], level);
    return { ...base, stage: 'return', settlement: null, options };
  }

  // 2. 人类是双贡中的“进贡大牌者”→ 优先挑选
  if (context.mode === 'double' && context.bigGiver === humanSeat) {
    const aiReturns = previewReturnCards(context, strategy);
    const options: Card[] = [];
    const optionSources: Seat[] = [];
    for (const seat of context.returnSeats) {
      const card = aiReturns[seat];
      if (card) {
        options.push(card);
        optionSources.push(seat);
      }
    }
    return {
      ...base,
      stage: 'priority',
      settlement: null,
      options,
      optionSources,
      aiReturns,
    };
  }

  // 3. 其余全 AI：直接按策略结算并展示明细
  const settlement = completeTribute(context, {}, strategy);
  return { ...base, stage: 'summary', settlement, options: [] };
}

/** 点选一张候选牌（仅 return / priority 阶段生效，且必须是合法候选之一） */
export function selectTributeFlowCard(flow: TributeFlowState, cardId: string): TributeFlowState {
  if (flow.stage === 'summary') return flow;
  if (!flow.options.some((card) => card.id === cardId)) return flow;
  if (flow.selectedId === cardId) return flow;
  return { ...flow, selectedId: cardId };
}

/** 确认当前选择并完成结算，返回进入 summary 阶段的新状态（未选择时原样返回） */
export function confirmTributeFlow(
  flow: TributeFlowState,
  strategy?: TributeChoiceStrategies,
): TributeFlowState {
  if (flow.stage === 'summary' || flow.settlement) return flow;
  const selected = flow.options.find((card) => card.id === flow.selectedId);
  if (!selected) return flow;

  const choices: TributeChoices =
    flow.stage === 'return'
      ? { returnCards: { [flow.humanSeat]: selected } }
      : { returnCards: flow.aiReturns, priorityCard: selected };
  // 未显式传入策略时沿用创建流程时注入的 AI 策略（中 / 高级 AI 智能还贡与挑牌）
  const settlement = completeTribute(flow.context, choices, strategy ?? flow.strategy);
  return {
    ...flow,
    stage: 'summary',
    settlement,
    options: [],
    optionSources: [],
    selectedId: null,
  };
}

/** 人类还贡时收到的进贡牌及其进贡者（用于界面说明） */
export function incomingTributeOf(
  flow: TributeFlowState,
): { readonly from: Seat; readonly card: Card } | null {
  const exchange = flow.context.tributeExchanges.find(
    (item) => item.kind === 'tribute' && item.to === flow.humanSeat,
  );
  return exchange ? { from: exchange.from, card: exchange.card } : null;
}

/** 供界面展示的进贡 / 还贡明细行（如“西 → 北（进贡）大王”） */
export function describeExchanges(settlement: TributeSettlement): string[] {
  return settlement.exchanges.map((exchange) => {
    const action = exchange.kind === 'tribute' ? '进贡' : '还贡';
    return `${seatLabel(exchange.from)} → ${seatLabel(exchange.to)}（${action}）${formatCard(exchange.card)}`;
  });
}
