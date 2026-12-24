/// <reference types="node" />
/**
 * E5 专用：oracle 世界搜索 Agent（基准侧；读取真实手牌只在基准侧，D2 允许）。
 *
 * 用「真实三家暗牌」构造唯一的 PIMC 世界（没有采样误差），再走正常 decideSearch：
 * - 若搜索在 oracle 世界里仍赢不了 → 问题在叶子/回传/Q 偏置；
 * - 若 oracle 赢、采样世界不赢 → 问题在 belief/PIMC；
 * - 若两者都赢 → 主要是预算问题。
 *
 * 实现：观察里 playHistory 含全部已出牌（combo.cards），用「初始发牌 − 已出牌」还原各家当前手牌。
 * 只供基准脚本使用，不进入生产路径。
 */

import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { Belief } from '../../src/core/ai_v2/belief';
import type { HiddenHands } from '../../src/core/ai_v2/belief';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { decideSearch } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroDepthTier,
  DanZeroSearchParameters,
  DanZeroSearchResult,
  DanZeroTriggerMode,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import type {
  Agent,
  AgentAction,
  Card,
  Combo,
  Observation,
  Seat,
} from '../../src/core/ai_v2/types';

/** 引擎绝对座位顺序（与 ai_v2/seats 的 ENGINE_SEAT_ORDER 一致；base='north' 时相对座位即此顺序下标） */
const ABS_ORDER = ['north', 'east', 'south', 'west'] as const;
type AbsSeat = (typeof ABS_ORDER)[number];

export interface OracleSearchAgentOptions {
  readonly model: DanZeroModel;
  readonly config: AIConfig;
  readonly tier: DanZeroDepthTier;
  readonly triggerMode: DanZeroTriggerMode;
  readonly params?: DanZeroSearchParameters;
  readonly useMinusOneForPassOnly?: boolean;
  /** 本 Agent 服务的基础相对座位（base='north' 时 0..3 即 north/east/south/west） */
  readonly seat: Seat;
  /** 初始发牌（真实手牌） */
  readonly dealHands: Readonly<Record<AbsSeat, readonly Card[]>>;
  readonly name?: string;
}

export class OracleSearchAgent implements Agent {
  readonly name: string;
  private readonly opts: OracleSearchAgentOptions;
  private readonly fallback: HeuristicAgent;
  // decideSearch 在提供 worlds 时不会使用 belief（仅需满足签名）；空 Belief 即可
  private readonly unusedBelief: Belief;
  private lastResult: DanZeroSearchResult | null = null;

  constructor(options: OracleSearchAgentOptions) {
    this.opts = options;
    this.name = options.name ?? `oracle-${options.seat}`;
    this.fallback = new HeuristicAgent({
      config: options.config,
      name: `${this.name}-tribute`,
    });
    this.unusedBelief = new Belief(options.config);
  }

  get lastDecision(): DanZeroSearchResult | null {
    return this.lastResult;
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    if (legal.length === 0) {
      if (canPass) return 'pass';
      throw new Error('OracleSearchAgent: legal 为空且不允许 pass');
    }
    const absIndex = this.opts.seat; // base='north' → 相对座位下标 == 绝对座位下标
    const played = new Set<string>();
    for (const record of observation.playHistory) {
      if (record.combo === null) continue;
      for (const card of record.combo.cards) played.add(card.id);
    }
    const remainingOf = (index: number): Card[] => {
      if (index === absIndex) return [...observation.hand];
      return this.opts.dealHands[ABS_ORDER[index]].filter((card) => !played.has(card.id));
    };
    const hidden: HiddenHands = {
      1: remainingOf((absIndex + 1) % 4),
      2: remainingOf((absIndex + 2) % 4),
      3: remainingOf((absIndex + 3) % 4),
    };
    const result = decideSearch(
      observation,
      this.unusedBelief,
      this.opts.model,
      this.opts.tier,
      this.opts.triggerMode,
      {
        params: this.opts.params,
        useMinusOneForPassOnly: this.opts.useMinusOneForPassOnly,
        worlds: [hidden],
      },
    );
    this.lastResult = result;
    return result.action;
  }

  chooseTribute(observation: Observation, options: readonly Card[]): Card {
    return this.fallback.chooseTribute(observation, options);
  }

  chooseReturn(observation: Observation, options: readonly Card[]): Card {
    return this.fallback.chooseReturn(observation, options);
  }
}
