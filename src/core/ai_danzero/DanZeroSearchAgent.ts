/**
 * DanZeroSearchAgent：把「合体搜索引擎」（DanZero 神经网络 + 树搜索）接入 ai_v2 的 Agent 接口。
 *
 * 与 DanZeroAgent（纯单步 Q 网络，约 10ms 直觉）的分工：
 * - DanZeroAgent：一次批量前向取 Q 值 argmax，快但没有任何前瞻与队友协同；
 * - 本 Agent：每步先维护增量 Belief（只读 Observation），再走 DanZeroSearchEngine.decideSearch：
 *   H0/H1 短路 → 战术触发判定 → 10ms 单步直觉 或 跑满搜索树（PIMC 采样世界 + Team-aware minimax，
 *   叶子用 DanZero 神经估值，终局用放大的真实升级分）。
 *
 * 进贡 / 还贡复用 ai_v2 启发式（与 DanZeroAgent 完全一致），保证与纯 DanZero 对照时只有出牌决策不同。
 * 预算由引擎档位参数钳制（speed 12ms / balanced 28ms / deep 46ms），同步调用永不阻塞对局驱动。
 *
 * 说明：Belief.update 为增量语义，同一 Agent 实例只应服务同一局、同一座位；
 * 跨局复用请调用 reset() 或在每局新建实例（harness 的常规用法就是每局新建）。
 */

import { DEFAULT_AI_CONFIG } from '../ai_v2/config';
import type { AIConfig } from '../ai_v2/config';
import { Belief } from '../ai_v2/belief';
import { HeuristicAgent } from '../ai_v2/decision';
import type { Agent, AgentAction, Card, Combo, Observation } from '../ai_v2/types';
import { DanZeroModel } from './DanZeroModel';
import { decideSearch, decideSearchWithPool, isRolloutWindow, searchParametersForTier } from './DanZeroSearchEngine';
import type {
  DanZeroDepthTier,
  DanZeroSearchOptions,
  DanZeroSearchParameters,
  DanZeroSearchResult,
  DanZeroTriggerMode,
} from './DanZeroSearchEngine';
import type { WorkerPool } from '../../workers/WorkerPool';
import { matchEquityStateOf, swingFactor } from './MatchEquity';
import type { MatchEquityState, MatchEquityTable } from './MatchEquity';
import type { DanZeroMatchEquityContext } from './DanZeroSearchEngine';

export interface DanZeroSearchAgentOptions {
  /** 已加载的 DanZero 模型（训练权重） */
  readonly model: DanZeroModel;
  readonly name?: string;
  /** 进还贡与回退所用 ai_v2 配置（缺省 DEFAULT_AI_CONFIG） */
  readonly config?: AIConfig;
  /** 深度档位（缺省 balanced，与测速面板默认一致） */
  readonly tier?: DanZeroDepthTier;
  /** 触发模式（缺省 tactical 战术触发） */
  readonly triggerMode?: DanZeroTriggerMode;
  /** 显式覆盖搜索参数（缺省按档位取默认） */
  readonly params?: DanZeroSearchParameters;
  /** 时钟注入（测试 / 基准可注入确定性时钟） */
  readonly now?: () => number;
  /**
   * 编码口径（按次覆盖 DanZeroEncoder 全局开关）：
   * true = 哨兵口径（恰好 1 次 PASS → 全 -1）；false = 满血口径（只 PASS 过 → 全 0）；
   * 缺省 undefined = 跟随全局开关（当前默认 true = 哨兵）。
   */
  readonly useMinusOneForPassOnly?: boolean;
  /** 仅基准/消融用（E4）：强制走单步直觉、不触发树搜索（= 旧大师 + H6/H7 臂）；默认 false */
  readonly forceQuick?: boolean;
  /**
   * Phase 6.5：多核调度池（可选）。提供时 `chooseActionAsync` 走 `decideSearchWithPool`
   * （K 世界经 WorkerPool 跨核分发）；同步 `chooseAction` 始终单线程（保留作回退）。
   */
  readonly pool?: WorkerPool | null;
  /**
   * Phase 7 权益化（可选）：提供时 rollout 改判层的终局收益 = 「打完这局后的整场胜率」
   * （按观察者 teamLevels / active level 自动推导 MatchEquity 状态查表）；
   * 不提供时保持 ±1/2/3 净升级分口径（单局基准默认）。
   */
  readonly matchEquityTable?: MatchEquityTable | null;
  /**
   * Phase 7+ 按局面分配算力（opt-in，默认关）：true 或配置对象。
   * 仅在「挂了 matchEquityTable + 处于 rollout 改判窗口」时，按
   * `swing(state)/swing(2:2)` 缩放 samples / rolloutWorlds / rolloutMinWorlds / rolloutBudgetMs
   * （K:K / A:K ≈2.39×，A:A ≈3.20× 受 maxFactor 封顶，默认 2.5）。
   */
  readonly adaptiveCompute?: boolean | AdaptiveComputeOptions;
}

/** 按局面分配算力的可选项 */
export interface AdaptiveComputeOptions {
  /** 缩放上限（默认 2.5；≥1） */
  readonly maxFactor?: number;
  /** 参考状态（默认开局 2:2、打我方的级牌，swing≈0.053） */
  readonly referenceState?: MatchEquityState;
  /** samples 上限（默认 64） */
  readonly maxSamples?: number;
  /** rolloutWorlds / rolloutMinWorlds 上限（默认 48） */
  readonly maxRolloutWorlds?: number;
  /** rolloutBudgetMs 上限（默认 3600） */
  readonly maxRolloutBudgetMs?: number;
}

/** chooseActionAsync 的可选覆盖 */
export interface DanZeroSearchAsyncOptions {
  /** 本步全局截止（绝对时间戳 epoch ms；缺省 Date.now() + params.budgetMs） */
  readonly deadline?: number;
  /** 本步预算（毫秒；缺省 params.budgetMs，仅用于推导 deadline） */
  readonly budgetMs?: number;
}

export class DanZeroSearchAgent implements Agent {
  readonly name: string;
  private readonly model: DanZeroModel;
  private readonly config: AIConfig;
  private readonly fallback: HeuristicAgent;
  private readonly tier: DanZeroDepthTier;
  private readonly triggerMode: DanZeroTriggerMode;
  private readonly params: DanZeroSearchParameters | undefined;
  private readonly now: (() => number) | undefined;
  private readonly useMinusOneForPassOnly: boolean | undefined;
  private readonly forceQuick: boolean;
  private pool: WorkerPool | null;
  private matchEquityTable: MatchEquityTable | null;
  private adaptiveCompute: AdaptiveComputeOptions | null;
  private belief: Belief;
  private lastResult: DanZeroSearchResult | null = null;

  constructor(options: DanZeroSearchAgentOptions) {
    this.name = options.name ?? 'DanZeroSearchAgent';
    this.model = options.model;
    this.config = options.config ?? DEFAULT_AI_CONFIG;
    this.tier = options.tier ?? 'balanced';
    this.triggerMode = options.triggerMode ?? 'tactical';
    this.params = options.params;
    this.now = options.now;
    this.useMinusOneForPassOnly = options.useMinusOneForPassOnly;
    this.forceQuick = options.forceQuick === true;
    this.pool = options.pool ?? null;
    this.matchEquityTable = options.matchEquityTable ?? null;
    this.adaptiveCompute =
      options.adaptiveCompute === true
        ? {}
        : options.adaptiveCompute === undefined || options.adaptiveCompute === false
          ? null
          : options.adaptiveCompute;
    this.fallback = new HeuristicAgent({
      config: this.config,
      name: `${this.name}-tribute`,
    });
    this.belief = new Belief(this.config);
  }

  /** 最近一次 chooseAction 的引擎结果（模式 / 耗时 / 统计；未决策过为 null），供测速面板与基准脚本读取 */
  get lastDecision(): DanZeroSearchResult | null {
    return this.lastResult;
  }

  /** 清空记牌状态（跨局复用同一实例时调用；新局首手前） */
  reset(): void {
    this.belief = new Belief(this.config);
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    if (legal.length === 0) {
      if (canPass) return 'pass';
      throw new Error('DanZeroSearchAgent: legal 为空且不允许 pass，无法行动');
    }
    // Belief 只吃公开信息 + 自己的手牌（Observation），增量更新出牌 / PASS / 进还贡
    this.belief.update(observation);
    const matchEquity = this.matchEquityOf(observation);
    const baseParams =
      this.params ??
      (this.adaptiveCompute !== null && this.matchEquityTable !== null
        ? searchParametersForTier(this.tier)
        : undefined);
    const params =
      baseParams === undefined
        ? undefined
        : (this.effectiveParamsFor(observation, baseParams) ?? baseParams);
    const options: DanZeroSearchOptions = {
      params,
      now: this.now,
      useMinusOneForPassOnly: this.useMinusOneForPassOnly,
      forceQuick: this.forceQuick,
      ...(matchEquity !== undefined ? { matchEquity } : {}),
    };
    const result = decideSearch(
      observation,
      this.belief,
      this.model,
      this.tier,
      this.triggerMode,
      options,
    );
    this.lastResult = result;
    return result.action;
  }

  /** 运行时挂载 / 卸载多核池（Phase 6.5；null = 不跨核，async 路径走主线程内联） */
  setPool(pool: WorkerPool | null): void {
    this.pool = pool;
  }

  /** 运行时挂载 / 卸载整场权益表（Phase 7 权益化；null = 回到 ±升级分口径） */
  setMatchEquityTable(table: MatchEquityTable | null): void {
    this.matchEquityTable = table;
  }

  /** 由观察推导本步的整场权益上下文（无表或无 teamLevels 时 undefined） */
  private matchEquityOf(observation: Observation): DanZeroMatchEquityContext | undefined {
    const table = this.matchEquityTable;
    if (table === null) return undefined;
    const state = matchEquityStateOf(observation);
    if (state === null) return undefined;
    return { table, state };
  }

  /**
   * 本步实际使用的搜索参数（按局面分配算力，opt-in）：
   * 仅当 adaptiveCompute 开启 + 挂了 matchEquityTable + 当前处于 rollout 改判窗口时，
   * 按 `swing(state)/swing(2:2)` 缩放 samples / rolloutWorlds / rolloutMinWorlds / rolloutBudgetMs；
   * 其余情况原样返回（非窗口的 minimax 路径不缩放，保持世界数/耗时结构不变）。
   */
  effectiveParamsFor(
    observation: Observation,
    base?: DanZeroSearchParameters,
  ): DanZeroSearchParameters | undefined {
    const params = base ?? this.params;
    if (params === undefined) return undefined;
    const adaptive = this.adaptiveCompute;
    const table = this.matchEquityTable;
    if (adaptive === null || table === null) return params;
    if (!isRolloutWindow(observation, params)) return params;
    const state = matchEquityStateOf(observation);
    if (state === null) return params;
    const factor = swingFactor(table, state, adaptive);
    if (!(factor > 1.01)) return params;
    const cap = (value: number, limit: number): number =>
      Math.min(limit, Math.max(1, Math.round(value * factor)));
    const maxWorlds = adaptive.maxRolloutWorlds ?? 48;
    return {
      ...params,
      samples: cap(params.samples, adaptive.maxSamples ?? 64),
      ...(params.rolloutWorlds !== undefined
        ? { rolloutWorlds: cap(params.rolloutWorlds, maxWorlds) }
        : {}),
      ...(params.rolloutMinWorlds !== undefined
        ? { rolloutMinWorlds: cap(params.rolloutMinWorlds, maxWorlds) }
        : {}),
      ...(params.rolloutBudgetMs !== undefined
        ? { rolloutBudgetMs: cap(params.rolloutBudgetMs, adaptive.maxRolloutBudgetMs ?? 3600) }
        : {}),
    };
  }

  /**
   * 异步决策（Phase 6.5）：与 `chooseAction` 同一套决策逻辑（同一 Belief / 参数 / 编码口径），
   * 但 K 世界评估经 `WorkerPool` 跨核分发（`decideSearchWithPool`），并带**全局截止**：
   * deadline（绝对时间戳）在进入时确定一次，所有分块共用 → 多核不会把单步搜索量放大 N 倍，
   * 主线程仅做轻量汇总，不随世界数阻塞（页面永不假死）。
   *
   * - 无 pool / 不支持 Worker 时：`WorkerPool` 自动降级主线程内联（仍有 await 让出事件循环）；
   * - 同步 `chooseAction` 保留作回退（行为与历史逐位一致）。
   */
  async chooseActionAsync(
    observation: Observation,
    legal: readonly Combo[],
    canPass: boolean,
    options: DanZeroSearchAsyncOptions = {},
  ): Promise<AgentAction> {
    if (legal.length === 0) {
      if (canPass) return 'pass';
      throw new Error('DanZeroSearchAgent: legal 为空且不允许 pass，无法行动');
    }
    this.belief.update(observation);
    const baseParams = this.params ?? searchParametersForTier(this.tier);
    const params = this.effectiveParamsFor(observation, baseParams) ?? baseParams;
    // Phase 7：残局 rollout 窗口内用 rolloutBudgetMs 作为本步预算（否则用档位 budgetMs）
    const budgetMs =
      options.budgetMs ??
      (isRolloutWindow(observation, params)
        ? (params.rolloutBudgetMs ?? params.budgetMs)
        : params.budgetMs);
    const deadline = options.deadline ?? Date.now() + Math.max(0, budgetMs);
    const matchEquity = this.matchEquityOf(observation);
    const searchOptions: DanZeroSearchOptions = {
      params,
      now: this.now,
      useMinusOneForPassOnly: this.useMinusOneForPassOnly,
      forceQuick: this.forceQuick,
      deadline,
      ...(matchEquity !== undefined ? { matchEquity } : {}),
    };
    const result = await decideSearchWithPool(
      observation,
      this.belief,
      this.model,
      this.tier,
      this.triggerMode,
      this.pool,
      searchOptions,
    );
    this.lastResult = result;
    return result.action;
  }

  /** 进贡：复用 ai_v2 智能选贡（与 DanZeroAgent 一致） */
  chooseTribute(observation: Observation, options: readonly Card[]): Card {
    return this.fallback.chooseTribute(observation, options);
  }

  /** 还贡：复用 ai_v2 智能还贡（与 DanZeroAgent 一致） */
  chooseReturn(observation: Observation, options: readonly Card[]): Card {
    return this.fallback.chooseReturn(observation, options);
  }
}
