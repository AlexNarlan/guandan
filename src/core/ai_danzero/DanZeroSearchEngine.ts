/**
 * DanZeroSearchEngine：DanZero 神经网络引导的树搜索完全体
 *
 * 组合 DanZeroModel / DanZeroEncoder / belief / simulator：
 * - 常识底线：H0（唯一合法动作直出）、H1（一手走完必出完）优先短路；H6（不炸队友）、
 *   H7（领出禁炸，收尾除外）作为团队安全底线作用于单步直觉与根候选（与 ai_v2 H6/H7 同源）；
 * - 节点动作剪枝：每层用 DanZeroModel.predictBatchWithSharedState 对全部合法动作打分，
 *   只取 Q 值最高的前 M 个优质分支推演（Top-M，取代手工启发式排序）；
 * - 神经叶子估值：推演至深度限制时彻底废除手工 HandScore，把叶子局面编码喂给 DanZero
 *   求出 V(残局) = max_a Q(残局, a)，以「双方队伍残局 Q 值差」为叶子分（我队动作者取 +Q，
 *   敌方动作者取 −Q，零和折算）；终局节点以大幅放大的团队真实升级分主导。
 * - 三级深度/广度配置：极速 K=12/深 D=2/Top3；平衡 K=24/D=3/Top3；深算 K=36/D=4/Top3 + 残局自动加深至终局。
 * - 两种触发模式：战术触发（默认，仅关键回合）/ 每步必搜（强制跑满并记录耗时）。
 * - 每个世界 PIMC 采样（belief.sampleHiddenHands）多世界汇总取平均；跨核并行由 WorkerPool
 *   承担（本引擎负责单线程一致的树推演，可被主线程或 Worker 直接调用）。
 *
 * 设计约束与 ai_v2/search 一致：只依赖 Observation / Belief / GameSimulator，
 * 绝不访问对局驱动里的真实状态；合法动作来自引擎 legalCombos，转移交给 GameRound。
 */

import { mulberry32 } from '../Deck';
import type { Rng } from '../Deck';
import { isBombClass, legalCombos } from '../ai_v2/adapter';
import { isOpponentSeat } from '../ai_v2/seats';
import { GameSimulator } from '../ai_v2/simulator';
import type { Belief, HiddenHands } from '../ai_v2/belief';
import type {
  AgentAction,
  Combo,
  Observation,
  PlayRecord,
  Seat,
  TeamId,
} from '../ai_v2/types';
import { DanZeroModel } from './DanZeroModel';
import type { MatchEquityState, MatchEquityTable } from './MatchEquity';
import { encodeAction, encodeState } from './DanZeroEncoder';
import type { DanZeroEncodeOptions } from './DanZeroEncoder';
import type { WorkerPool } from '../../workers/WorkerPool';

// ---------------------------------------------------------------------------
// 深度 / 广度档位
// ---------------------------------------------------------------------------

/** 深度档位：极速 / 平衡 / 深算 */
export type DanZeroDepthTier = 'speed' | 'balanced' | 'deep';

/** 触发模式：战术触发（默认） / 每步必搜 */
export type DanZeroTriggerMode = 'tactical' | 'always';

/** 面板可选的深度档位（稳定顺序） */
export const DANZERO_DEPTH_TIERS: readonly DanZeroDepthTier[] = Object.freeze([
  'speed',
  'balanced',
  'deep',
]);

/** 面板可选的触发模式（稳定顺序） */
export const DANZERO_TRIGGER_MODES: readonly DanZeroTriggerMode[] = Object.freeze([
  'tactical',
  'always',
]);

/** 档位中文标签 */
export const DANZERO_DEPTH_TIER_LABELS: Readonly<Record<DanZeroDepthTier, string>> =
  Object.freeze({ speed: '极速', balanced: '平衡', deep: '深算' });

export const DANZERO_TRIGGER_MODE_LABELS: Readonly<Record<DanZeroTriggerMode, string>> =
  Object.freeze({ tactical: '战术触发', always: '每步必搜' });

/** 解析后的数值参数（由档位派生）。 */
export interface DanZeroSearchParameters {
  /** PIMC 采样世界数 K */
  readonly samples: number;
  /** 基准搜索深度 D（残局加深时被 MAX_SAFE_INTEGER 覆盖） */
  readonly depth: number;
  /** 每节点保留的 NN Top-M 分支 */
  readonly topM: number;
  /** 进入残局是否自动加深推演至终局（深算档） */
  readonly endgame: boolean;
  readonly endgameTotalCards: number;
  readonly endgameMinSeatCards: number;
  readonly endgameFatalThreshold: number;
  /** 节点上限（防止残局加深无限展开） */
  readonly nodeBudget: number;
  /** 墙钟预算（毫秒），保证页面永不假死 */
  readonly budgetMs: number;
  readonly baseSeed: number;
  readonly terminalUpgradeWeight: number;
  readonly tacticalQCloseMargin: number;
  /**
   * Phase 6.5：NN 行数预算（Σ(状态×动作) 行数 = 每次批量前向的候选动作数之和）。
   * 行预算**按世界均分**（每世界上限 = floor(rowBudget / 世界数)）→ 与分块方式无关，
   * 固定行预算下 1/2/4 核逐位一致（区别于 nodeBudget / budgetMs 的按块计量）。
   * undefined / ≤0 = 不启用（仅用 nodeBudget + budgetMs）。
   */
  readonly rowBudget?: number;
  /**
   * Phase 7：rollout 改判层（层 2）——触发窗口：四家总余牌 ≤ 该值。
   * undefined / ≤0 = 关闭（走旧 minimax 路径）。v2 触发限制：只按总余牌，不用根节点 A 数。
   */
  readonly rolloutTotalCards?: number;
  /** rollout 层采样世界数（上限；不足 minWorlds 时本层不启用） */
  readonly rolloutWorlds?: number;
  /** 参与 rollout 重排的 Top 根候选数（含 NN top1） */
  readonly rolloutCandidates?: number;
  /** 提交门槛：完整世界数 ≥ 该值（只提交完整世界） */
  readonly rolloutMinWorlds?: number;
  /** 提交门槛：mean(diff) > margin × SE(diff) */
  readonly rolloutMarginSE?: number;
  /** 单条 rollout 动作上限（防死循环） */
  readonly rolloutMaxActions?: number;
  /** rollout 层预算（毫秒；仅当未显式给 options.deadline 时生效） */
  readonly rolloutBudgetMs?: number;
}

/**
 * 极速 / 平衡 / 深算 三档默认数值。
 *
 * Phase 6.5 起每档带默认 `rowBudget`（NN 行数预算，按世界均分 → 跨核确定）：
 * 标定依据：E 系列 `nodeBudget=11`（等效现网 28ms）实测 **64.8 行/次 full 决策**（12 局 241 次 full，
 * 15,610 行）→ balanced 取 64；speed/deep 按 12ms/46ms 档位等比取 32/128。
 * 需要复现 E 系列「只按 nodeBudget + budgetMs」的确定性预算时，请显式传 `rowBudget: undefined`。
 */
export function searchParametersForTier(tier: DanZeroDepthTier): DanZeroSearchParameters {
  switch (tier) {
    case 'speed':
      return {
        samples: 12,
        depth: 2,
        topM: 3,
        endgame: false,
        endgameTotalCards: 20,
        endgameMinSeatCards: 5,
        endgameFatalThreshold: 6,
        nodeBudget: 2400,
        budgetMs: 12,
        baseSeed: 20261223,
        terminalUpgradeWeight: 100,
        tacticalQCloseMargin: 0.02,
        rowBudget: 32,
      };
    case 'balanced':
      return {
        samples: 24,
        depth: 3,
        topM: 3,
        endgame: false,
        endgameTotalCards: 20,
        endgameMinSeatCards: 5,
        endgameFatalThreshold: 6,
        nodeBudget: 4800,
        budgetMs: 28,
        baseSeed: 20261223,
        terminalUpgradeWeight: 100,
        tacticalQCloseMargin: 0.02,
        rowBudget: 64,
        // Phase 7 rollout 改判层（层 2）：用真实升级分重排 Top 根候选。
        // 历史扫描（2000 局 C7 vs B，WASM）：窗口 20/预算 700 +0.098 [0.078,0.117]；
        // 窗口 20/Top4/1000 +0.099 [0.079,0.118]（≈无收益）；窗口 30/预算 1200 +0.175 [0.144,0.206]（胜率 51.3%）；
        // 2026-12-26 对照：窗口 30→40 对旧大师无收益（配对差 -0.25~-1.0pp，CI 跨 0）且耗时约 2×；
        // 默认保持窗口 30 / fatal 6（fatal 5→6 虽未测出收益，但覆盖钢板/三连对 6 张一手出完，作为稳健下限保留）。
        rolloutTotalCards: 30,
        rolloutWorlds: 16,
        rolloutCandidates: 3,
        rolloutMinWorlds: 16,
        rolloutMarginSE: 1.5,
        rolloutMaxActions: 200,
        rolloutBudgetMs: 1200,
      };
    case 'deep':
      return {
        samples: 36,
        depth: 4,
        topM: 3,
        endgame: true,
        endgameTotalCards: 20,
        endgameMinSeatCards: 5,
        endgameFatalThreshold: 6,
        nodeBudget: 7200,
        budgetMs: 46,
        baseSeed: 20261223,
        terminalUpgradeWeight: 100,
        tacticalQCloseMargin: 0.02,
        rowBudget: 128,
        // Phase 7 rollout 改判层（深算档 = 已验收的窗口 40 配置；2000 局净分 +0.222 [0.180,0.263]，wasm p95 1103ms）
        rolloutTotalCards: 40,
        rolloutWorlds: 16,
        rolloutCandidates: 3,
        rolloutMinWorlds: 16,
        rolloutMarginSE: 1.5,
        rolloutMaxActions: 250,
        rolloutBudgetMs: 1800,
      };
  }
}

// ---------------------------------------------------------------------------
// 结果类型
// ---------------------------------------------------------------------------

/** 决策模式：shortcut=H0/H1 短路；quick=战术触发未命中（单步直觉）；full=跑满搜索树 */
export type DanZeroDecisionMode = 'shortcut' | 'quick' | 'full';

/** 耗时切片（毫秒） */
export interface DanZeroDecisionTiming {
  /** 动作枚举（legalActions 计算） */
  readonly actionEnumMs: number;
  /** 特征编码（encodeState + encodeAction） */
  readonly encodeMs: number;
  /** 神经网络前向（predictBatchWithSharedState） */
  readonly nnMs: number;
  /** 树搜索递归与汇总（总耗时 − 前三者，展示用） */
  readonly treeMs: number;
  /** 总耗时 */
  readonly totalMs: number;
}

/** Q 值统计（E2 插桩：min/max/mean 可跨块合并；count=0 时 min/max 为 NaN） */
export interface QStats {
  readonly count: number;
  readonly min: number;
  readonly max: number;
  readonly sum: number;
}

export function emptyQStats(): QStats {
  return { count: 0, min: Number.NaN, max: Number.NaN, sum: 0 };
}

export function qStatsOf(values: Float32Array | readonly number[]): QStats {
  let count = 0;
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    count += 1;
    sum += value;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  if (count === 0) return emptyQStats();
  return { count, min, max, sum };
}

export function mergeQStats(...parts: readonly (QStats | undefined)[]): QStats {
  let count = 0;
  let sum = 0;
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const part of parts) {
    if (!part || part.count === 0) continue;
    count += part.count;
    sum += part.sum;
    if (part.min < min) min = part.min;
    if (part.max > max) max = part.max;
  }
  if (count === 0) return emptyQStats();
  return { count, min, max, sum };
}

/** Phase 7：rollout 改判层统计（仅当 rollout 层实际执行时给出） */
export interface DanZeroRolloutStats {
  /** 完整完成（所有候选都在同一批世界跑完终局）的世界数 */
  readonly worlds: number;
  /** 参与重排的根候选数（index 0 = NN top1） */
  readonly candidates: number;
  /** 最终提交的候选下标（0 = 不改判，保持 NN top1） */
  readonly chosenIndex: number;
  /** 提交候选 − NN top1 的配对均值（真实升级分 ±1/2/3）；未改判为 0 */
  readonly meanDiff: number;
  /** 配对差的标准误（n<2 时记 0） */
  readonly stdErr: number;
  /** 各候选 rollout 均值（未完成候选记 0） */
  readonly meanScores: readonly number[];
  /** 是否满足提交门槛并改判 */
  readonly committed: boolean;
  /** 本层耗时（ms） */
  readonly rolloutMs: number;
}

/** 统计 */
export interface DanZeroSearchStats {
  /** 单手推演探索的节点总数（树递归入子树次数） */
  readonly exploredNodes: number;
  /** Phase 6.5：NN 行数（含根剪枝与单步直觉、rollout 层） */
  readonly rowsUsed?: number;
  /** Phase 7：rollout 改判层统计（仅当 rollout 层实际执行时给出） */
  readonly rollout?: DanZeroRolloutStats;
  /** 采样世界数（成功评估采样数，≤ samples） */
  readonly sampledWorlds: number;
  /** 根候选数（NN 排序后的动作数） */
  readonly rootCandidates: number;
  // ---- E2 插桩（仅观测，不参与决策；shortcut 下除 chosenKey 外可为空）----
  /** 各根候选完成的“世界”数（与根候选对齐） */
  readonly candidateCounts?: readonly number[];
  /** 各根候选「在多少个世界里至少走到过一次终局」 */
  readonly candidateTerminalWorlds?: readonly number[];
  /** 终局返回（叶子/终局命中）总次数 */
  readonly terminalLeaves?: number;
  /** 搜索到达的最大步数（ply，根候选之后计） */
  readonly maxPly?: number;
  /** 本次决策所有 NN 批量前向的 Q 统计（含根剪枝 / 节点剪枝 / 叶子） */
  readonly qStats?: QStats;
  /** 叶子估值按行动方分组（mine=我方动作者 / opp=敌方动作者），记录叶子 max Q（原值，未翻号） */
  readonly leafQBySide?: { readonly mine: QStats; readonly opp: QStats };
  /** 根候选里 NN Q 最高者的稳定 key；null 表示不可用 */
  readonly nnTop1Key?: string | null;
  /** 根候选里 NN Q 最高者对应的动作对象（供基准侧改判裁判分叉用） */
  readonly nnTop1Action?: Combo | 'pass' | null;
  /** 实际选中动作的稳定 key */
  readonly chosenKey?: string | null;
  /** 是否改判（选中动作 ≠ NN top1）；仅在可判定时为 boolean */
  readonly changedFromNnTop1?: boolean;
}

/** 动作的稳定 key（用于「改判」比较与探针记录；同引擎内一致） */
export function stableActionKey(action: Combo | 'pass'): string {
  if (action === 'pass') return 'pass';
  return `${action.type}:${action.key}:${action.cards
    .map((card) => card.id)
    .sort()
    .join(',')}`;
}

/** 搜索决策完整结果 */
export interface DanZeroSearchResult {
  readonly action: AgentAction;
  readonly reason: string;
  readonly mode: DanZeroDecisionMode;
  readonly triggerMode: DanZeroTriggerMode;
  readonly depthTier: DanZeroDepthTier;
  readonly timing: DanZeroDecisionTiming;
  readonly stats: DanZeroSearchStats;
  /** full 模式下列出根候选对应汇总均值（与根候选数对齐） */
  readonly candidateMeanScores?: readonly number[];
}

/**
 * Phase 7 权益化：rollout 终局收益改用「打完这局后的整场胜率」（`MatchEquityTable` 查表）。
 * 仅在 rollout 改判层生效（minimax 路径不使用）；未提供时保持 ±1/2/3 净升级分口径（向后兼容）。
 */
export interface DanZeroMatchEquityContext {
  /** 权益表（实现 `afterRound` 即可；`value` 可省略，测试可用桩表） */
  readonly table: Pick<MatchEquityTable, 'afterRound'> & Partial<Pick<MatchEquityTable, 'value'>>;
  /** 本局视角状态：我方级数 / 对方级数 / 是否打我方的级牌（相对决策者） */
  readonly state: MatchEquityState;
}

export interface DanZeroSearchOptions {
  /** 时钟（缺省 performance.now，可注入便于测试） */
  readonly now?: () => number;
  /** 显式覆盖参数（缺省按档位取默认） */
  readonly params?: DanZeroSearchParameters;
  /** 采样随机源（缺省由 Observation 指纹 + baseSeed 派生，可注入复现） */
  readonly rng?: Rng;
  /**
   * 按次覆盖 DanZeroEncoder 的「只 PASS 过」哨兵口径（缺省读取全局开关）：
   * - true：恰好 1 次 PASS → 全 -1（原始 DanZero 哨兵口径）；
   * - false：只 PASS 过 → 全 0（满血口径）。
   * 单步直觉、根候选剪枝、树内节点与叶子估值统一使用该口径，保证搜索内部特征一致。
   */
  readonly useMinusOneForPassOnly?: boolean;
  /**
   * 仅供测试（E1 正确性护栏）：关闭 alpha-beta 剪枝，使 minimax 退化为纯 minimax，
   * 用于校验「带剪枝 ≡ 不带剪枝」的结果一致性。默认 false，生产路径不使用。
   */
  readonly disableAlphaBeta?: boolean;
  /**
   * 仅基准/消融用（E4）：强制走「单步直觉」路径（不触发树搜索），但保留 H6/H7 与编码口径，
   * 即「旧大师 + H 规则」的等价臂。默认 false。
   */
  readonly forceQuick?: boolean;
  /**
   * 仅基准/诊断用（E5）：直接指定采样世界（提供且非空时跳过 belief.sampleHiddenHands；
   * 例如 oracle 用真实三家暗牌的单世界，或固定世界列表做确定性对比）。默认 undefined = 正常采样。
   */
  readonly worlds?: readonly HiddenHands[];
  /**
   * Phase 6.5：全局截止时间（**绝对时间戳**，epoch ms / `Date.now()` 口径）。
   * 提供时所有分块共用这一截止（不再每块 `now() + budgetMs`，避免多核把总搜索量放大 N 倍）；
   * 引擎内部按 `now() + max(0, deadline − wallNow())` 换算为本地单调时钟截止。
   */
  readonly deadline?: number;
  /** 全局截止换算用墙钟（epoch ms；缺省 `Date.now`，测试可注入） */
  readonly wallNow?: () => number;
  /**
   * 内部（Phase 6.5）：行预算均分用的「世界总数」。多核分块时由主线程 / WorkerPool 设置为
   * 本次决策的总世界数（每块仍按 floor(rowBudget / 世界总数) 截断 → 与分块无关）；
   * 缺省 = 本次 evaluateSearchChunk 传入的世界数。
   */
  readonly rowBudgetWorlds?: number;
  /**
   * Phase 7 权益化（可选的 rollout 终局收益）：提供时 rollout 终局返回值 = 该局结束后的整场胜率（0..1），
   * 替代 ±1/2/3 净升级分；不提供时保持旧口径。
   */
  readonly matchEquity?: DanZeroMatchEquityContext;
}

/** 把搜索选项里的编码口径转成 encodeState 的第 3 个参数（缺省 undefined = 跟随全局开关） */
function encodeOptionsOf(options: DanZeroSearchOptions): DanZeroEncodeOptions | undefined {
  return options.useMinusOneForPassOnly === undefined
    ? undefined
    : { useMinusOneForPassOnly: options.useMinusOneForPassOnly };
}

// ---------------------------------------------------------------------------
// 观测指纹种子（同 Observation + 同 baseSeed → 同采样序列，决策可复现）
// ---------------------------------------------------------------------------

export function seedForObservation(observation: Observation, baseSeed: number): number {
  let hash = (baseSeed | 0) ^ 0x9e3779b9;
  const mix = (text: string): void => {
    for (let i = 0; i < text.length; i += 1) {
      hash = Math.imul(hash ^ text.charCodeAt(i), 0x85ebca6b) | 0;
    }
  };
  mix(observation.level);
  for (const card of observation.hand) mix(card.id);
  for (const seat of [0, 1, 2, 3] as const) mix(String(observation.handCounts[seat]));
  if (observation.lastPlay) {
    mix(String(observation.lastPlay.key));
    for (const card of observation.lastPlay.cards) mix(card.id);
    mix(String(observation.lastPlaySeat ?? -1));
  }
  for (const seat of observation.finishedOrder) mix(String(seat));
  mix(String(observation.playHistory.length));
  return hash >>> 0;
}

// ---------------------------------------------------------------------------
// 残局判定
// ---------------------------------------------------------------------------

/** 残局判定：四家总余牌 ≤ total 或任一家 ≤ minSeat */
export function isEndgameByCounts(
  counts: readonly number[],
  total: number,
  minSeat: number,
): boolean {
  const totalCards = counts.reduce((sum, value) => sum + value, 0);
  const minCard = Math.min(...counts);
  return totalCards <= total || minCard <= minSeat;
}

function isEndgameSimulation(sim: GameSimulator, params: DanZeroSearchParameters): boolean {
  const counts = [0, 1, 2, 3].map((seat) => sim.handOf(seat as Seat).length);
  return isEndgameByCounts(counts, params.endgameTotalCards, params.endgameMinSeatCards);
}

function isEndgameObservation(obs: Observation, params: DanZeroSearchParameters): boolean {
  const counts = [0, 1, 2, 3].map((seat) => obs.handCounts[seat as Seat]);
  return isEndgameByCounts(counts, params.endgameTotalCards, params.endgameMinSeatCards);
}

/**
 * 战术触发判定：残局 / 生死局（任一家 ≤ fatal 张）/ 或 Q 极其接近（调用方传入 closeQ）。
 * 常规大顺风局面返回 false（走 10ms 单步直觉即可）。
 */
export function shouldTriggerDeepSearch(
  observation: Observation,
  params: DanZeroSearchParameters,
  closeQ = false,
): boolean {
  const fatal = [0, 1, 2, 3].some(
    (seat) => observation.handCounts[seat as Seat] <= params.endgameFatalThreshold,
  );
  if (params.endgame) return isEndgameObservation(observation, params) || fatal || closeQ;
  return fatal || closeQ;
}

// ---------------------------------------------------------------------------
// 动作者视角局面重建（供 NN 编码）
// ---------------------------------------------------------------------------

/** 把 base-relative 座位换算成「以 mover 为观察者」的相对座位：(m − mover + 4) % 4 */
function relativeToMover(seat: Seat, mover: Seat): Seat {
  return ((((seat - mover) % 4) + 4) % 4) as Seat;
}

function otherTeam(team: TeamId): TeamId {
  return team === 'northSouth' ? 'eastWest' : 'northSouth';
}

/** 动作者属于哪个队：0/2 为根观察者同队，1/3 为另一队 */
function moverTeam(observation: Observation, mover: Seat): TeamId {
  const self = observation.teamLevels?.selfTeam ?? 'northSouth';
  return isOpponentSeat(mover) ? otherTeam(self) : self;
}

/**
 * 以 mover 为观察者、从 sim 重建公开 Observation（供 encodeState，绝不虚构信息）。
 * 导出供 E1 单测做「模拟节点编码 ≡ 真实对局编码」逐位比对（诊断/测试用途，不改变搜索行为）。
 */
export function reconstructObservation(
  sim: GameSimulator,
  mover: Seat,
  playHistory: readonly PlayRecord[],
  base: Observation,
): Observation {
  const handCounts: Record<Seat, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
  for (const rel of [0, 1, 2, 3] as const) {
    // mover 视角的 rel 号位 = base 视角的 ((mover + rel) % 4) 号位（相对座位按出牌顺序环形）
    // 修正（E1 抓到的 bug）：原写法 relativeToMover(mover, rel) 把两个参数传反，导致下家/上家张数互换。
    handCounts[rel] = sim.handOf(((mover + rel) % 4) as Seat).length;
  }
  const finishedOrder: Seat[] = [];
  for (const abs of [0, 1, 2, 3] as const) {
    if (sim.handOf(abs as Seat).length === 0) {
      const rel = relativeToMover(abs as Seat, mover);
      if (!finishedOrder.includes(rel)) finishedOrder.push(rel);
    }
  }
  const history: PlayRecord[] = [];
  for (const record of playHistory) {
    history.push({
      seat: relativeToMover(record.seat, mover),
      combo: record.combo,
      remaining: record.remaining,
      leading: record.leading,
    });
  }
  let teamLevels: Observation['teamLevels'] = base.teamLevels;
  if (base.teamLevels) {
    teamLevels = {
      northSouth: base.teamLevels.northSouth,
      eastWest: base.teamLevels.eastWest,
      selfTeam: moverTeam(base, mover),
    };
  }
  const lastPlay = sim.lastPlayCombo();
  const lastPlaySeat = sim.lastPlayOwner();
  return Object.freeze({
    hand: Object.freeze(sim.handOf(mover)),
    handCounts: Object.freeze(handCounts),
    playHistory: Object.freeze(history),
    lastPlay,
    lastPlaySeat: lastPlaySeat === null ? null : relativeToMover(lastPlaySeat, mover),
    finishedOrder: Object.freeze(finishedOrder),
    level: base.level,
    teamLevels,
    tribute: base.tribute,
  });
}

// ---------------------------------------------------------------------------
// NN 编码 + 前向（动作剪枝与叶子估值共用）
// ---------------------------------------------------------------------------

interface EncodedMover {
  readonly mover: Seat;
  /** 当前动作者是否属于根（我）队伍 */
  readonly moverIsMine: boolean;
  readonly state: Float32Array;
  readonly actions: readonly (Combo | 'pass')[];
  readonly vectors: readonly Float32Array[];
}

export interface SearchTimingParts {
  actionEnumMs: number;
  encodeMs: number;
  nnMs: number;
}

function emptyTiming(): SearchTimingParts {
  return { actionEnumMs: 0, encodeMs: 0, nnMs: 0 };
}

/** 以动作者视角编码当前节点并累计耗时切片 */
function encodeMoverActions(
  sim: GameSimulator,
  playHistory: readonly PlayRecord[],
  base: Observation,
  timing: SearchTimingParts | null,
  now: () => number,
  encodeOptions?: DanZeroEncodeOptions,
): EncodedMover | null {
  const obs = reconstructObservation(sim, sim.turnSeat(), playHistory, base);
  const t0 = now();
  const state = encodeState(obs, undefined, encodeOptions);
  const t1 = now();
  const legalInfo = legalCombos(obs.hand, obs.level, obs.lastPlay);
  const t2 = now();
  const actions: (Combo | 'pass')[] = [...legalInfo.combos];
  if (legalInfo.canPass) actions.push('pass');
  if (actions.length === 0) return null;
  const vectors = actions.map((action) => encodeAction(action));
  const t3 = now();
  if (timing) {
    timing.actionEnumMs += t2 - t1;
    timing.encodeMs += t1 - t0 + (t3 - t2);
  }
  const mover = sim.turnSeat();
  return {
    mover,
    moverIsMine: !isOpponentSeat(mover),
    state,
    actions,
    vectors,
  };
}

// ---------------------------------------------------------------------------
// 搜索上下文（含 E2 插桩探针：仅观测，不参与任何决策）
// ---------------------------------------------------------------------------

interface QAccumulator {
  count: number;
  sum: number;
  min: number;
  max: number;
}

function newQAccumulator(): QAccumulator {
  return { count: 0, sum: 0, min: Number.POSITIVE_INFINITY, max: Number.NEGATIVE_INFINITY };
}

function accumulateQ(acc: QAccumulator, value: number): void {
  acc.count += 1;
  acc.sum += value;
  if (value < acc.min) acc.min = value;
  if (value > acc.max) acc.max = value;
}

function accumulatorToStats(acc: QAccumulator): QStats {
  if (acc.count === 0) return emptyQStats();
  return { count: acc.count, min: acc.min, max: acc.max, sum: acc.sum };
}

interface SearchProbe {
  /** 所有 NN 批量前向的 Q（含根剪枝 / 节点剪枝 / 叶子批量） */
  readonly q: QAccumulator;
  /** 叶子 max Q 按行动方（我方 / 敌方）分组（原值，未翻号） */
  readonly leafMine: QAccumulator;
  readonly leafOpp: QAccumulator;
  /** 终局返回次数（minimax 的 isFinished 与 leafValue 的 terminal 早退都计入） */
  terminalLeaves: number;
  /** 搜索到达的最大 ply（根候选之后计） */
  maxPly: number;
  /** 根候选里 NN Q 最高者的 key / 动作（仅根剪枝填写） */
  nnTop1Key: string | null;
  nnTop1Action: Combo | 'pass' | null;
}

function newProbe(): SearchProbe {
  return {
    q: newQAccumulator(),
    leafMine: newQAccumulator(),
    leafOpp: newQAccumulator(),
    terminalLeaves: 0,
    maxPly: 0,
    nnTop1Key: null,
    nnTop1Action: null,
  };
}

function probeQStats(probe: SearchProbe): QStats {
  return accumulatorToStats(probe.q);
}

function probeLeafQBySide(probe: SearchProbe): {
  readonly mine: QStats;
  readonly opp: QStats;
} {
  return { mine: accumulatorToStats(probe.leafMine), opp: accumulatorToStats(probe.leafOpp) };
}

interface SearchCtx {
  readonly model: DanZeroModel;
  readonly params: DanZeroSearchParameters;
  readonly now: () => number;
  readonly deadline: number;
  readonly base: Observation;
  readonly timing: SearchTimingParts;
  /** 节点 / 叶子编码口径（undefined = 跟随 DanZeroEncoder 全局开关） */
  readonly encodeOptions: DanZeroEncodeOptions | undefined;
  /** 仅供测试：关闭 alpha-beta 剪枝（校验剪枝等价性）；生产恒为 false */
  readonly disableAlphaBeta: boolean;
  /** E2 插桩探针（仅观测） */
  readonly probe: SearchProbe;
  /** 预算超限（墙钟 / 节点）后置 true，逐层快速上浮 */
  budgetExceeded: boolean;
  exploredNodes: number;
  /** NN 行数预算（Phase 6.5）：本世界已用行数 / 每世界上限（0 = 不启用） */
  rowsUsedWorld: number;
  readonly rowsCapWorld: number;
  /** 本世界行预算耗尽（逐层快速上浮；按世界重置，不影响其他世界） */
  rowExhausted: boolean;
  /** 本次评估累计行数（跨世界，统计用） */
  rowsUsedTotal: number;
}

/** 全局截止：options.deadline（epoch ms）→ 本地单调时钟截止；缺省 now() + budgetMs */
function deadlineOf(
  now: () => number,
  params: DanZeroSearchParameters,
  options: DanZeroSearchOptions,
): number {
  if (options.deadline !== undefined) {
    const wallNow = options.wallNow ?? Date.now;
    return now() + Math.max(0, options.deadline - wallNow());
  }
  return now() + params.budgetMs;
}

function makeCtx(
  model: DanZeroModel,
  params: DanZeroSearchParameters,
  now: () => number,
  base: Observation,
  encodeOptions?: DanZeroEncodeOptions,
  disableAlphaBeta = false,
  deadline?: number,
  rowsCapWorld = 0,
): SearchCtx {
  return {
    model,
    params,
    now,
    deadline: deadline ?? now() + params.budgetMs,
    base,
    timing: emptyTiming(),
    encodeOptions,
    disableAlphaBeta,
    probe: newProbe(),
    budgetExceeded: false,
    exploredNodes: 0,
    rowsUsedWorld: 0,
    rowsCapWorld,
    rowExhausted: false,
    rowsUsedTotal: 0,
  };
}

/** 叶子 / 深度耗尽节点的神经估值：双方队伍残局 Q 值差（终局用放大升级分） */
function leafValue(
  sim: GameSimulator,
  playHistory: readonly PlayRecord[],
  ctx: SearchCtx,
): number {
  const terminal = sim.terminalValue();
  if (terminal !== null) {
    ctx.probe.terminalLeaves += 1;
    return terminal * ctx.params.terminalUpgradeWeight;
  }
  const enc = encodeMoverActions(
    sim,
    playHistory,
    ctx.base,
    ctx.timing,
    ctx.now,
    ctx.encodeOptions,
  );
  if (enc === null) return 0;
  const nnStart = ctx.now();
  const qs = ctx.model.predictBatchWithSharedState(enc.state, enc.vectors);
  ctx.timing.nnMs += ctx.now() - nnStart;
  ctx.rowsUsedWorld += qs.length;
  ctx.rowsUsedTotal += qs.length;
  let qMax = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < qs.length; i += 1) {
    accumulateQ(ctx.probe.q, qs[i]);
    if (qs[i] > qMax) qMax = qs[i];
  }
  if (enc.moverIsMine) accumulateQ(ctx.probe.leafMine, qMax);
  else accumulateQ(ctx.probe.leafOpp, qMax);
  return enc.moverIsMine ? qMax : -qMax;
}

const MAX_DEPTH = Number.MAX_SAFE_INTEGER;

/**
 * NN Top-M 动作剪枝：对全部合法动作打分，保留 Q 最高前 M（H1 收尾动作恒保留）。
 * allowAction（可选）：只让通过常识底线的动作参与排序与保留（根节点用于 H6/H7 禁炸），
 * 在「选 Top-M 之前」生效，避免 NN 的前三全是炸弹时把安全候选全部挤掉。
 */
function pruneByNN(
  sim: GameSimulator,
  playHistory: readonly PlayRecord[],
  ctx: SearchCtx,
  retainFinishers: boolean,
  allowAction?: (action: Combo | 'pass') => boolean,
): readonly (Combo | 'pass')[] {
  const enc = encodeMoverActions(
    sim,
    playHistory,
    ctx.base,
    ctx.timing,
    ctx.now,
    ctx.encodeOptions,
  );
  if (enc === null) return [];
  const nnStart = ctx.now();
  const qs = ctx.model.predictBatchWithSharedState(enc.state, enc.vectors);
  ctx.timing.nnMs += ctx.now() - nnStart;
  ctx.rowsUsedWorld += qs.length;
  ctx.rowsUsedTotal += qs.length;
  for (let i = 0; i < qs.length; i += 1) accumulateQ(ctx.probe.q, qs[i]);
  const mover = enc.mover;
  const myHandSize = sim.handOf(mover).length;
  const allowed = (action: Combo | 'pass'): boolean =>
    allowAction === undefined || allowAction(action);
  const finishers = enc.actions.filter(
    (a) => a !== 'pass' && a.size === myHandSize && allowed(a),
  );
  const order = enc.actions
    .map((_, i) => i)
    .filter((i) => allowed(enc.actions[i]))
    .sort((a, b) => qs[b] - qs[a]);
  const keep: (Combo | 'pass')[] = [];
  const keepQs = new Map<string, number>();
  const seen = new Set<string>();
  const keyOf = stableActionKey;
  const add = (a: Combo | 'pass', q: number): void => {
    const k = keyOf(a);
    if (!seen.has(k)) {
      seen.add(k);
      keep.push(a);
      keepQs.set(k, q);
    }
  };
  const limit = Math.max(1, Math.floor(ctx.params.topM));
  if (retainFinishers) {
    for (const finisher of finishers) {
      const qi = enc.actions.indexOf(finisher);
      add(finisher, qi >= 0 ? qs[qi] : Number.NEGATIVE_INFINITY);
    }
  }
  for (const index of order) {
    if (keep.length >= limit) break;
    add(enc.actions[index], qs[index]);
  }
  if (retainFinishers) {
    // E2 插桩：记录「根候选里 NN Q 最高者」（用于改判率统计与裁判分叉）
    let bestKey: string | null = null;
    let bestAction: Combo | 'pass' | null = null;
    let bestQ = Number.NEGATIVE_INFINITY;
    for (const action of keep) {
      const k = keyOf(action);
      const q = keepQs.get(k) ?? Number.NEGATIVE_INFINITY;
      if (bestAction === null || q > bestQ) {
        bestQ = q;
        bestKey = k;
        bestAction = action;
      }
    }
    ctx.probe.nnTop1Key = bestKey;
    ctx.probe.nnTop1Action = bestAction;
  }
  return keep;
}

/** 2v2 团队 minimax：MAX=我队，MIN=敌队；NN 剪枝 + NN 叶子估值 + 终局放大 */
function minimax(
  sim: GameSimulator,
  playHistory: PlayRecord[],
  depth: number,
  alpha: number,
  beta: number,
  ctx: SearchCtx,
  ply = 0,
): number {
  ctx.exploredNodes += 1;
  if (ply > ctx.probe.maxPly) ctx.probe.maxPly = ply;
  if (ctx.budgetExceeded) return leafValue(sim, playHistory, ctx);
  if (ctx.now() > ctx.deadline || ctx.exploredNodes >= ctx.params.nodeBudget) {
    ctx.budgetExceeded = true;
    return leafValue(sim, playHistory, ctx);
  }
  // Phase 6.5：行数预算耗尽 → 本世界内快速上浮（置 rowExhausted，不污染其他世界）
  if (ctx.rowExhausted) return leafValue(sim, playHistory, ctx);
  if (ctx.rowsCapWorld > 0 && ctx.rowsUsedWorld >= ctx.rowsCapWorld) {
    ctx.rowExhausted = true;
    return leafValue(sim, playHistory, ctx);
  }
  if (sim.isFinished) {
    ctx.probe.terminalLeaves += 1;
    const terminal = sim.terminalValue();
    return terminal === null ? 0 : terminal * ctx.params.terminalUpgradeWeight;
  }
  const effectiveDepth =
    ctx.params.endgame && isEndgameSimulation(sim, ctx.params) ? MAX_DEPTH : depth;
  if (effectiveDepth <= 0) return leafValue(sim, playHistory, ctx);
  const actingSeat = sim.turnSeat();
  const maximizing = !isOpponentSeat(actingSeat);
  const actions = pruneByNN(sim, playHistory, ctx, false);
  if (actions.length === 0) return leafValue(sim, playHistory, ctx);
  let value = maximizing ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  let hasValue = false;
  for (const action of actions) {
    const snap = sim.snapshot();
    const historyLen = playHistory.length;
    try {
      sim.apply(action);
    } catch {
      sim.restore(snap);
      playHistory.length = historyLen;
      continue;
    }
    playHistory.push({
      seat: actingSeat,
      combo: action === 'pass' ? null : action,
      remaining: sim.handOf(actingSeat).length,
      leading: false,
    });
    const child = minimax(sim, playHistory, effectiveDepth - 1, alpha, beta, ctx, ply + 1);
    sim.restore(snap);
    playHistory.length = historyLen;
    if (ctx.budgetExceeded) return hasValue ? value : child;
    if (ctx.rowExhausted) return hasValue ? value : child;
    if (maximizing) {
      if (!hasValue || child > value) value = child;
      if (value > alpha) alpha = value;
    } else {
      if (!hasValue || child < value) value = child;
      if (value < beta) beta = value;
    }
    hasValue = true;
    if (!ctx.disableAlphaBeta && alpha >= beta) break;
  }
  return hasValue ? value : leafValue(sim, playHistory, ctx);
}

function actionLabel(action: Combo | 'pass'): string {
  return action === 'pass' ? 'pass' : `${action.type}@${action.cards.length}x${action.key}`;
}

// ---------------------------------------------------------------------------
// 常识底线 H6 / H7（团队安全）
// ---------------------------------------------------------------------------

/**
 * H6 / H7 团队安全底线（与 ai_v2 HeuristicAgent 的同名硬规则同源，压测中定位的缺陷修复）：
 * - H6「不炸队友」：桌面最大牌是队友（相对座位 2）出的 → 剔除全部炸弹类候选；
 *   剔除后为空数组表示「只能 PASS」（调用方在允许 pass 时必须走 PASS）。
 * - H7「不轻易领炸」：领出（lastPlay 为 null）且存在非炸弹候选 → 剔除炸弹类候选；
 *   整手只剩炸弹类时才允许领出炸弹。
 * 其余情形（跟对手的牌且不是炸队友 / 领出但全是炸弹）原样返回。
 *
 * 说明：H1「一手走完必出完」在 preSearch 更早处已短路返回，本函数只处理非收尾候选。
 */
export function applyTeamSafetyRules(
  observation: Observation,
  combos: readonly Combo[],
): readonly Combo[] {
  if (observation.lastPlay !== null && observation.lastPlaySeat === 2) {
    // H6：不炸队友（含同花顺 / 天王炸）
    return combos.filter((combo) => !isBombClass(combo));
  }
  if (observation.lastPlay === null) {
    // H7：领出时能用常规牌型就不用炸弹
    const nonBombs = combos.filter((combo) => !isBombClass(combo));
    if (nonBombs.length > 0) return nonBombs;
  }
  return combos;
}

// ---------------------------------------------------------------------------
// 单步直觉 / 触发判定 / 树搜索主流程
// ---------------------------------------------------------------------------

/** 单步直觉候选列表：安全候选 + 允许时在末尾追加 PASS */
function candidateList(legal: readonly Combo[], canPass: boolean): (Combo | 'pass')[] {
  const candidates: (Combo | 'pass')[] = [...legal];
  if (canPass) candidates.push('pass');
  return candidates;
}

/** 一次批量前向给候选打分（战术触发判定与单步直觉共用同一份 Q，避免重复前向） */
function scoreCandidates(
  model: DanZeroModel,
  observation: Observation,
  candidates: readonly (Combo | 'pass')[],
  encodeOptions?: DanZeroEncodeOptions,
): Float32Array {
  const state = encodeState(observation, undefined, encodeOptions);
  const vectors = candidates.map((candidate) => encodeAction(candidate));
  return model.predictBatchWithSharedState(state, vectors);
}

/** Q 极其接近检测（战术触发用）：前两名 Q 差 ≤ margin → 触发深搜 */
function scoresAreClose(scores: Float32Array, margin: number): boolean {
  if (scores.length < 2) return false;
  let first = Number.NEGATIVE_INFINITY;
  let second = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < scores.length; i += 1) {
    if (scores[i] > first) {
      second = first;
      first = scores[i];
    } else if (scores[i] > second) {
      second = scores[i];
    }
  }
  return first - second <= margin;
}

/** 单步直觉（战术触发未命中 / 深搜失败时的 10ms 决策）：取 Q 最高（同分保持候选顺序） */
function pickArgmax(
  candidates: readonly (Combo | 'pass')[],
  scores: Float32Array,
): Combo | 'pass' {
  let bestIndex = 0;
  let bestQ = scores[0];
  for (let i = 1; i < scores.length; i += 1) {
    if (scores[i] > bestQ) {
      bestQ = scores[i];
      bestIndex = i;
    }
  }
  return candidates[bestIndex];
}

/**
 * 根节点的炸弹许可（H6 / H7）：
 * - 领出（lastPlay 为 null）：H7 禁炸（任何单张都能领出，故「整手皆炸」不存在，收尾由 H1 豁免）；
 * - 桌面为队友最大牌：H6 禁炸（不炸队友，含同花顺 / 天王炸）；
 * - 其余（跟对手的牌）：允许炸弹。
 */
function rootBombsAllowed(observation: Observation): boolean {
  if (observation.lastPlay === null) return false; // H7
  if (observation.lastPlaySeat === 2) return false; // H6
  return true;
}

/**
 * 根候选的 H1 / H6 / H7 收尾：可放弃跟牌（canPass）且「队友在桌面 / 无可用候选」时恒保留 PASS，
 * 避免 NN Top-M 把 PASS 剪掉后被迫跟牌或炸队友。
 */
function ensureRootPass(
  observation: Observation,
  pruned: readonly (Combo | 'pass')[],
): readonly (Combo | 'pass')[] {
  if (observation.lastPlay === null) return pruned; // 领出不允许 PASS
  if (pruned.includes('pass')) return pruned;
  const partnerOnTable = observation.lastPlaySeat === 2;
  if (partnerOnTable || pruned.length === 0) return [...pruned, 'pass'];
  return pruned;
}

/** 根候选 + E2 探针（NN top1 / 根批量 Q 统计） */
export interface RootCandidateInfo {
  readonly actions: readonly (Combo | 'pass')[];
  readonly nnTop1Key: string | null;
  readonly nnTop1Action: Combo | 'pass' | null;
  readonly qStats: QStats;
}

/**
 * 根候选：NN 剪枝 + H1 收尾恒留 + H6/H7 团队安全底线（禁炸在选 Top-M 之前生效）。
 * probeWorld 仅在根处确定动作者恒为 0（我队），实际编码仅依赖公开观测与手牌。
 * 同时返回 NN top1（改判比较用）与根批量前向的 Q 统计（E2 插桩）。
 */
export function rootCandidateInfo(
  model: DanZeroModel,
  observation: Observation,
  probeWorld: HiddenHands,
  params: DanZeroSearchParameters,
  options: DanZeroSearchOptions,
): RootCandidateInfo {
  const now = options.now ?? (() => performance.now());
  const ctx = makeCtx(
    model,
    params,
    now,
    observation,
    encodeOptionsOf(options),
    options.disableAlphaBeta === true,
    deadlineOf(now, params, options),
  );
  const rootSim = GameSimulator.fromObservation(observation, probeWorld);
  const bombsAllowed = rootBombsAllowed(observation);
  const handSize = observation.hand.length;
  const allowAction = (action: Combo | 'pass'): boolean => {
    if (action === 'pass') return true;
    if (action.size === handSize) return true; // H1：收尾动作恒留（优先于 H6 / H7）
    return !isBombClass(action) || bombsAllowed;
  };
  const pruned = pruneByNN(rootSim, observation.playHistory, ctx, true, allowAction);
  return {
    actions: ensureRootPass(observation, pruned),
    nnTop1Key: ctx.probe.nnTop1Key,
    nnTop1Action: ctx.probe.nnTop1Action,
    qStats: probeQStats(ctx.probe),
  };
}

/** 根候选动作（对外稳定入口；与 rootCandidateInfo().actions 相同） */
export function rootCandidateActions(
  model: DanZeroModel,
  observation: Observation,
  probeWorld: HiddenHands,
  params: DanZeroSearchParameters,
  options: DanZeroSearchOptions,
): readonly (Combo | 'pass')[] {
  return rootCandidateInfo(model, observation, probeWorld, params, options).actions;
}

/** 一批世界在根候选上的评估结果（供主线程汇总） */
export interface SearchChunkResult {
  /** 与根候选对齐的动作得分累加 */
  readonly sums: readonly number[];
  /** 与根候选对齐的统计世界数 */
  readonly counts: readonly number[];
  readonly exploredNodes: number;
  readonly sampledWorlds: number;
  readonly timing: SearchTimingParts;
  /** Phase 6.5：本块 NN 行数（Σ 批量前向的候选动作数；跨块求和） */
  readonly rowsUsed: number;
  // ---- E2 插桩（仅观测，不参与决策；跨块合并见 WorkerPool.mergeChunkResults）----
  /** 各根候选「在多少个世界里至少走到过一次终局」 */
  readonly candidateTerminalWorlds: readonly number[];
  /** 终局返回次数 */
  readonly terminalLeaves: number;
  /** 到达的最大 ply（根候选之后计） */
  readonly maxPly: number;
  /** 所有 NN 批量前向的 Q 统计 */
  readonly qStats: QStats;
  /** 叶子 max Q 按行动方分组 */
  readonly leafQBySide: { readonly mine: QStats; readonly opp: QStats };
}

/**
 * 对一批世界 × 根候选跑 minimax，汇总各候选得分。
 * 主线程内联与多个 Worker 各自调用本函数处理世界子块，再把各块 Sums/Counts 求和即得
 * 与「单线程跑全部世界」逐位一致的结果（跨核分发一致性的核心）。
 *
 * 注意：预算（nodeBudget / budgetMs / deadline）按「本次调用」独立计量。任一方触发预算截断后，
 * 分块评估与单线程全量评估不再逐位一致（单线程按整批计量、分块则每块各有一份预算，
 * 因此多核下实际投入的搜索量更大）。需要严格一致时应给足预算。
 *
 * Phase 6.5：**rowBudget 例外**——行预算按「每世界」均分（floor(rowBudget / 世界数)），
 * 每个世界独立计数、独立截断，与分块方式无关 → 固定行预算下 1/2/4 核结果逐位一致。
 * 全局截止（options.deadline）供多核共用同一绝对截止（顶层换算到本地单调时钟）。
 */
export function evaluateSearchChunk(
  model: DanZeroModel,
  observation: Observation,
  worlds: readonly HiddenHands[],
  rootActions: readonly (Combo | 'pass')[],
  params: DanZeroSearchParameters,
  options: DanZeroSearchOptions,
): SearchChunkResult {
  const now = options.now ?? (() => performance.now());
  const rowsBudget = params.rowBudget;
  const worldsForBudget = Math.max(1, Math.floor(options.rowBudgetWorlds ?? worlds.length));
  const rowsCapWorld =
    rowsBudget !== undefined && rowsBudget > 0 && worlds.length > 0
      ? Math.max(1, Math.floor(rowsBudget / worldsForBudget))
      : 0;
  const ctx = makeCtx(
    model,
    params,
    now,
    observation,
    encodeOptionsOf(options),
    options.disableAlphaBeta === true,
    deadlineOf(now, params, options),
    rowsCapWorld,
  );
  const n = rootActions.length;
  const sums = new Array<number>(n).fill(0);
  const counts = new Array<number>(n).fill(0);
  const candidateTerminalWorlds = new Array<number>(n).fill(0);
  for (const world of worlds) {
    const sim = GameSimulator.fromObservation(observation, world);
    const history = [...observation.playHistory];
    const baseSnap = sim.snapshot();
    // 行预算：每个世界独立计数（与分块/核数无关，跨核逐位一致）
    ctx.rowsUsedWorld = 0;
    ctx.rowExhausted = false;
    for (let ci = 0; ci < n; ci += 1) {
      if (ctx.budgetExceeded) break;
      if (ctx.rowExhausted) break;
      sim.restore(baseSnap);
      history.length = observation.playHistory.length;
      const candidate = rootActions[ci];
      try {
        sim.apply(candidate);
      } catch {
        continue;
      }
      history.push({
        seat: 0,
        combo: candidate === 'pass' ? null : candidate,
        remaining: sim.handOf(0).length,
        leading: false,
      });
      const terminalBefore = ctx.probe.terminalLeaves;
      sums[ci] += minimax(
        sim,
        history,
        params.depth,
        Number.NEGATIVE_INFINITY,
        Number.POSITIVE_INFINITY,
        ctx,
      );
      if (ctx.probe.terminalLeaves > terminalBefore) candidateTerminalWorlds[ci] += 1;
      counts[ci] += 1;
      if (ctx.rowExhausted) break;
    }
  }
  return {
    sums,
    counts,
    exploredNodes: ctx.exploredNodes,
    sampledWorlds: worlds.length,
    timing: ctx.timing,
    rowsUsed: ctx.rowsUsedTotal,
    candidateTerminalWorlds,
    terminalLeaves: ctx.probe.terminalLeaves,
    maxPly: ctx.probe.maxPly,
    qStats: probeQStats(ctx.probe),
    leafQBySide: probeLeafQBySide(ctx.probe),
  };
}

/**
 * 汇总各根候选的均值并选出最优候选。
 *
 * 关键修正（压测定位）：预算截断时部分候选可能一个世界都没评估到（counts === 0）。
 * 旧逻辑把它们当 0 分参与比较，而真实评估出的均值常为负（Q 值区间约 [-3, +1]），
 * 于是「未评估候选」反而胜出 → 实际是随机挑一个没算过的动作（表现为乱炸队友 / 胜率下降）。
 * 现逻辑：只有 counts > 0 的候选才有资格参与比较；若全部未评估，退回 index 0
 * （rootActions 已按 NN Q 降序剪枝，index 0 即 NN 首选）。
 */
function selectBestCandidate(chunk: {
  readonly sums: readonly number[];
  readonly counts: readonly number[];
}): { readonly bestIdx: number; readonly meanScores: number[] } {
  const n = chunk.sums.length;
  const meanScores = new Array<number>(n);
  let bestIdx = 0;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (let ci = 0; ci < n; ci += 1) {
    if (chunk.counts[ci] === 0) {
      meanScores[ci] = 0; // 展示用占位（未评估）
      continue;
    }
    const score = chunk.sums[ci] / chunk.counts[ci];
    meanScores[ci] = score;
    if (score > bestScore + 1e-9) {
      bestScore = score;
      bestIdx = ci;
    }
  }
  return { bestIdx, meanScores };
}

// ---------------------------------------------------------------------------
// Phase 7：rollout 改判层（层 2）——残局用「真实升级分」重排 Top 根候选
// ---------------------------------------------------------------------------

/** 四家总余牌（观察者视角：自己手牌 + 三家 handCounts） */
export function totalCardsOf(observation: Observation): number {
  return (
    observation.hand.length +
    observation.handCounts[1] +
    observation.handCounts[2] +
    observation.handCounts[3]
  );
}

/** Phase 7 触发窗口：四家总余牌 ≤ params.rolloutTotalCards（只按总余牌，不用根节点 A 数） */
export function isRolloutWindow(observation: Observation, params: DanZeroSearchParameters): boolean {
  const limit = params.rolloutTotalCards;
  if (limit === undefined || limit <= 0) return false;
  return totalCardsOf(observation) <= limit;
}

interface RolloutLayerResult {
  readonly action: Combo | 'pass';
  readonly chosenKey: string;
  readonly changed: boolean;
  readonly nnTop1Key: string;
  readonly stats: DanZeroRolloutStats;
  /** rollout 期间的 NN 行数（Σ 批量前向的候选动作数） */
  readonly rowsUsed: number;
  readonly reason: string;
}

/**
 * rollout 改判层（v2 Phase 7 层 2）：
 * - 候选：NN top1 在前 + Top 根候选（≤ rolloutCandidates）；
 * - 世界：取采样世界前 rolloutWorlds 个（不足 rolloutMinWorlds 时本层不启用 → 返回 null，回落旧 minimax）；
 * - 每个候选在每个世界 rollout 到终局：四家各按 NN argmax 续打（真实升级分 ±1/2/3，非 Q 尺度）；
 * - 只提交完整世界（任一候选在该世界未跑到终局 → 该世界整行丢弃）；
 * - 提交门槛：完整世界 ≥ rolloutMinWorlds 且 mean(chosen − nnTop1) > rolloutMarginSE × SE；
 *   不满足 → 不改判（保持 NN top1，层 1 保底）。
 */
function runRolloutLayer(
  model: DanZeroModel,
  observation: Observation,
  worlds: readonly HiddenHands[],
  rootInfo: RootCandidateInfo,
  params: DanZeroSearchParameters,
  options: DanZeroSearchOptions,
): RolloutLayerResult | null {
  // rollout 层需要 wasm 后端的吞吐：实测 JS 后端在 1200ms 预算内只跑 ~7/16 世界（永远达不到提交门槛，
  // 纯耗预算）→ JS 后端自动禁用本层（回落旧路径），生产启用 rollout 层须配 wasm 后端。
  if (model.backend === 'js') return null;
  const nnTop1 = rootInfo.nnTop1Action;
  if (nnTop1 === null || rootInfo.actions.length === 0) return null;
  const nnTop1Key = stableActionKey(nnTop1);
  const topK = Math.max(2, Math.floor(params.rolloutCandidates ?? 3));
  const candidates: (Combo | 'pass')[] = [nnTop1];
  for (const action of rootInfo.actions) {
    if (candidates.length >= topK) break;
    if (stableActionKey(action) !== nnTop1Key) candidates.push(action);
  }
  if (candidates.length < 2) return null;
  const minWorlds = Math.max(2, Math.floor(params.rolloutMinWorlds ?? 16));
  const worldLimit = Math.max(1, Math.floor(params.rolloutWorlds ?? params.samples));
  const rolloutWorlds = worlds.slice(0, Math.min(worlds.length, worldLimit));
  if (rolloutWorlds.length < minWorlds) return null; // 世界不够 → 不启用本层
  const maxActions = Math.max(16, Math.floor(params.rolloutMaxActions ?? 200));
  const now = options.now ?? (() => performance.now());
  const wallNow = options.wallNow ?? Date.now;
  const startedAt = now();
  const deadlineLocal =
    options.deadline !== undefined
      ? startedAt + Math.max(0, options.deadline - wallNow())
      : startedAt + Math.max(1, params.rolloutBudgetMs ?? 250);
  const encodeOptions = encodeOptionsOf(options);

  let rowsUsed = 0;
  let timeUp = false;
  /** 一条 rollout：从当前 sim 状态各座位按 NN argmax 续打到终局；失败返回 null */
  const rolloutToTerminal = (sim: GameSimulator, history: PlayRecord[]): number | null => {
    let steps = 0;
    while (!sim.isFinished) {
      steps += 1;
      if (steps > maxActions) return null;
      if (now() > deadlineLocal) {
        timeUp = true;
        return null;
      }
      const enc = encodeMoverActions(sim, history, observation, null, now, encodeOptions);
      if (enc === null) return null;
      const qs = model.predictBatchWithSharedState(enc.state, enc.vectors);
      rowsUsed += enc.vectors.length;
      let best = 0;
      for (let i = 1; i < qs.length; i += 1) {
        if (qs[i] > qs[best]) best = i;
      }
      const action = enc.actions[best];
      const acting = sim.turnSeat();
      try {
        sim.apply(action);
      } catch {
        return null;
      }
      history.push({
        seat: acting,
        combo: action === 'pass' ? null : action,
        remaining: sim.handOf(acting).length,
        leading: false,
      });
    }
    const terminal = sim.terminalValue();
    if (terminal === null) return null;
    // Phase 7 权益化：若提供了整场权益上下文，终局收益 = 本局结束后的整场胜率（0..1），
    // 替代 ±1/2/3 净升级分（layer 1 保底 / 提交门槛 / 选优全部自动改用权益尺度）。
    const equity = options.matchEquity;
    if (equity !== undefined) {
      const winner = terminal > 0 ? 'me' : 'opp';
      const upgrade = Math.min(3, Math.max(1, Math.round(Math.abs(terminal)))) as 1 | 2 | 3;
      return equity.table.afterRound(equity.state, winner, upgrade).equity;
    }
    return terminal;
  };

  const sums = new Array<number>(candidates.length).fill(0);
  const counts = new Array<number>(candidates.length).fill(0);
  const worldRows: number[][] = [];
  for (const world of rolloutWorlds) {
    if (timeUp) break;
    const sim = GameSimulator.fromObservation(observation, world);
    const baseSnap = sim.snapshot();
    const baseHistoryLength = observation.playHistory.length;
    const history = [...observation.playHistory];
    const values: (number | null)[] = [];
    for (let ci = 0; ci < candidates.length; ci += 1) {
      sim.restore(baseSnap);
      history.length = baseHistoryLength;
      const candidate = candidates[ci];
      try {
        sim.apply(candidate);
      } catch {
        values.push(null);
        continue;
      }
      history.push({
        seat: 0,
        combo: candidate === 'pass' ? null : candidate,
        remaining: sim.handOf(0).length,
        leading: false,
      });
      values.push(rolloutToTerminal(sim, history));
      if (timeUp) break;
    }
    if (values.length !== candidates.length || values.some((v) => v === null)) continue; // 只提交完整世界
    const row = values as number[];
    for (let ci = 0; ci < row.length; ci += 1) {
      sums[ci] += row[ci];
      counts[ci] += 1;
    }
    worldRows.push(row);
  }

  const n = counts[0] ?? 0;
  const means = sums.map((sum, ci) => (counts[ci] > 0 ? sum / counts[ci] : 0));
  let bestIdx = 0;
  let bestMean = means[0];
  for (let ci = 1; ci < means.length; ci += 1) {
    if (counts[ci] > 0 && means[ci] > bestMean + 1e-9) {
      bestIdx = ci;
      bestMean = means[ci];
    }
  }
  let meanDiff = 0;
  let stdErr = 0;
  if (bestIdx !== 0 && n > 0) {
    let sum = 0;
    let sumSq = 0;
    for (const row of worldRows) {
      const d = row[bestIdx] - row[0];
      sum += d;
      sumSq += d * d;
    }
    meanDiff = sum / n;
    if (n > 1) {
      const variance = Math.max(0, (sumSq - (sum * sum) / n) / (n - 1));
      stdErr = Math.sqrt(variance / n);
    }
  }
  const marginSE = params.rolloutMarginSE ?? 1.5;
  const committed =
    n >= minWorlds &&
    bestIdx !== 0 &&
    (n > 1 ? meanDiff > marginSE * stdErr : meanDiff > 0);
  const chosenIndex = committed ? bestIdx : 0;
  const chosen = candidates[chosenIndex];
  const chosenKey = stableActionKey(chosen);
  const rolloutMs = now() - startedAt;
  const stats: DanZeroRolloutStats = {
    worlds: n,
    candidates: candidates.length,
    chosenIndex,
    meanDiff,
    stdErr,
    meanScores: means,
    committed,
    rolloutMs,
  };
  const reason = committed
    ? `danzero-rollout: 改判 选中 ${actionLabel(chosen)} diff=${meanDiff.toFixed(3)} se=${stdErr.toFixed(3)} worlds=${n}`
    : `danzero-rollout: 不改判（保持 NN top1 ${actionLabel(chosen)}） worlds=${n}/${minWorlds} best=${bestIdx} diff=${meanDiff.toFixed(3)} se=${stdErr.toFixed(3)}`;
  return {
    action: chosen,
    chosenKey,
    changed: committed,
    nnTop1Key,
    stats,
    rowsUsed,
    reason,
  };
}

/** 把 rollout 层结果拼成 DanZeroSearchStats（含探针/裁判兼容字段） */
function rolloutStatsOf(
  rootInfo: RootCandidateInfo,
  rollout: RolloutLayerResult,
): DanZeroSearchStats {
  const completed = new Array<number>(rollout.stats.candidates).fill(rollout.stats.worlds);
  return {
    exploredNodes: 0,
    sampledWorlds: rollout.stats.worlds,
    rootCandidates: rollout.stats.candidates,
    candidateCounts: completed,
    candidateTerminalWorlds: completed,
    terminalLeaves: rollout.stats.worlds * rollout.stats.candidates,
    maxPly: 0,
    qStats: rootInfo.qStats,
    rowsUsed: rootInfo.qStats.count + rollout.rowsUsed,
    nnTop1Key: rootInfo.nnTop1Key,
    nnTop1Action: rootInfo.nnTop1Action,
    chosenKey: rollout.chosenKey,
    changedFromNnTop1: rollout.changed,
    rollout: rollout.stats,
  };
}

/** 树搜索：采样 K 世界 → 根候选 → 整批世界评估汇总，返回选中动作 + 均值 + 耗时 + 统计 */
function runFullSearch(
  model: DanZeroModel,
  observation: Observation,
  belief: Belief,
  params: DanZeroSearchParameters,
  options: DanZeroSearchOptions,
): {
  readonly action: Combo | 'pass';
  readonly reason: string;
  readonly candidateMeanScores: readonly number[];
  readonly timing: SearchTimingParts;
  readonly stats: DanZeroSearchStats;
} {
  const worlds: HiddenHands[] = [];
  if (options.worlds && options.worlds.length > 0) {
    for (const world of options.worlds) worlds.push(world);
  } else {
    const rng = options.rng ?? mulberry32(seedForObservation(observation, params.baseSeed));
    const sampleTarget = Math.max(1, Math.floor(params.samples));
    for (let s = 0; s < sampleTarget; s += 1) {
      worlds.push(belief.sampleHiddenHands(rng));
    }
  }
  if (worlds.length === 0) {
    const fallback = legalFirst(observation);
    return {
      action: fallback,
      reason: 'danzero-search: 采样超限，兜底首动作',
      candidateMeanScores: [],
      timing: emptyTiming(),
      stats: { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
    };
  }
  const rootInfo = rootCandidateInfo(model, observation, worlds[0], params, options);
  const rootActions = rootInfo.actions;
  if (rootActions.length === 0) {
    const fallback = legalFirst(observation);
    return {
      action: fallback,
      reason: 'danzero-search: 根动作为空，兜底首动作',
      candidateMeanScores: [0],
      timing: emptyTiming(),
      stats: {
        exploredNodes: 0,
        sampledWorlds: worlds.length,
        rootCandidates: 0,
      },
    };
  }
  // Phase 7：残局窗口 → rollout 改判层（层 2，真实升级分重排 Top 根候选；不跑 minimax）
  if (isRolloutWindow(observation, params)) {
    const rollout = runRolloutLayer(model, observation, worlds, rootInfo, params, options);
    if (rollout !== null) {
      return {
        action: rollout.action,
        reason: rollout.reason,
        candidateMeanScores: rollout.stats.meanScores,
        timing: emptyTiming(),
        stats: rolloutStatsOf(rootInfo, rollout),
      };
    }
  }
  const chunk = evaluateSearchChunk(model, observation, worlds, rootActions, params, options);
  const n = chunk.sums.length;
  const { bestIdx, meanScores } = selectBestCandidate(chunk);
  const chosenKey = stableActionKey(rootActions[bestIdx]);
  const mergedQ = mergeQStats(rootInfo.qStats, chunk.qStats);
  return {
    action: rootActions[bestIdx],
    reason: `danzero-search: 选中 ${actionLabel(rootActions[bestIdx])} value=${meanScores[bestIdx].toFixed(3)} worlds=${chunk.counts[bestIdx]}`,
    candidateMeanScores: meanScores,
    timing: chunk.timing,
    stats: {
      exploredNodes: chunk.exploredNodes,
      sampledWorlds: chunk.sampledWorlds,
      rootCandidates: n,
      candidateCounts: chunk.counts,
      candidateTerminalWorlds: chunk.candidateTerminalWorlds,
      terminalLeaves: chunk.terminalLeaves,
      maxPly: chunk.maxPly,
      qStats: mergedQ,
      rowsUsed: mergedQ.count,
      leafQBySide: chunk.leafQBySide,
      nnTop1Key: rootInfo.nnTop1Key,
      nnTop1Action: rootInfo.nnTop1Action,
      chosenKey,
      changedFromNnTop1: rootInfo.nnTop1Key !== null && chosenKey !== rootInfo.nnTop1Key,
    },
  };
}

/** 兜底动作：优先合法首动作，否则 pass */
function legalFirst(observation: Observation): Combo | 'pass' {
  const guard = legalCombos(observation.hand, observation.level, observation.lastPlay);
  return guard.combos.length > 0 ? guard.combos[0] : guard.canPass ? 'pass' : 'pass';
}

function zeroTiming(totalMs: number): DanZeroDecisionTiming {
  return { actionEnumMs: 0, encodeMs: 0, nnMs: 0, treeMs: 0, totalMs };
}

/**
 * 短路 / 战术触发前置判定：返回已就绪决策（H0/H1/无合法/单步直觉），或 null（需要深搜）。
 * 共享于单线程 decideSearch 与多核 decideSearchWithPool。
 */
function preSearch(
  observation: Observation,
  model: DanZeroModel,
  params: DanZeroSearchParameters,
  tier: DanZeroDepthTier,
  triggerMode: DanZeroTriggerMode,
  now: () => number,
  start: number,
  encodeOptions?: DanZeroEncodeOptions,
  forceQuick = false,
): DanZeroSearchResult | null {
  const legalInfo = legalCombos(observation.hand, observation.level, observation.lastPlay);
  if (legalInfo.combos.length === 0) {
    if (!legalInfo.canPass) throw new Error('DanZeroSearchEngine: legal 为空且不允许 pass');
    return {
      action: 'pass',
      reason: 'danzero-search: 无合法出牌',
      mode: 'shortcut',
      triggerMode,
      depthTier: tier,
      timing: zeroTiming(now() - start),
      stats: { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
    };
  }
  if (legalInfo.combos.length === 1 && !legalInfo.canPass) {
    return {
      action: legalInfo.combos[0],
      reason: 'H0: 唯一合法动作直出',
      mode: 'shortcut',
      triggerMode,
      depthTier: tier,
      timing: zeroTiming(now() - start),
      stats: { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
    };
  }
  const finisher = legalInfo.combos.find((combo) => combo.size === observation.hand.length);
  if (finisher) {
    return {
      action: finisher,
      reason: 'H1: 一手走完必出完',
      mode: 'shortcut',
      triggerMode,
      depthTier: tier,
      timing: zeroTiming(now() - start),
      stats: { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
    };
  }
  // H6 / H7 团队安全底线：先剔炸弹（不炸队友 / 不轻易领炸），再进入触发判定与单步直觉
  const safeCombos = applyTeamSafetyRules(observation, legalInfo.combos);
  if (safeCombos.length === 0 && legalInfo.canPass) {
    // 队友在桌面且所有候选都是炸弹：宁可 PASS 也不炸队友
    return {
      action: 'pass',
      reason: 'H6: 桌面为队友最大牌且无安全候选 → 不炸队友，PASS',
      mode: 'shortcut',
      triggerMode,
      depthTier: tier,
      timing: zeroTiming(now() - start),
      stats: { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
    };
  }
  const safeCandidates = candidateList(
    safeCombos.length > 0 ? safeCombos : legalInfo.combos,
    legalInfo.canPass,
  );
  // Phase 7：残局 rollout 窗口内（且非 forceQuick）直接进入深搜路径（由 rollout 层处理，不浪费单步直觉 Q 批量）
  let shouldDeep = !forceQuick && (triggerMode === 'always' || isRolloutWindow(observation, params));
  let scores: Float32Array | null = null;
  if (!shouldDeep) {
    // 战术触发判定与单步直觉共用同一份 Q：只做一次批量前向
    scores = scoreCandidates(model, observation, safeCandidates, encodeOptions);
    if (!forceQuick) {
      const closeQ = scoresAreClose(scores, params.tacticalQCloseMargin);
      shouldDeep = shouldTriggerDeepSearch(observation, params, closeQ);
    }
  }
  if (!shouldDeep && scores !== null) {
    const chosen = pickArgmax(safeCandidates, scores);
    const chosenKey = stableActionKey(chosen);
    return {
      action: chosen,
      reason: 'danzero-search: 战术触发未命中，10ms 单步直觉',
      mode: 'quick',
      triggerMode,
      depthTier: tier,
      timing: zeroTiming(now() - start),
      stats: {
        exploredNodes: 0,
        sampledWorlds: 0,
        rootCandidates: 0,
        qStats: qStatsOf(scores),
        rowsUsed: scores.length,
        nnTop1Key: chosenKey,
        chosenKey,
        changedFromNnTop1: false,
      },
    };
  }
  return null;
}

/** 把深搜各耗时切片 / 统计拼装为完整结果 */
function assembleFull(
  parts: SearchTimingParts,
  totalMs: number,
  triggerMode: DanZeroTriggerMode,
  tier: DanZeroDepthTier,
  action: Combo | 'pass',
  reason: string,
  stats: DanZeroSearchStats,
  candidateMeanScores: readonly number[],
): DanZeroSearchResult {
  const treeMs = Math.max(
    0,
    totalMs - parts.actionEnumMs - parts.encodeMs - parts.nnMs,
  );
  return {
    action,
    reason,
    mode: 'full',
    triggerMode,
    depthTier: tier,
    timing: {
      actionEnumMs: parts.actionEnumMs,
      encodeMs: parts.encodeMs,
      nnMs: parts.nnMs,
      treeMs,
      totalMs,
    },
    stats,
    candidateMeanScores,
  };
}

/**
 * 决策统一入口（供测速面板 / 单测调用，单线程）：
 * H0/H1 短路 → 战术触发判定 → 单步直觉或跑满搜索树。永不阻塞（受预算钳制）。
 */
export function decideSearch(
  observation: Observation,
  belief: Belief,
  model: DanZeroModel,
  tier: DanZeroDepthTier,
  triggerMode: DanZeroTriggerMode,
  options: DanZeroSearchOptions = {},
): DanZeroSearchResult {
  const now = options.now ?? (() => performance.now());
  const params = options.params ?? searchParametersForTier(tier);
  const start = now();
  const pre = preSearch(
    observation,
    model,
    params,
    tier,
    triggerMode,
    now,
    start,
    encodeOptionsOf(options),
    options.forceQuick === true,
  );
  if (pre !== null) return pre;
  const full = runFullSearch(model, observation, belief, params, options);
  return assembleFull(
    full.timing,
    now() - start,
    triggerMode,
    tier,
    full.action,
    full.reason,
    full.stats,
    full.candidateMeanScores,
  );
}

/**
 * 决策统一入口（多核版，供测速面板 / 极客调试）：
 * 深搜路径的 K 世界评估经 WorkerPool 跨核分发后汇总；1 核 / 不支持 Worker 时池自动降级主线程内联。
 */
export async function decideSearchWithPool(
  observation: Observation,
  belief: Belief,
  model: DanZeroModel,
  tier: DanZeroDepthTier,
  triggerMode: DanZeroTriggerMode,
  pool: WorkerPool | null,
  options: DanZeroSearchOptions = {},
): Promise<DanZeroSearchResult> {
  const now = options.now ?? (() => performance.now());
  const params = options.params ?? searchParametersForTier(tier);
  const start = now();
  const pre = preSearch(
    observation,
    model,
    params,
    tier,
    triggerMode,
    now,
    start,
    encodeOptionsOf(options),
    options.forceQuick === true,
  );
  if (pre !== null) return Promise.resolve(pre);
  const worlds: HiddenHands[] = [];
  if (options.worlds && options.worlds.length > 0) {
    for (const world of options.worlds) worlds.push(world);
  } else {
    const rng = options.rng ?? mulberry32(seedForObservation(observation, params.baseSeed));
    const sampleTarget = Math.max(1, Math.floor(params.samples));
    for (let s = 0; s < sampleTarget; s += 1) worlds.push(belief.sampleHiddenHands(rng));
  }
  if (worlds.length === 0) {
    const fallback = legalFirst(observation);
    return assembleFull(
      emptyTiming(),
      now() - start,
      triggerMode,
      tier,
      fallback,
      'danzero-search: 采样超限，兜底首动作',
      { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
      [],
    );
  }
  const rootInfo = rootCandidateInfo(model, observation, worlds[0], params, options);
  const rootActions = rootInfo.actions;
  if (rootActions.length === 0) {
    const fallback = legalFirst(observation);
    return assembleFull(
      emptyTiming(),
      now() - start,
      triggerMode,
      tier,
      fallback,
      'danzero-search: 根动作为空，兜底首动作',
      { exploredNodes: 0, sampledWorlds: 0, rootCandidates: 0 },
      [],
    );
  }
  // Phase 7：残局窗口 → rollout 改判层（层 2；主线程单线程执行，不占用 WorkerPool）
  if (isRolloutWindow(observation, params)) {
    const rollout = runRolloutLayer(model, observation, worlds, rootInfo, params, options);
    if (rollout !== null) {
      return assembleFull(
        emptyTiming(),
        now() - start,
        triggerMode,
        tier,
        rollout.action,
        rollout.reason,
        rolloutStatsOf(rootInfo, rollout),
        rollout.stats.meanScores,
      );
    }
  }
  const job = { model, observation, rootActions, worlds, params, options };
  const chunk = pool
    ? await pool.runSearch(job)
    : evaluateSearchChunk(model, observation, worlds, rootActions, params, options);
  const n = chunk.sums.length;
  const { bestIdx, meanScores } = selectBestCandidate(chunk);
  const chosenKey = stableActionKey(rootActions[bestIdx]);
  const mergedQ = mergeQStats(rootInfo.qStats, chunk.qStats);
  return assembleFull(
    {
      actionEnumMs: chunk.timing.actionEnumMs,
      encodeMs: chunk.timing.encodeMs,
      nnMs: chunk.timing.nnMs,
    },
    now() - start,
    triggerMode,
    tier,
    rootActions[bestIdx],
    `danzero-search: 选中 ${actionLabel(rootActions[bestIdx])} value=${meanScores[bestIdx].toFixed(3)} worlds=${chunk.counts[bestIdx]}`,
    {
      exploredNodes: chunk.exploredNodes,
      sampledWorlds: chunk.sampledWorlds,
      rootCandidates: n,
      candidateCounts: chunk.counts,
      candidateTerminalWorlds: chunk.candidateTerminalWorlds,
      terminalLeaves: chunk.terminalLeaves,
      maxPly: chunk.maxPly,
      qStats: mergedQ,
      rowsUsed: mergedQ.count,
      leafQBySide: chunk.leafQBySide,
      nnTop1Key: rootInfo.nnTop1Key,
      nnTop1Action: rootInfo.nnTop1Action,
      chosenKey,
      changedFromNnTop1: rootInfo.nnTop1Key !== null && chosenKey !== rootInfo.nnTop1Key,
    },
    meanScores,
  );
}
