/// <reference types="node" />
/**
 * 百局复式对决的共享核心（串行 / 多核 worker 共用同一份代码，保证结果一致）。
 *
 * 对战双方：
 * - 新大师 = DanZeroSearchAgent（DanZero 神经引导树搜索，档位 / 触发 / 参数可配）；
 * - 旧大师 = DanZeroAgent（纯单步 Q 网络 argmax，无前瞻、无队友协同）。
 * 双方进还贡复用同一套 ai_v2 困难档启发式，保证差异只来自出牌决策。
 */

import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { DanZeroSearchAgent } from '../../src/core/ai_danzero/DanZeroSearchAgent';
import {
  emptyQStats,
  mergeQStats,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroDepthTier,
  DanZeroSearchParameters,
  DanZeroSearchResult,
  DanZeroTriggerMode,
  QStats,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { isBombClass } from '../../src/core/ai_v2/adapter';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import { playRound } from '../../src/core/ai_v2/harness';
import { engineSeatOf } from '../../src/core/ai_v2/seats';
import type {
  Agent,
  AgentAction,
  Card,
  Combo,
  Observation,
  PlayRecord,
  Seat,
} from '../../src/core/ai_v2/types';
import { makeDeals } from '../ai-v2/m6Tuner';
import type { TuneDeal } from '../ai-v2/m6Tuner';
import { judgeFork, summarizeReferee } from './referee';
import type { RefereeContext, RefereeFork, RefereeSummary } from './referee';
import { wrapAgentWithQProbe } from './qProbe';
import type { QProbeSink } from './qProbe';
import { OracleSearchAgent } from './oracleAgent';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';
import { createMatchEquityTable } from '../../src/core/ai_danzero/MatchEquity';
import type { MatchEquityTable } from '../../src/core/ai_danzero/MatchEquity';

export const DEAL_SEED_BASE = 20261221;
export const TUNED_JSON_PATH = resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json');
export const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');

/** 相对座位 0/2 = 南/北队，1/3 = 东/西队（playRound 默认 base='north'） */
export const ROUND_MATCHUPS: readonly {
  readonly label: string;
  readonly newMasterSeats: readonly Seat[];
}[] = [
  { label: '第一轮：南/北=新大师 vs 东/西=旧大师', newMasterSeats: [0, 2] },
  { label: '第二轮：南/北=旧大师 vs 东/西=新大师', newMasterSeats: [1, 3] },
];

/** 一场对决的完整配置（可跨 worker 结构化克隆） */
export interface DuelConfig {
  readonly dealCount: number;
  readonly seedBase: number;
  readonly newMasterTier: DanZeroDepthTier;
  readonly newMasterTrigger: DanZeroTriggerMode;
  readonly newMasterParams?: DanZeroSearchParameters;
  /** 新大师编码口径：true = 哨兵（恰好 1 次 PASS → 全 -1）；false = 满血（全 0）；undefined = 跟随全局开关 */
  readonly newMasterUseMinusOneForPassOnly?: boolean;
  /** 旧大师是否也用哨兵口径（缺省 undefined = 跟随全局开关；true = 与权重训练口径一致） */
  readonly oldMasterUseMinusOneForPassOnly?: boolean;
  /**
   * 可选：旧大师 vs 旧大师（两种编码口径），用于 D1 口径切换前的影响评估。
   * 提供时两侧都使用 DanZeroAgent（纯 argmax），忽略 newMaster* 搜索字段；
   * 南/北（相对座位 0/2）一侧用 firstUseMinusOneForPassOnly，东/西（1/3）一侧用 secondUseMinusOneForPassOnly。
   */
  readonly oldVsOld?: {
    readonly firstUseMinusOneForPassOnly: boolean;
    readonly secondUseMinusOneForPassOnly: boolean;
  };
  /** E2 探针：是否收集搜索插桩（默认 true） */
  readonly collectProbe?: boolean;
  /** E2 改判裁判：每局最多裁判的改判点数（0 / 缺省 = 关闭） */
  readonly refereeMaxPerGame?: number;
  /** E2 改判裁判：每隔几副开一次（缺省 1 = 每副都开；>1 用于抽样控制成本） */
  readonly refereeEveryNthDeal?: number;
  /** E2c：是否做 Q 校准采样（每次决策额外一次全候选前向，只记录不改行为） */
  readonly qCalibration?: boolean;
  /** E4 消融：第一臂（南/北侧）强制走“单步直觉 + H6/H7”（= 旧大师 + H 规则，搜索关闭） */
  readonly newMasterForceQuick?: boolean;
  /** E4 消融：第二臂（东/西侧）改用 DanZeroSearchAgent(forceQuick) 而不是纯 DanZeroAgent */
  readonly oldMasterForceQuick?: boolean;
  /** E5：第一臂改用 oracle 世界搜索（真实手牌单世界，无采样误差；只在基准侧） */
  readonly oracle?: boolean;
  /**
   * 「新大师 vs 困难档 Expert」基准：旧大师臂改用 ai_v2 困难档 HeuristicAgent
   * （assets.duelConfig = configForDifficulty('hard', tuned)，与 danzeroVsExpertBenchmark 同一对手）。
   */
  readonly oldMasterExpert?: boolean;
  /**
   * 过程存档：true 时每局 outcome 附带 `record`（初始手牌 + 每手出牌 + 结算），
   * 主线程可落盘为 gzip JSONL，供离线分析出牌失误（字段与整场基准 RoundRecord 同构）。
   */
  readonly recordGames?: boolean;
  /** Phase 7 权益化（单局基准可选）：true 时新大师 rollout 终局收益改用整场权益表（需 observation.teamLevels） */
  readonly newMasterEquity?: boolean;
  /** Phase 7+ 按局面分配算力（opt-in）：true 时 rollout 窗口按 swing 缩放世界数/预算 */
  readonly newMasterAdaptive?: boolean;
}

/** 可被 timedSearchAgent 包裹的搜索 Agent（DanZeroSearchAgent / OracleSearchAgent 均满足） */
export interface SearchAgentLike extends Agent {
  readonly lastDecision: DanZeroSearchResult | null;
}

/** E2c：单局 Q 校准样本（可跨 worker 结构化克隆） */
export interface QCalibData {
  readonly maxQ: readonly number[];
  readonly chosenQ: readonly number[];
  readonly realized: readonly number[];
  readonly seat: readonly number[];
}

export interface SideTiming {
  calls: number;
  ms: number;
}

/** 新大师决策模式分布（shortcut=H0/H1/H6 短路；quick=单步直觉；full=跑满搜索树） */
export interface ModeCounter {
  shortcut: number;
  quick: number;
  full: number;
  fullWorlds: number;
  fullNodes: number;
}

/** E2 探针：单局收集器（可变；仅在基准侧使用，不跨 worker） */
interface GameProbeCollector {
  fullDecisions: number;
  overridden: number;
  rolloutDecisions: number;
  rolloutCommitted: number;
  terminalDecisions: number;
  terminalLeaves: number;
  maxPlyMax: number;
  readonly qParts: QStats[];
  readonly mineParts: QStats[];
  readonly oppParts: QStats[];
  readonly candMin: number[];
  readonly candMax: number[];
  readonly candMean: number[];
  readonly terminalWorlds: number[];
  readonly maxPly: number[];
}

function newProbeCollector(): GameProbeCollector {
  return {
    fullDecisions: 0,
    overridden: 0,
    rolloutDecisions: 0,
    rolloutCommitted: 0,
    terminalDecisions: 0,
    terminalLeaves: 0,
    maxPlyMax: 0,
    qParts: [],
    mineParts: [],
    oppParts: [],
    candMin: [],
    candMax: [],
    candMean: [],
    terminalWorlds: [],
    maxPly: [],
  };
}

/** E2 探针：单局结果（可跨 worker 结构化克隆） */
export interface ProbeGameData {
  readonly fullDecisions: number;
  readonly overridden: number;
  /** Phase 7：rollout 层执行次数 / 其中提交改判次数（旧路径/未触发时缺省 0） */
  readonly rolloutDecisions?: number;
  readonly rolloutCommitted?: number;
  readonly terminalDecisions: number;
  readonly terminalLeaves: number;
  readonly maxPlyMax: number;
  readonly qStats: QStats;
  readonly leafMine: QStats;
  readonly leafOpp: QStats;
  readonly candMin: readonly number[];
  readonly candMax: readonly number[];
  readonly candMean: readonly number[];
  readonly terminalWorlds: readonly number[];
  readonly maxPly: readonly number[];
}

function collectSearchProbe(collector: GameProbeCollector, decision: DanZeroSearchResult): void {
  const stats = decision.stats;
  const counts = stats.candidateCounts;
  if (!counts || counts.length === 0) return;
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let sum = 0;
  for (const value of counts) {
    if (value < min) min = value;
    if (value > max) max = value;
    sum += value;
  }
  collector.candMin.push(min);
  collector.candMax.push(max);
  collector.candMean.push(sum / counts.length);
  let terminalWorlds = 0;
  for (const value of stats.candidateTerminalWorlds ?? []) terminalWorlds += value;
  collector.terminalWorlds.push(terminalWorlds);
  if (terminalWorlds > 0) collector.terminalDecisions += 1;
  collector.terminalLeaves += stats.terminalLeaves ?? 0;
  const ply = stats.maxPly ?? 0;
  collector.maxPly.push(ply);
  if (ply > collector.maxPlyMax) collector.maxPlyMax = ply;
  collector.qParts.push(stats.qStats ?? emptyQStats());
  collector.mineParts.push(stats.leafQBySide?.mine ?? emptyQStats());
  collector.oppParts.push(stats.leafQBySide?.opp ?? emptyQStats());
  collector.fullDecisions += 1;
  if (stats.changedFromNnTop1) collector.overridden += 1;
  if (stats.rollout) {
    collector.rolloutDecisions += 1;
    if (stats.rollout.committed) collector.rolloutCommitted += 1;
  }
}

function finalizeProbe(collector: GameProbeCollector): ProbeGameData {
  return {
    fullDecisions: collector.fullDecisions,
    overridden: collector.overridden,
    rolloutDecisions: collector.rolloutDecisions,
    rolloutCommitted: collector.rolloutCommitted,
    terminalDecisions: collector.terminalDecisions,
    terminalLeaves: collector.terminalLeaves,
    maxPlyMax: collector.maxPlyMax,
    qStats: mergeQStats(...collector.qParts),
    leafMine: mergeQStats(...collector.mineParts),
    leafOpp: mergeQStats(...collector.oppParts),
    candMin: collector.candMin,
    candMax: collector.candMax,
    candMean: collector.candMean,
    terminalWorlds: collector.terminalWorlds,
    maxPly: collector.maxPly,
  };
}

export function emptyModes(): ModeCounter {
  return { shortcut: 0, quick: 0, full: 0, fullWorlds: 0, fullNodes: 0 };
}

export interface SideTotals {
  wins: number;
  netSum: number;
  decisionCalls: number;
  decisionMs: number;
}

export interface MatchStats {
  games: number;
  newMaster: SideTotals;
  oldMaster: SideTotals;
  modes: ModeCounter;
}

export function emptySide(): SideTotals {
  return { wins: 0, netSum: 0, decisionCalls: 0, decisionMs: 0 };
}

export function emptyStats(): MatchStats {
  return { games: 0, newMaster: emptySide(), oldMaster: emptySide(), modes: emptyModes() };
}

// ---------------------------------------------------------------------------
// 对局日志行为体检：同花顺炸队友 / 开局乱甩炸弹
// ---------------------------------------------------------------------------

export type Phase = 'opening' | 'midgame' | 'endgame';

export interface ViolationCounts {
  plays: number;
  bombOverPartner: number;
  straightFlushOverPartner: number;
  bombOverPartnerFinisher: number;
  bombOverPartnerNonFinisher: number;
  bombOverPartnerByPhase: Record<Phase, number>;
  bombsByPhase: Record<Phase, number>;
  bombLeadsByPhase: Record<Phase, number>;
}

export function emptyViolations(): ViolationCounts {
  return {
    plays: 0,
    bombOverPartner: 0,
    straightFlushOverPartner: 0,
    bombOverPartnerFinisher: 0,
    bombOverPartnerNonFinisher: 0,
    bombOverPartnerByPhase: { opening: 0, midgame: 0, endgame: 0 },
    bombsByPhase: { opening: 0, midgame: 0, endgame: 0 },
    bombLeadsByPhase: { opening: 0, midgame: 0, endgame: 0 },
  };
}

export function addViolations(target: ViolationCounts, source: ViolationCounts): void {
  target.plays += source.plays;
  target.bombOverPartner += source.bombOverPartner;
  target.straightFlushOverPartner += source.straightFlushOverPartner;
  target.bombOverPartnerFinisher += source.bombOverPartnerFinisher;
  target.bombOverPartnerNonFinisher += source.bombOverPartnerNonFinisher;
  for (const phase of ['opening', 'midgame', 'endgame'] as const) {
    target.bombOverPartnerByPhase[phase] += source.bombOverPartnerByPhase[phase];
    target.bombsByPhase[phase] += source.bombsByPhase[phase];
    target.bombLeadsByPhase[phase] += source.bombLeadsByPhase[phase];
  }
}

/**
 * 阶段口径（按「该手牌打出前」的四家余牌合计与最小余牌判定）：
 * - 开局 opening：合计余牌 > 84（全场已出 < 24 张）；
 * - 残局 endgame：合计余牌 ≤ 30 或任一家 ≤ 10 张；
 * - 其余为中期 midgame。
 */
export function phaseOf(totalBefore: number, minBefore: number): Phase {
  if (totalBefore <= 30 || minBefore <= 10) return 'endgame';
  if (totalBefore > 84) return 'opening';
  return 'midgame';
}

/** 扫描一局出牌记录（相对座位，base 位为 0），累计指定座位集合的违规计数 */
export function collectViolations(
  records: readonly PlayRecord[],
  masterSeats: readonly Seat[],
): ViolationCounts {
  const out = emptyViolations();
  const remaining: Record<Seat, number> = { 0: 27, 1: 27, 2: 27, 3: 27 };
  let lastPlaySeat: Seat | null = null;
  for (const record of records) {
    if (record.combo === null) continue;
    const totalBefore = remaining[0] + remaining[1] + remaining[2] + remaining[3];
    const minBefore = Math.min(remaining[0], remaining[1], remaining[2], remaining[3]);
    const phase = phaseOf(totalBefore, minBefore);
    const combo = record.combo;
    if (masterSeats.includes(record.seat)) {
      out.plays += 1;
      const isBomb = isBombClass(combo);
      if (isBomb) {
        out.bombsByPhase[phase] += 1;
        if (record.leading) out.bombLeadsByPhase[phase] += 1;
      }
      const partner: Seat = ((record.seat + 2) % 4) as Seat;
      if (!record.leading && lastPlaySeat === partner && isBomb) {
        out.bombOverPartner += 1;
        out.bombOverPartnerByPhase[phase] += 1;
        if (combo.type === 'straightFlush') out.straightFlushOverPartner += 1;
        if (record.remaining === 0) out.bombOverPartnerFinisher += 1;
        else out.bombOverPartnerNonFinisher += 1;
      }
    }
    lastPlaySeat = record.seat;
    remaining[record.seat] = record.remaining;
  }
  return out;
}


// ---------------------------------------------------------------------------
// 资源加载与单局执行
// ---------------------------------------------------------------------------

export interface DuelAssets {
  readonly model: DanZeroModel;
  /** Phase 8：旧大师臂专用模型（MASTER_DUEL_OLD_WEIGHTS；缺省 = 与 model 相同） */
  readonly oldModel?: DanZeroModel;
  /** 双方共用的 ai_v2 困难档配置（进还贡 / 回退 / Belief 参数） */
  readonly duelConfig: AIConfig;
}

/** 旧大师臂模型（缺省同新大师臂模型） */
function oldArmModel(assets: DuelAssets): DanZeroModel {
  return assets.oldModel ?? assets.model;
}

/** 进程内共享的整场权益表（单局基准 newMasterEquity=true 时使用） */
let duelEquityTable: MatchEquityTable | null = null;
function duelSharedEquityTable(): MatchEquityTable {
  if (duelEquityTable === null) duelEquityTable = createMatchEquityTable();
  return duelEquityTable;
}

function loadModelFrom(path: string, useWasm: boolean): DanZeroModel {
  const bytes = readFileSync(path);
  // Phase 6/7 基准加速：MASTER_DUEL_WASM=1 → 走 WASM SIMD 内核（缺省仍为 js，历史结果不变）
  if (useWasm) {
    const kernelBytes = readFileSync(resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm'));
    const kernel = DanZeroWasmKernel.tryInstantiate(kernelBytes, bytes);
    if (kernel) return new DanZeroModel(bytes, { backend: 'wasm', wasmKernel: kernel });
  }
  return new DanZeroModel(bytes);
}

function weightsPathFromEnv(name: string): string {
  const raw = process.env[name];
  return raw && raw.trim() !== '' ? resolve(process.cwd(), raw) : WEIGHTS_PATH;
}

export function loadDuelAssets(): DuelAssets {
  const tunedBase = loadAIConfig(readFileSync(TUNED_JSON_PATH, 'utf8'));
  const duelConfig = configForDifficulty('hard', tunedBase) as AIConfig;
  const useWasm = process.env.MASTER_DUEL_WASM === '1';
  // Phase 8：MASTER_DUEL_WEIGHTS = 新大师臂权重（低秩/量化重建）；MASTER_DUEL_OLD_WEIGHTS = 旧大师臂权重
  // （缺省均为原版权重 → 历史结果不变）
  const newPath = weightsPathFromEnv('MASTER_DUEL_WEIGHTS');
  const oldPath = weightsPathFromEnv('MASTER_DUEL_OLD_WEIGHTS');
  const model = loadModelFrom(newPath, useWasm);
  const oldModel = oldPath === newPath ? undefined : loadModelFrom(oldPath, useWasm);
  return { model, oldModel, duelConfig };
}

/** 全局动作序号计数器（用于给改判点定位 playHistory 下标） */
export interface ActionSeqCounter {
  count: number;
}

/** 仅包裹 chooseAction 计时（可选：共享动作序号计数） */
export function timedAgent(agent: Agent, timer: SideTiming, seq?: ActionSeqCounter): Agent {
  return {
    name: agent.name,
    chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
      const startedAt = performance.now();
      const action = agent.chooseAction(observation, legal, canPass);
      timer.ms += performance.now() - startedAt;
      timer.calls += 1;
      if (seq) seq.count += 1;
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

/**
 * 包裹 DanZeroSearchAgent：计时 + 决策模式/搜索统计 + E2 探针 + 改判点记录（供 Referee 分叉）。
 */
export function timedSearchAgent(
  agent: SearchAgentLike,
  timer: SideTiming,
  modes: ModeCounter,
  options: {
    readonly seq?: ActionSeqCounter;
    readonly probe?: GameProbeCollector | null;
    readonly forks?: RefereeFork[] | null;
  } = {},
): Agent {
  const { seq, probe, forks } = options;
  return {
    name: agent.name,
    chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
      const recordIndex = seq ? seq.count : -1;
      const startedAt = performance.now();
      const action = agent.chooseAction(observation, legal, canPass);
      timer.ms += performance.now() - startedAt;
      timer.calls += 1;
      const decision = agent.lastDecision;
      if (decision !== null) {
        modes[decision.mode] += 1;
        if (decision.mode === 'full') {
          modes.fullWorlds += decision.stats.sampledWorlds;
          modes.fullNodes += decision.stats.exploredNodes;
          if (probe) collectSearchProbe(probe, decision);
          const nnTop1 = decision.stats.nnTop1Action;
          if (
            forks &&
            decision.stats.changedFromNnTop1 &&
            nnTop1 !== undefined &&
            nnTop1 !== null &&
            recordIndex >= 0
          ) {
            forks.push({ recordIndex, chosen: action, nnTop1 });
          }
        }
      }
      if (seq) seq.count += 1;
      return action;
    },
    chooseTribute(observation: Observation, options2: readonly Card[]): Card {
      return agent.chooseTribute(observation, options2);
    },
    chooseReturn(observation: Observation, options2: readonly Card[]): Card {
      return agent.chooseReturn(observation, options2);
    },
  };
}

/** 单局结果（可跨 worker 结构化克隆，主线程按此聚合） */
/** 单局过程记录（recordGames=true 时挂在 GameOutcome.record；与整场 RoundRecord 同构，便于共用分析脚本） */
export interface DuelGameRecord {
  readonly dealIndex: number;
  readonly roundIndex: number;
  readonly level: string;
  readonly firstLead: string;
  /** 本局新大师相对座位（0/2 或 1/3） */
  readonly newMasterSeats: readonly number[];
  /** 初始手牌（牌 id） */
  readonly hands: Readonly<Record<string, readonly string[]>>;
  readonly events: readonly {
    /** 绝对方位名 north/east/south/west */
    readonly seat: string;
    /** null = pass */
    readonly action: null | {
      readonly type: string;
      readonly key: number;
      readonly size: number;
      readonly cards: readonly string[];
    };
    readonly remaining: number;
    readonly leading: boolean;
  }[];
  readonly result: {
    readonly winningTeam: string;
    readonly upgrade: number;
    readonly first: string;
    readonly second: string;
    readonly third: string | null;
    readonly fourth: string | null;
    readonly isDoubleDown: boolean;
    readonly nextLevel: string;
    readonly teamLevelsAfter: { readonly northSouth: string; readonly eastWest: string };
  };
  readonly newWon: boolean;
}

export interface GameOutcome {
  readonly dealIndex: number;
  readonly roundIndex: number;
  readonly newWon: boolean;
  readonly upgrade: 1 | 2 | 3;
  readonly newTimer: SideTiming;
  readonly oldTimer: SideTiming;
  readonly newModes: ModeCounter;
  readonly newViolations: ViolationCounts;
  readonly oldViolations: ViolationCounts;
  /** E2 搜索探针（collectProbe=false 时缺省） */
  readonly probe?: ProbeGameData;
  /** E2 改判裁判：本局改判点的 refDelta 列表（未启用/无改判时缺省） */
  readonly refereeDeltas?: readonly number[];
  /** E2c Q 校准样本（qCalibration=true 时提供） */
  readonly qCalib?: QCalibData;
  /** 过程记录（config.recordGames=true 时提供） */
  readonly record?: DuelGameRecord;
}

/** 跑一局并返回结构化结果（进度 / 统计全部在主线程聚合） */
export function runDuelGame(
  deal: TuneDeal,
  dealIndex: number,
  roundIndex: number,
  config: DuelConfig,
  assets: DuelAssets,
): GameOutcome {
  const matchup = ROUND_MATCHUPS[roundIndex];
  const newSeats = matchup.newMasterSeats;
  const oldSeats = ([0, 1, 2, 3] as Seat[]).filter((seat) => !newSeats.includes(seat));
  const newTimer: SideTiming = { calls: 0, ms: 0 };
  const oldTimer: SideTiming = { calls: 0, ms: 0 };
  const newModes = emptyModes();
  const oldVsOld = config.oldVsOld;
  const seq: ActionSeqCounter = { count: 0 };
  const probeCollector = config.collectProbe === false ? null : newProbeCollector();
  const forks: RefereeFork[] = [];
  const qSink: QProbeSink | null = config.qCalibration ? { samples: [] } : null;
  const oldArmModes = emptyModes(); // E4：第二臂用 search(forceQuick) 时的模式计数（不参与汇总）
  const makeAgent = (seat: Seat): Agent => {
    let agent: Agent;
    let qFlag: boolean | undefined;
    if (newSeats.includes(seat)) {
      if (oldVsOld) {
        // D1 口径影响评估：两端都是旧大师（纯 argmax），只是编码口径不同
        qFlag = oldVsOld.firstUseMinusOneForPassOnly;
        agent = timedAgent(
          new DanZeroAgent({
            model: assets.model,
            config: assets.duelConfig,
            useMinusOneForPassOnly: qFlag,
            name: `old-first-${seat}`,
          }),
          newTimer,
          seq,
        );
      } else {
        qFlag = config.newMasterUseMinusOneForPassOnly;
        const searchAgent: SearchAgentLike =
          config.oracle === true
            ? new OracleSearchAgent({
                model: assets.model,
                config: assets.duelConfig,
                tier: config.newMasterTier,
                triggerMode: config.newMasterTrigger,
                params: config.newMasterParams,
                useMinusOneForPassOnly: qFlag,
                seat,
                dealHands: deal.hands,
                name: `oracle-${seat}`,
              })
            : new DanZeroSearchAgent({
                model: assets.model,
                config: assets.duelConfig,
                tier: config.newMasterTier,
                triggerMode: config.newMasterTrigger,
                params: config.newMasterParams,
                useMinusOneForPassOnly: qFlag,
                forceQuick: config.newMasterForceQuick === true,
                matchEquityTable: config.newMasterEquity === true ? duelSharedEquityTable() : null,
                adaptiveCompute: config.newMasterAdaptive === true,
                name: `new-master-${seat}`,
              });
        agent = timedSearchAgent(searchAgent, newTimer, newModes, {
          seq,
          probe: probeCollector,
          forks,
        });
      }
    } else {
      qFlag = oldVsOld
        ? oldVsOld.secondUseMinusOneForPassOnly
        : config.oldMasterUseMinusOneForPassOnly;
      if (config.oldMasterExpert === true) {
        // 新大师 vs 困难档 Expert（ai_v2 困难档启发式，与 danzeroVsExpertBenchmark 同一对手）
        agent = timedAgent(
          new HeuristicAgent({ config: assets.duelConfig, name: `expert-${seat}` }),
          oldTimer,
          seq,
        );
      } else if (config.oldMasterForceQuick === true) {
        // E4：第二臂 = DanZeroSearchAgent(forceQuick)（旧大师 + H6/H7）
        agent = timedSearchAgent(
          new DanZeroSearchAgent({
            model: oldArmModel(assets),
            config: assets.duelConfig,
            tier: config.newMasterTier,
            triggerMode: config.newMasterTrigger,
            params: config.newMasterParams,
            useMinusOneForPassOnly: qFlag,
            forceQuick: true,
            name: `oldH-${seat}`,
          }),
          oldTimer,
          oldArmModes,
          { seq },
        );
      } else {
        agent = timedAgent(
          new DanZeroAgent({
            model: oldArmModel(assets),
            config: assets.duelConfig,
            useMinusOneForPassOnly: qFlag,
            name: `old-master-${seat}`,
          }),
          oldTimer,
          seq,
        );
      }
    }
    if (qSink) return wrapAgentWithQProbe(agent, seat, assets.model, qFlag, qSink);
    return agent;
  };
  const agents: Record<Seat, Agent> = {
    0: makeAgent(0),
    1: makeAgent(1),
    2: makeAgent(2),
    3: makeAgent(3),
  };
  const outcome = playRound(
    { level: deal.level, roundNumber: 1, hands: deal.hands, firstLead: deal.firstLead },
    agents,
  );
  const newWon = newSeats.includes(outcome.ranking.first);

  // E2 改判裁判（基准侧；抽样 & 上限控制成本）
  let refereeDeltas: number[] | undefined;
  const refereeMax = config.refereeMaxPerGame ?? 0;
  const refereeEvery = Math.max(1, Math.trunc(config.refereeEveryNthDeal ?? 1));
  if (refereeMax > 0 && forks.length > 0 && dealIndex % refereeEvery === 0) {
    const ctx: RefereeContext = {
      model: oldArmModel(assets),
      config: assets.duelConfig,
      armSeats: newSeats,
      useMinusOneForPassOnly: config.newMasterUseMinusOneForPassOnly,
    };
    const deltas: number[] = [];
    for (const fork of forks.slice(0, refereeMax)) {
      const delta = judgeFork(deal, outcome.playHistory, fork, ctx);
      if (delta !== null) deltas.push(delta);
    }
    refereeDeltas = deltas;
  }

  // E2c Q 校准：把每个决策的符号升级分（该座位所在队胜 +upgrade / 负 −upgrade）与 Q 对齐
  let qCalib: QCalibData | undefined;
  if (qSink && qSink.samples.length > 0) {
    const winnerParity = outcome.ranking.first % 2;
    const maxQ: number[] = [];
    const chosenQ: number[] = [];
    const realized: number[] = [];
    const seatArr: number[] = [];
    for (const sample of qSink.samples) {
      maxQ.push(sample.maxQ);
      chosenQ.push(sample.chosenQ);
      realized.push(sample.seat % 2 === winnerParity ? outcome.ranking.upgrade : -outcome.ranking.upgrade);
      seatArr.push(sample.seat);
    }
    qCalib = { maxQ, chosenQ, realized, seat: seatArr };
  }

  let record: DuelGameRecord | undefined;
  if (config.recordGames === true) {
    const res = outcome.result;
    record = {
      dealIndex,
      roundIndex,
      level: String(deal.level),
      firstLead: String(deal.firstLead),
      newMasterSeats: newSeats.slice(),
      hands: {
        north: deal.hands.north.map((c) => c.id),
        east: deal.hands.east.map((c) => c.id),
        south: deal.hands.south.map((c) => c.id),
        west: deal.hands.west.map((c) => c.id),
      },
      events: outcome.playHistory.map((rec) => ({
        seat: engineSeatOf(rec.seat, 'north'),
        action:
          rec.combo === null
            ? null
            : {
                type: rec.combo.type,
                key: rec.combo.key,
                size: rec.combo.size,
                cards: rec.combo.cards.map((card) => card.id),
              },
        remaining: rec.remaining,
        leading: rec.leading,
      })),
      result: {
        winningTeam: String(res.winningTeam),
        upgrade: res.upgrade,
        first: String(res.first),
        second: String(res.second),
        third: res.third === null ? null : String(res.third),
        fourth: res.fourth === null ? null : String(res.fourth),
        isDoubleDown: res.isDoubleDown,
        nextLevel: String(res.nextLevel),
        teamLevelsAfter: {
          northSouth: String(res.teamLevelsAfter.northSouth),
          eastWest: String(res.teamLevelsAfter.eastWest),
        },
      },
      newWon,
    };
  }

  return {
    dealIndex,
    roundIndex,
    newWon,
    upgrade: outcome.ranking.upgrade,
    newTimer,
    oldTimer,
    newModes,
    newViolations: collectViolations(outcome.playHistory, newSeats),
    oldViolations: collectViolations(outcome.playHistory, oldSeats),
    probe: probeCollector ? finalizeProbe(probeCollector) : undefined,
    refereeDeltas,
    qCalib,
    ...(record !== undefined ? { record } : {}),
  };
}

/** 跑一副牌的两局（对调座位），供串行 / worker 调用 */
export function runDuelDeal(
  deal: TuneDeal,
  dealIndex: number,
  config: DuelConfig,
  assets: DuelAssets,
): GameOutcome[] {
  return ROUND_MATCHUPS.map((_, roundIndex) =>
    runDuelGame(deal, dealIndex, roundIndex, config, assets),
  );
}


// ---------------------------------------------------------------------------
// 聚合与报表
// ---------------------------------------------------------------------------

/** 数值分布（E2 探针用） */
export interface ValueDistribution {
  readonly n: number;
  readonly min: number;
  readonly mean: number;
  readonly p50: number;
  readonly p90: number;
  readonly max: number;
}

export function distributionOf(values: readonly number[]): ValueDistribution {
  if (values.length === 0) return { n: 0, min: 0, mean: 0, p50: 0, p90: 0, max: 0 };
  const sorted = [...values].sort((a, b) => a - b);
  const pick = (p: number): number => {
    const idx = (sorted.length - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sorted[lo];
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  };
  const sum = sorted.reduce((a, b) => a + b, 0);
  return {
    n: sorted.length,
    min: sorted[0],
    mean: sum / sorted.length,
    p50: pick(0.5),
    p90: pick(0.9),
    max: sorted[sorted.length - 1],
  };
}

/** E2 探针汇总 */
export interface ProbeSummary {
  readonly fullDecisions: number;
  readonly overridden: number;
  readonly overrideRate: number;
  /** Phase 7：rollout 层执行次数 / 提交改判次数 / 提交率 */
  readonly rolloutDecisions: number;
  readonly rolloutCommitted: number;
  readonly rolloutCommitRate: number;
  readonly terminalDecisions: number;
  readonly terminalDecisionRate: number;
  readonly terminalLeaves: number;
  readonly maxPlyMax: number;
  readonly candMin: ValueDistribution;
  readonly candMax: ValueDistribution;
  readonly candMean: ValueDistribution;
  readonly terminalWorlds: ValueDistribution;
  readonly maxPly: ValueDistribution;
  readonly qStats: QStats;
  readonly leafMine: QStats;
  readonly leafOpp: QStats;
}

function summarizeProbe(outcomes: readonly GameOutcome[]): ProbeSummary {
  let fullDecisions = 0;
  let overridden = 0;
  let rolloutDecisions = 0;
  let rolloutCommitted = 0;
  let terminalDecisions = 0;
  let terminalLeaves = 0;
  let maxPlyMax = 0;
  const qParts: QStats[] = [];
  const mineParts: QStats[] = [];
  const oppParts: QStats[] = [];
  const candMin: number[] = [];
  const candMax: number[] = [];
  const candMean: number[] = [];
  const terminalWorlds: number[] = [];
  const maxPly: number[] = [];
  for (const outcome of outcomes) {
    const probe = outcome.probe;
    if (!probe) continue;
    fullDecisions += probe.fullDecisions;
    overridden += probe.overridden;
    rolloutDecisions += probe.rolloutDecisions ?? 0;
    rolloutCommitted += probe.rolloutCommitted ?? 0;
    terminalDecisions += probe.terminalDecisions;
    terminalLeaves += probe.terminalLeaves;
    if (probe.maxPlyMax > maxPlyMax) maxPlyMax = probe.maxPlyMax;
    qParts.push(probe.qStats);
    mineParts.push(probe.leafMine);
    oppParts.push(probe.leafOpp);
    for (const v of probe.candMin) candMin.push(v);
    for (const v of probe.candMax) candMax.push(v);
    for (const v of probe.candMean) candMean.push(v);
    for (const v of probe.terminalWorlds) terminalWorlds.push(v);
    for (const v of probe.maxPly) maxPly.push(v);
  }
  return {
    fullDecisions,
    overridden,
    overrideRate: fullDecisions === 0 ? 0 : overridden / fullDecisions,
    rolloutDecisions,
    rolloutCommitted,
    rolloutCommitRate: rolloutDecisions === 0 ? 0 : rolloutCommitted / rolloutDecisions,
    terminalDecisions,
    terminalDecisionRate: fullDecisions === 0 ? 0 : terminalDecisions / fullDecisions,
    terminalLeaves,
    maxPlyMax,
    candMin: distributionOf(candMin),
    candMax: distributionOf(candMax),
    candMean: distributionOf(candMean),
    terminalWorlds: distributionOf(terminalWorlds),
    maxPly: distributionOf(maxPly),
    qStats: mergeQStats(...qParts),
    leafMine: mergeQStats(...mineParts),
    leafOpp: mergeQStats(...oppParts),
  };
}

export interface DuelSummary {
  readonly perRound: readonly MatchStats[];
  readonly total: MatchStats;
  readonly newViolations: ViolationCounts;
  readonly oldViolations: ViolationCounts;
  readonly probe: ProbeSummary;
  readonly referee: RefereeSummary;
}

/** 把任意顺序的单局结果聚合为分轮 / 总计统计（顺序无关，便于多核并行汇总） */
export function summarizeOutcomes(outcomes: readonly GameOutcome[]): DuelSummary {
  const perRound = ROUND_MATCHUPS.map(() => emptyStats());
  const total = emptyStats();
  const newViolations = emptyViolations();
  const oldViolations = emptyViolations();
  const refByDeal = new Map<number, number[]>();
  for (const outcome of outcomes) {
    const net = outcome.newWon ? outcome.upgrade : -outcome.upgrade;
    addViolations(newViolations, outcome.newViolations);
    addViolations(oldViolations, outcome.oldViolations);
    if (outcome.refereeDeltas && outcome.refereeDeltas.length > 0) {
      const list = refByDeal.get(outcome.dealIndex) ?? [];
      for (const delta of outcome.refereeDeltas) list.push(delta);
      refByDeal.set(outcome.dealIndex, list);
    }
    for (const stats of [perRound[outcome.roundIndex], total]) {
      stats.games += 1;
      if (outcome.newWon) stats.newMaster.wins += 1;
      else stats.oldMaster.wins += 1;
      stats.newMaster.netSum += net;
      stats.oldMaster.netSum -= net;
      stats.newMaster.decisionCalls += outcome.newTimer.calls;
      stats.newMaster.decisionMs += outcome.newTimer.ms;
      stats.oldMaster.decisionCalls += outcome.oldTimer.calls;
      stats.oldMaster.decisionMs += outcome.oldTimer.ms;
      stats.modes.shortcut += outcome.newModes.shortcut;
      stats.modes.quick += outcome.newModes.quick;
      stats.modes.full += outcome.newModes.full;
      stats.modes.fullWorlds += outcome.newModes.fullWorlds;
      stats.modes.fullNodes += outcome.newModes.fullNodes;
    }
  }
  return {
    perRound,
    total,
    newViolations,
    oldViolations,
    probe: summarizeProbe(outcomes),
    referee: summarizeReferee([...refByDeal.values()]),
  };
}

export function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function signed(value: number, digits = 3): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
}

/** 正态近似 95% 置信区间（与既有 danzeroVsExpertBenchmark 口径一致） */
export function ci95(rate: number, n: number): readonly [number, number] {
  if (n === 0) return [0, 0];
  const se = Math.sqrt((rate * (1 - rate)) / n);
  return [Math.max(0, rate - 1.96 * se), Math.min(1, rate + 1.96 * se)];
}

export function avgDecisionMs(side: SideTotals): number {
  return side.decisionCalls === 0 ? 0 : side.decisionMs / side.decisionCalls;
}

export interface ArmLabels {
  readonly first: string;
  readonly second: string;
}

const DEFAULT_ARM_LABELS: ArmLabels = {
  first: '新大师（DanZero+树搜索）',
  second: '旧大师（纯 DanZero）',
};

export function describeStats(
  label: string,
  stats: MatchStats,
  labels: ArmLabels = DEFAULT_ARM_LABELS,
): string {
  const n = Math.max(1, stats.games);
  const newRate = stats.newMaster.wins / n;
  const oldRate = stats.oldMaster.wins / n;
  const [nLow, nHigh] = ci95(newRate, n);
  const [oLow, oHigh] = ci95(oldRate, n);
  const newMs = avgDecisionMs(stats.newMaster);
  const oldMs = avgDecisionMs(stats.oldMaster);
  const ratio = oldMs > 0 ? newMs / oldMs : 0;
  const totalDecisions = Math.max(1, stats.newMaster.decisionCalls);
  const { modes } = stats;
  const totalModes = modes.shortcut + modes.quick + modes.full;
  const lines = [
    `【${label}】共 ${stats.games} 局`,
    `  ${labels.first}：胜 ${stats.newMaster.wins} 局，胜率 ${pct(newRate)}，95% CI [${pct(nLow)}, ${pct(nHigh)}]，平均每局净升级分 ${signed(stats.newMaster.netSum / n)}`,
    `  ${labels.second}：胜 ${stats.oldMaster.wins} 局，胜率 ${pct(oldRate)}，95% CI [${pct(oLow)}, ${pct(oHigh)}]，平均每局净升级分 ${signed(stats.oldMaster.netSum / n)}`,
    `  单步决策平均耗时：${labels.first} ${newMs.toFixed(2)} ms（${stats.newMaster.decisionCalls} 步） vs ${labels.second} ${oldMs.toFixed(2)} ms（${stats.oldMaster.decisionCalls} 步） → 前者是后者的 ${ratio.toFixed(2)}×`,
  ];
  if (totalModes > 0) {
    const fullShare = ((modes.full / totalDecisions) * 100).toFixed(1);
    const fullWorlds = modes.full === 0 ? 0 : modes.fullWorlds / modes.full;
    const fullNodes = modes.full === 0 ? 0 : modes.fullNodes / modes.full;
    lines.push(
      `  新大师决策模式：短路 ${modes.shortcut} / 单步直觉 ${modes.quick} / 跑满搜索 ${modes.full}（full 占 ${fullShare}%，full 平均采样世界 ${fullWorlds.toFixed(1)}、平均探索节点 ${fullNodes.toFixed(1)}）`,
    );
  }
  return lines.join('\n');
}

export function formatViolations(
  games: number,
  newMaster: ViolationCounts,
  oldMaster: ViolationCounts,
  labels: ArmLabels = DEFAULT_ARM_LABELS,
): string {
  const denom = Math.max(1, games);
  const per100 = (count: number): string => ((count / denom) * 100).toFixed(1);
  const line = (label: string, pick: (v: ViolationCounts) => number): string => {
    const n = pick(newMaster);
    const o = pick(oldMaster);
    return `  ${label}：${labels.first} ${n} 次（${per100(n)}/百局） vs ${labels.second} ${o} 次（${per100(o)}/百局）`;
  };
  return [
    '【对局日志行为体检】阶段口径：开局 = 出牌前四家合计余牌 > 84（已出 < 24 张）；残局 = 合计 ≤ 30 或任一家 ≤ 10；其余为中期',
    line('总出牌手数（分母）', (v) => v.plays),
    line('同花顺压队友（炸队友·同花顺口径）', (v) => v.straightFlushOverPartner),
    line('炸弹类压队友（含同花顺/天王炸）', (v) => v.bombOverPartner),
    line('  ├ 其中：一手走完收尾（H1 豁免）', (v) => v.bombOverPartnerFinisher),
    line('  ├ 其中：非收尾炸队友（负收益动作）', (v) => v.bombOverPartnerNonFinisher),
    line('  ├ 开局阶段炸弹压队友', (v) => v.bombOverPartnerByPhase.opening),
    line('  ├ 中期阶段炸弹压队友', (v) => v.bombOverPartnerByPhase.midgame),
    line('  └ 残局阶段炸弹压队友', (v) => v.bombOverPartnerByPhase.endgame),
    line('开局炸弹类出牌（含领出与跟牌）', (v) => v.bombsByPhase.opening),
    line('开局炸弹类领出（乱甩炸弹）', (v) => v.bombLeadsByPhase.opening),
    line('中期炸弹类出牌（参考）', (v) => v.bombsByPhase.midgame),
    line('残局炸弹类出牌（参考）', (v) => v.bombsByPhase.endgame),
  ].join('\n');
}

/** 生成「按副数发牌」的对局牌局列表（与既有基准共用同一牌序） */
export function duelDeals(config: DuelConfig): TuneDeal[] {
  return makeDeals(config.dealCount, config.seedBase);
}


function fmtNum(value: number, digits = 2): string {
  return Number.isFinite(value) ? value.toFixed(digits) : 'NaN';
}

function fmtQ(q: QStats): string {
  if (q.count === 0) return 'n=0';
  return `n=${q.count} min=${q.min.toFixed(2)} max=${q.max.toFixed(2)} mean=${(q.sum / q.count).toFixed(2)}`;
}

/** E2 探针报表 */
export function formatProbeSummary(p: ProbeSummary): string {
  if (p.fullDecisions === 0) return '【E2 搜索探针】无 full 决策（或未收集）';
  const dist = (label: string, d: ValueDistribution): string =>
    `  ${label}: n=${d.n} min=${fmtNum(d.min)} p50=${fmtNum(d.p50)} p90=${fmtNum(d.p90)} max=${fmtNum(d.max)} mean=${fmtNum(d.mean)}`;
  return [
    `【E2 搜索探针（full 决策）】${p.fullDecisions} 次；改判 ${p.overridden}（${pct(p.overrideRate)}）；含终局命中 ${p.terminalDecisions} 次（${pct(p.terminalDecisionRate)}）；终局叶子 ${p.terminalLeaves} 次；maxPly=${p.maxPlyMax}`,
    dist('每决策·候选完成世界数(min)', p.candMin),
    dist('每决策·候选完成世界数(max)', p.candMax),
    dist('每决策·候选完成世界数(mean)', p.candMean),
    dist('每决策·终局世界总数', p.terminalWorlds),
    dist('每决策·最大 ply', p.maxPly),
    `  Q（全部前向）: ${fmtQ(p.qStats)}`,
    `  叶子 maxQ（我方动作者）: ${fmtQ(p.leafMine)}`,
    `  叶子 maxQ（敌方动作者）: ${fmtQ(p.leafOpp)}`,
  ].join('\n');
}

/** E2 改判裁判报表 */
export function formatRefereeSummary(r: RefereeSummary): string {
  if (r.samples === 0) return '【E2 改判裁判】无样本（未启用或本批无改判点）';
  return [
    `【E2 改判裁判（真实手牌分叉 → 四家 argmax 续打）】样本 ${r.samples}（无效 ${r.invalid}）`,
    `  refDelta = value(选中) − value(NN top1)：mean=${r.meanDelta.toFixed(3)}，95% CI [${r.ciLow.toFixed(3)}, ${r.ciHigh.toFixed(3)}]（按副聚类）`,
    `  改判结果：正 ${r.positive} / 零 ${r.zero} / 负 ${r.negative} → 正确率 ${pct(r.correctRate)}`,
  ].join('\n');
}

