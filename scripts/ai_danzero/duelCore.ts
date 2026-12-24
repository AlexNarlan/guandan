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
import type {
  DanZeroDepthTier,
  DanZeroSearchParameters,
  DanZeroTriggerMode,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { isBombClass } from '../../src/core/ai_v2/adapter';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import { playRound } from '../../src/core/ai_v2/harness';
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
  /** 双方共用的 ai_v2 困难档配置（进还贡 / 回退 / Belief 参数） */
  readonly duelConfig: AIConfig;
}

export function loadDuelAssets(): DuelAssets {
  const tunedBase = loadAIConfig(readFileSync(TUNED_JSON_PATH, 'utf8'));
  const duelConfig = configForDifficulty('hard', tunedBase) as AIConfig;
  const model = new DanZeroModel(readFileSync(WEIGHTS_PATH));
  return { model, duelConfig };
}

/** 仅包裹 chooseAction 计时 */
export function timedAgent(agent: Agent, timer: SideTiming): Agent {
  return {
    name: agent.name,
    chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
      const startedAt = performance.now();
      const action = agent.chooseAction(observation, legal, canPass);
      timer.ms += performance.now() - startedAt;
      timer.calls += 1;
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

/** 包裹 DanZeroSearchAgent：计时 + 记录每次决策的引擎模式与搜索统计 */
export function timedSearchAgent(
  agent: DanZeroSearchAgent,
  timer: SideTiming,
  modes: ModeCounter,
): Agent {
  return {
    name: agent.name,
    chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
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
        }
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

/** 单局结果（可跨 worker 结构化克隆，主线程按此聚合） */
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
  const makeAgent = (seat: Seat): Agent => {
    if (newSeats.includes(seat)) {
      if (oldVsOld) {
        // D1 口径影响评估：两端都是旧大师（纯 argmax），只是编码口径不同
        return timedAgent(
          new DanZeroAgent({
            model: assets.model,
            config: assets.duelConfig,
            useMinusOneForPassOnly: oldVsOld.firstUseMinusOneForPassOnly,
            name: `old-first-${seat}`,
          }),
          newTimer,
        );
      }
      return timedSearchAgent(
        new DanZeroSearchAgent({
          model: assets.model,
          config: assets.duelConfig,
          tier: config.newMasterTier,
          triggerMode: config.newMasterTrigger,
          params: config.newMasterParams,
          useMinusOneForPassOnly: config.newMasterUseMinusOneForPassOnly,
          name: `new-master-${seat}`,
        }),
        newTimer,
        newModes,
      );
    }
    return timedAgent(
      new DanZeroAgent({
        model: assets.model,
        config: assets.duelConfig,
        useMinusOneForPassOnly: oldVsOld
          ? oldVsOld.secondUseMinusOneForPassOnly
          : config.oldMasterUseMinusOneForPassOnly,
        name: `old-master-${seat}`,
      }),
      oldTimer,
    );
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

export interface DuelSummary {
  readonly perRound: readonly MatchStats[];
  readonly total: MatchStats;
  readonly newViolations: ViolationCounts;
  readonly oldViolations: ViolationCounts;
}

/** 把任意顺序的单局结果聚合为分轮 / 总计统计（顺序无关，便于多核并行汇总） */
export function summarizeOutcomes(outcomes: readonly GameOutcome[]): DuelSummary {
  const perRound = ROUND_MATCHUPS.map(() => emptyStats());
  const total = emptyStats();
  const newViolations = emptyViolations();
  const oldViolations = emptyViolations();
  for (const outcome of outcomes) {
    const net = outcome.newWon ? outcome.upgrade : -outcome.upgrade;
    addViolations(newViolations, outcome.newViolations);
    addViolations(oldViolations, outcome.oldViolations);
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
  return { perRound, total, newViolations, oldViolations };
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

