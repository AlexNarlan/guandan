/// <reference types="node" />
/**
 * DanZero「只 PASS 过 → 全 -1 哨兵」诊断脚本
 *
 * 针对「百局胜率从 71% 跌到 38%」做单变量诊断（只读观测、不修改任何业务逻辑）：
 * 1) 触发比例：真实对弈（默认 16 局、四家均为纯血 DanZero）中，playedCardsOf 返回全 -1 的次数
 *    与占总出牌决策（模型真正 encodeState 的决策）百分比；
 * 2) 触发时机：是否仅发生在开局前 1~3 手？中后盘（第 5 墩 / 第 10 墩及墩结束后）是否出现
 *    “历史范围识别有误 → 已出过真牌的座位又被误判为只 PASS 过（全 -1）”的误伤；
 *    打印前 5 次触发详情（局数 / 墩数 / 当时该座位已出真牌张数 / PASS 次数）；
 * 3) 单变量 A/B：同一批固定种子 100 副牌 × 2 对调座位（200 局）复式对抗赛（DanZero vs 困难级 Expert），
 *    A 版 useMinusOneForPassOnly=false（旧口径全 0） vs B 版 true（新口径全 -1）。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts diagnoseSentinel
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { Seat as EngineSeat } from '../../src/core/Deck';
import { GameRound } from '../../src/core/GameRound';
import { legalActions, observeRound } from '../../src/core/ai_v2/adapter';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import { playRound } from '../../src/core/ai_v2/harness';
import { engineSeatOf } from '../../src/core/ai_v2/seats';
import type { Agent, Observation, Seat } from '../../src/core/ai_v2/types';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import {
  setPlayedBlocksTraceSink,
  setUseMinusOneForPassOnly,
} from '../../src/core/ai_danzero/DanZeroEncoder';
import type { RoundEvent } from '../../src/core/GameRound';
import { makeDeals } from '../ai-v2/m6Tuner';
import type { TuneDeal } from '../ai-v2/m6Tuner';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const TUNED_JSON_PATH = resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json');

/** 诊断局数（四家纯血 DanZero 真实对弈；16 局 ≈ 1,300~1,500 个出牌决策） */
export const DIAG_GAME_COUNT = 16;
const DIAG_SEED_BASE = 20261221;
/** A/B 复测：100 副牌 × 2 对调座位 = 200 局（与百局基准同一批发牌种子前缀） */
export const AB_DEAL_COUNT = 100;
const AB_SEED_BASE = 20261221;

/** 单个全 -1 触发事件的详情 */
export interface SentinelTriggerDetail {
  /** 第几局（1-based） */
  readonly game: number;
  /** 当前墩号（1-based：已完成 trickEnd 数 + 1） */
  readonly trick: number;
  /** 该局第几个出牌决策（0-based） */
  readonly actionInGame: number;
  /** 本墩内第几个动作（0 = 本墩尚无人行动，如刚结束上一墩） */
  readonly actionInTrick: number;
  /** 观察者（本轮决策方，绝对方位） */
  readonly viewer: EngineSeat;
  /** 触发块相对座位（1=下家 / 2=对家 / 3=上家） */
  readonly blockSeatRel: Seat;
  /** 触发块对应绝对方位 */
  readonly blockSeatAbs: EngineSeat;
  readonly records: number;
  readonly passCount: number;
  /** 编码器看到的该座位已出真牌张数 */
  readonly realCardsInBlock: number;
  /** 由 round.events 独立核对的该座位已出真牌张数 */
  readonly committedRealCards: number;
  /** 是否误伤（该座位其实已出过真牌却被判全 -1） */
  readonly falsePositive: boolean;
}

export interface TrickBucketStats {
  readonly label: string;
  readonly triggers: number;
  /** 触发时该座位确实整局从未出过真牌（合法“一直没过牌”） */
  readonly legitNeverPlayed: number;
  /** 触发时该座位其实已出过真牌（历史范围误伤） */
  readonly falsePositive: number;
}

export interface SentinelDiagnosticsResult {
  readonly games: number;
  /** 模型真正执行 encodeState 的出牌决策数 */
  readonly decisions: number;
  /** 三家累计块检查总次数 = decisions × 3 */
  readonly blockChecks: number;
  /** 全 -1 哨兵触发次数（块级） */
  readonly sentinelBlocks: number;
  /** 全 -1 触发次数 / 块检查总次数 */
  readonly sentinelBlockRate: number;
  /** 至少有一块全 -1 的决策数 */
  readonly sentinelDecisions: number;
  /** 含全 -1 的决策数 / 总决策数 */
  readonly sentinelDecisionRate: number;
  /** 开局前 3 手决策内（actionInGame < 3）的触发次数 */
  readonly triggersInFirstThreeActions: number;
  /** 第 5 墩及以后的触发次数 */
  readonly triggersAtOrAfterTrick5: number;
  /** 恰在墩结束之后（本墩尚无人行动）的触发次数 */
  readonly triggersRightAfterTrickEnd: number;
  /** 误伤次数（哨兵触发但该座位已出过真牌） */
  readonly falsePositives: number;
  /** 编码器块统计与事件独立核对不一致的次数 */
  readonly countMismatches: number;
  readonly trickBuckets: readonly TrickBucketStats[];
  readonly relSeatCounts: Readonly<Record<Seat, number>>;
  readonly firstTriggers: readonly SentinelTriggerDetail[];
  readonly decisionsPerGame: readonly number[];
}

export interface ABVariantStats {
  readonly useMinusOneForPassOnly: boolean;
  readonly games: number;
  readonly danzeroWins: number;
  readonly winRate: number;
  readonly ci95: readonly [number, number];
  readonly meanNet: number;
  readonly round1Wins: number;
  readonly round1Games: number;
  readonly round2Wins: number;
  readonly round2Games: number;
  readonly decisions: number;
  readonly decisionsWithSentinel: number;
  readonly elapsedSec: number;
}

export interface DiagnoseSentinelOutput {
  readonly diagnostics: SentinelDiagnosticsResult;
  readonly variantA: ABVariantStats;
  readonly variantB: ABVariantStats;
}

// ---------------------------------------------------------------------------
// 通用工具
// ---------------------------------------------------------------------------

function loadExpertConfig(): AIConfig {
  const tunedBase = loadAIConfig(readFileSync(TUNED_JSON_PATH, 'utf8'));
  return configForDifficulty('hard', tunedBase) as AIConfig;
}

/** 诊断用牌局（把 m6Tuner.TuneDeal.firstLead 的宽松 Seat 类型收敛为引擎绝对方位） */
interface DiagDeal {
  readonly level: TuneDeal['level'];
  readonly hands: TuneDeal['hands'];
  readonly firstLead: EngineSeat;
}

function makeDiagDeals(count: number, baseSeed: number): DiagDeal[] {
  return makeDeals(count, baseSeed).map((deal) => ({
    level: deal.level,
    hands: deal.hands,
    firstLead: deal.firstLead as unknown as EngineSeat,
  }));
}

interface EventTally {
  /** 当前墩号（1-based：已完成 trickEnd 数 + 1） */
  readonly trick: number;
  /** 本墩内已发生的动作数（0 = 本墩尚无人行动，如刚结束上一墩） */
  readonly actionInTrick: number;
}

/** 由事件日志统计当前墩号与本墩已行动次数（trickEnd 后归零重新计） */
function tallyEvents(events: readonly RoundEvent[]): EventTally {
  let completed = 0;
  let actionsSinceTrickEnd = 0;
  for (const event of events) {
    if (event.type === 'trickEnd') {
      completed += 1;
      actionsSinceTrickEnd = 0;
    } else if (event.type === 'play' || event.type === 'pass') {
      actionsSinceTrickEnd += 1;
    }
  }
  return { trick: completed + 1, actionInTrick: actionsSinceTrickEnd };
}

const BUCKET_LABELS = [
  '第 1 墩',
  '第 2 墩',
  '第 3 墩',
  '第 4~5 墩',
  '第 6~10 墩',
  '第 11 墩及以后',
] as const;

function bucketIndexOf(trick: number): number {
  if (trick <= 1) return 0;
  if (trick === 2) return 1;
  if (trick === 3) return 2;
  if (trick <= 5) return 3;
  if (trick <= 10) return 4;
  return 5;
}

function ci95(rate: number, n: number): readonly [number, number] {
  if (n === 0) return [0, 0];
  const se = Math.sqrt((rate * (1 - rate)) / n);
  return [Math.max(0, rate - 1.96 * se), Math.min(1, rate + 1.96 * se)];
}

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

interface PendingDecision {
  readonly game: number;
  readonly trick: number;
  readonly actionInGame: number;
  readonly actionInTrick: number;
  readonly viewer: EngineSeat;
  readonly committed: Readonly<Record<EngineSeat, number>>;
}

// ---------------------------------------------------------------------------
// 任务 2：触发比例与时机统计（真实对弈，16 局四家纯血 DanZero）
// ---------------------------------------------------------------------------

/**
 * 真实对弈路径（与前端 App 一致：observeRound(round, seat) 由事件日志派生历史）下，
 * 统计 playedCardsOf 返回全 -1 的比例、时机分布，并用 round.events 独立核对是否“误伤”。
 */
export function runTriggerDiagnostics(
  model: DanZeroModel,
  config: AIConfig,
): SentinelDiagnosticsResult {
  const deals = makeDiagDeals(DIAG_GAME_COUNT, DIAG_SEED_BASE);
  const decisionsPerGame: number[] = deals.map(() => 0);
  const relSeatCounts: Record<Seat, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
  const bucketTriggers = [0, 0, 0, 0, 0, 0];
  const bucketLegit = [0, 0, 0, 0, 0, 0];
  const bucketFalse = [0, 0, 0, 0, 0, 0];
  const firstTriggers: SentinelTriggerDetail[] = [];

  let decisions = 0;
  let blockChecks = 0;
  let sentinelBlocks = 0;
  let sentinelDecisions = 0;
  let triggersInFirstThreeActions = 0;
  let triggersAtOrAfterTrick5 = 0;
  let triggersRightAfterTrickEnd = 0;
  let falsePositives = 0;
  let countMismatches = 0;

  let pending: PendingDecision | null = null;

  setUseMinusOneForPassOnly(true);
  setPlayedBlocksTraceSink((blocks) => {
    if (pending === null) return;
    decisions += 1;
    decisionsPerGame[pending.game - 1] += 1;
    let decisionHasSentinel = false;
    for (const block of blocks) {
      blockChecks += 1;
      if (!block.sentinel) continue;
      decisionHasSentinel = true;
      sentinelBlocks += 1;
      relSeatCounts[block.seat] += 1;

      const blockSeatAbs = engineSeatOf(block.seat, pending.viewer);
      const committedRealCards = pending.committed[blockSeatAbs];
      const falsePositive = committedRealCards > 0 || block.realCards > 0;
      if (falsePositive) falsePositives += 1;
      if (committedRealCards !== block.realCards) countMismatches += 1;
      if (pending.actionInGame < 3) triggersInFirstThreeActions += 1;
      if (pending.trick >= 5) triggersAtOrAfterTrick5 += 1;
      if (pending.actionInTrick === 0) triggersRightAfterTrickEnd += 1;

      const bucket = bucketIndexOf(pending.trick);
      bucketTriggers[bucket] += 1;
      if (falsePositive) bucketFalse[bucket] += 1;
      else bucketLegit[bucket] += 1;

      if (firstTriggers.length < 5) {
        firstTriggers.push({
          game: pending.game,
          trick: pending.trick,
          actionInGame: pending.actionInGame,
          actionInTrick: pending.actionInTrick,
          viewer: pending.viewer,
          blockSeatRel: block.seat,
          blockSeatAbs,
          records: block.records,
          passCount: block.passCount,
          realCardsInBlock: block.realCards,
          committedRealCards,
          falsePositive,
        });
      }
    }
    if (decisionHasSentinel) sentinelDecisions += 1;
  });

  try {
    for (let g = 0; g < deals.length; g += 1) {
      const deal = deals[g];
      const round = new GameRound({
        level: deal.level,
        roundNumber: 1,
        hands: deal.hands,
        firstLead: deal.firstLead,
      });
      const makeAgent = (): Agent =>
        new DanZeroAgent({ model, config, name: `diag-danzero-${g + 1}` });
      const agents: Record<EngineSeat, Agent> = {
        north: makeAgent(),
        east: makeAgent(),
        south: makeAgent(),
        west: makeAgent(),
      };
      /** 由事件日志独立维护：各绝对方位截至当前已打出的真牌张数 */
      const committed: Record<EngineSeat, number> = { north: 0, east: 0, south: 0, west: 0 };
      let actionInGame = 0;

      while (!round.isFinished) {
        const viewer = round.currentTurn;
        const observation: Observation = observeRound(round, viewer);
        const legal = legalActions(observation);
        const { trick, actionInTrick } = tallyEvents(round.events);
        pending = {
          game: g + 1,
          trick,
          actionInGame,
          actionInTrick,
          viewer,
          committed: { ...committed },
        };
        const action = agents[viewer].chooseAction(observation, legal.combos, legal.canPass);
        pending = null;
        actionInGame += 1;
        if (action === 'pass') {
          if (!legal.canPass) throw new Error(`诊断对局异常：领出时 pass（第 ${g + 1} 局）`);
          round.pass(viewer);
        } else {
          const validation = round.validatePlay(viewer, action.cards);
          if (!validation.ok) {
            throw new Error(`诊断对局异常：非法动作（${validation.message}）`);
          }
          round.play(viewer, action.cards);
          committed[viewer] += action.cards.length;
        }
      }
    }
  } finally {
    pending = null;
    setPlayedBlocksTraceSink(null);
    setUseMinusOneForPassOnly(true);
  }

  const trickBuckets: TrickBucketStats[] = BUCKET_LABELS.map((label, index) => ({
    label,
    triggers: bucketTriggers[index],
    legitNeverPlayed: bucketLegit[index],
    falsePositive: bucketFalse[index],
  }));

  return {
    games: deals.length,
    decisions,
    blockChecks,
    sentinelBlocks,
    sentinelBlockRate: blockChecks === 0 ? 0 : sentinelBlocks / blockChecks,
    sentinelDecisions,
    sentinelDecisionRate: decisions === 0 ? 0 : sentinelDecisions / decisions,
    triggersInFirstThreeActions,
    triggersAtOrAfterTrick5,
    triggersRightAfterTrickEnd,
    falsePositives,
    countMismatches,
    trickBuckets,
    relSeatCounts,
    firstTriggers,
    decisionsPerGame,
  };
}

// ---------------------------------------------------------------------------
// 任务 3：单变量 A/B（100 副牌 × 2 对调座位 = 200 局，DanZero vs 困难级 Expert）
// ---------------------------------------------------------------------------

interface Matchup {
  readonly label: string;
  readonly danzeroSeats: readonly Seat[];
}

const AB_MATCHUPS: readonly Matchup[] = [
  { label: '第一轮：南/北=DanZero vs 东/西=Expert', danzeroSeats: [0, 2] },
  { label: '第二轮：南/北=Expert vs 东/西=DanZero', danzeroSeats: [1, 3] },
];

/**
 * 运行一个单变量版本：仅切换 useMinusOneForPassOnly（其余代码 / 牌局 / 座次 / 对手完全一致）。
 */
export function runABVariant(
  model: DanZeroModel,
  config: AIConfig,
  deals: readonly DiagDeal[],
  useMinusOne: boolean,
): ABVariantStats {
  const startedAt = performance.now();
  const roundWins = [0, 0];
  const roundGames = [0, 0];
  let danzeroWins = 0;
  let games = 0;
  let netSum = 0;
  let decisions = 0;
  let decisionsWithSentinel = 0;

  setUseMinusOneForPassOnly(useMinusOne);
  setPlayedBlocksTraceSink((blocks) => {
    decisions += 1;
    if (blocks.some((block) => block.sentinel)) decisionsWithSentinel += 1;
  });

  try {
    for (const deal of deals) {
      for (let roundIndex = 0; roundIndex < AB_MATCHUPS.length; roundIndex += 1) {
        const matchup = AB_MATCHUPS[roundIndex];
        const makeAgent = (seat: Seat): Agent => {
          if (matchup.danzeroSeats.includes(seat)) {
            return new DanZeroAgent({ model, config, name: `danzero-${seat}` });
          }
          return new HeuristicAgent({ config, name: `expert-${seat}` });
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
        const danzeroWon = matchup.danzeroSeats.includes(outcome.ranking.first);
        const net = danzeroWon ? outcome.ranking.upgrade : -outcome.ranking.upgrade;
        games += 1;
        roundGames[roundIndex] += 1;
        if (danzeroWon) {
          danzeroWins += 1;
          roundWins[roundIndex] += 1;
        }
        netSum += net;
      }
    }
  } finally {
    setPlayedBlocksTraceSink(null);
    setUseMinusOneForPassOnly(true);
  }

  const winRate = games === 0 ? 0 : danzeroWins / games;
  return {
    useMinusOneForPassOnly: useMinusOne,
    games,
    danzeroWins,
    winRate,
    ci95: ci95(winRate, games),
    meanNet: games === 0 ? 0 : netSum / games,
    round1Wins: roundWins[0],
    round1Games: roundGames[0],
    round2Wins: roundWins[1],
    round2Games: roundGames[1],
    decisions,
    decisionsWithSentinel,
    elapsedSec: (performance.now() - startedAt) / 1000,
  };
}

// ---------------------------------------------------------------------------
// 汇总运行 + 报告
// ---------------------------------------------------------------------------

/** 运行完整诊断（触发统计 + A/B 单变量复测） */
export function runSentinelDiagnosis(): DiagnoseSentinelOutput {
  const model = new DanZeroModel(readFileSync(WEIGHTS_PATH));
  const config = loadExpertConfig();
  const diagnostics = runTriggerDiagnostics(model, config);
  const deals = makeDiagDeals(AB_DEAL_COUNT, AB_SEED_BASE);
  const variantA = runABVariant(model, config, deals, false);
  const variantB = runABVariant(model, config, deals, true);
  return { diagnostics, variantA, variantB };
}

/** 生成可读诊断报告文本 */
export function formatDiagnosisReport(output: DiagnoseSentinelOutput): string {
  const { diagnostics: d, variantA: a, variantB: b } = output;
  const lines: string[] = [];
  const heavy = '='.repeat(78);

  lines.push(heavy);
  lines.push('【任务 2】全 -1 哨兵触发比例与时机分布（真实对弈，四家纯血 DanZero）');
  lines.push(heavy);
  lines.push(
    `对局数：${d.games} 局；模型实际执行的出牌决策：${d.decisions} 次（每局 ${d.decisionsPerGame.join('/')}）；累计块检查：${d.blockChecks} 次`,
  );
  lines.push(
    `全 -1 触发（块级）：${d.sentinelBlocks} / ${d.blockChecks} = ${pct(d.sentinelBlockRate)}；含全 -1 的决策：${d.sentinelDecisions} / ${d.decisions} = ${pct(d.sentinelDecisionRate)}`,
  );
  lines.push(
    `按相对座位分布：下家(1)=${d.relSeatCounts[1]}，对家(2)=${d.relSeatCounts[2]}，上家(3)=${d.relSeatCounts[3]}`,
  );
  lines.push(
    `触发时机：开局前 3 手决策内 ${d.triggersInFirstThreeActions} 次；第 5 墩及以后 ${d.triggersAtOrAfterTrick5} 次；恰在墩结束之后（本墩尚无人行动）${d.triggersRightAfterTrickEnd} 次`,
  );
  lines.push(
    `误伤核对：误伤（触发时该座位其实已出过真牌）${d.falsePositives} 次；编码器块计数与事件独立核对不一致 ${d.countMismatches} 次`,
  );
  lines.push('按墩号分布：');
  for (const bucket of d.trickBuckets) {
    lines.push(
      `  ${bucket.label}：触发 ${bucket.triggers} 次（合法“整局从未出真牌” ${bucket.legitNeverPlayed} / 误伤 ${bucket.falsePositive}）`,
    );
  }
  lines.push('前 5 次全 -1 触发详情：');
  if (d.firstTriggers.length === 0) {
    lines.push('  （无触发）');
  } else {
    d.firstTriggers.forEach((trigger, index) => {
      const seatText = { '1': '下家', '2': '对家', '3': '上家' }[String(trigger.blockSeatRel)];
      lines.push(
        `  #${index + 1} 第 ${trigger.game} 局 / 第 ${trigger.trick} 墩 / 本局第 ${trigger.actionInGame + 1} 手 / 本墩第 ${trigger.actionInTrick + 1} 个动作：观察者=${trigger.viewer}，触发块=${seatText}（${trigger.blockSeatAbs}），该座位记录 ${trigger.records} 条（PASS ${trigger.passCount} 次），编码器已出真牌 ${trigger.realCardsInBlock} 张 / 事件独立核对 ${trigger.committedRealCards} 张 → ${trigger.falsePositive ? '误伤' : '合法（整局尚未打出真牌）'}`,
      );
    });
  }

  lines.push('');
  lines.push(heavy);
  lines.push(
    `【任务 3】单变量 A/B（${a.games / AB_MATCHUPS.length} 副牌 × ${AB_MATCHUPS.length} 对调座位 = ${a.games} 局，DanZero vs 困难级 Expert）`,
  );
  lines.push(heavy);
  const describe = (stats: ABVariantStats, label: string): void => {
    lines.push(
      `${label}（useMinusOneForPassOnly=${stats.useMinusOneForPassOnly}）：DanZero 胜 ${stats.danzeroWins}/${stats.games} = ${pct(stats.winRate)}，95% CI [${pct(stats.ci95[0])}, ${pct(stats.ci95[1])}]，平均每局净升级分 ${stats.meanNet >= 0 ? '+' : ''}${stats.meanNet.toFixed(3)}`,
    );
    lines.push(
      `  第一轮（南/北=DanZero）：${stats.round1Wins}/${stats.round1Games}；第二轮（东/西=DanZero）：${stats.round2Wins}/${stats.round2Games}；模型决策 ${stats.decisions} 次（含全 -1 触发决策 ${stats.decisionsWithSentinel} 次）；耗时 ${stats.elapsedSec.toFixed(1)}s`,
    );
  };
  describe(a, '版本 A（旧口径，全 0）');
  describe(b, '版本 B（新口径，次数相关哨兵）');
  const deltaRate = (b.winRate - a.winRate) * 100;
  const deltaNet = b.meanNet - a.meanNet;
  lines.push(
    `胜率差（B − A）：${pct(b.winRate)} − ${pct(a.winRate)} = ${deltaRate >= 0 ? '+' : ''}${deltaRate.toFixed(1)} 个百分点；净升级分差：${deltaNet >= 0 ? '+' : ''}${deltaNet.toFixed(3)}`,
  );

  return lines.join('\n');
}
