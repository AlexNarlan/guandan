/**
 * M6 自对弈调参工具（规格第 8 节）
 *
 * - 复盘对局评估器：同一批牌打两局并交换座位（消除座位 / 首出与牌力偏差）；
 * - 参数向量：规格第 8 节的启发式参数（全部来自 AIConfig，可被 JSON 序列化 / 重载）；
 * - 随机局部搜索：每轮对当前最优参数做 ±20% 扰动，候选与「默认参数对手」对打，
 *   用配对净升级分（meanNet）作为筛选分数（比单看胜率方差更小），接受条件：
 *   平均分显著高于当前最优（minImprovement 门槛），且两个折半子集（A/B）都不为负；
 * - 固定随机种子 + 固定牌序 → 完整结果（每轮胜率、参数、最终 JSON）可复现。
 */

import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import { DEFAULT_AI_CONFIG, loadAIConfig, serializeAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playRound } from '../../src/core/ai_v2/harness';
import type { Level, Seat } from '../../src/core/ai_v2/types';

export const TUNE_LEVELS: readonly Level[] = ['2', '3', '5', '7', '9', 'J', 'K', 'A'];

/** 可调参数规格：min/max 用于把 ±20% 扰动限制在合理范围（缺省 min=0，max=∞） */
export interface TunableParamSpec {
  readonly key: keyof AIConfig & string;
  readonly min?: number;
  readonly max?: number;
}

/**
 * 参数向量（规格第 8 节启发式参数表）：
 * γ / master 阈值 / bomb 基准 / 软信息权重 / wS wM wB / λ / ω / 孤立小单 /
 * 领出打分 / 跟牌打分 / 团队配合权重 / 还贡孤立度权重。
 * （不含结构阈值、搜索参数与难度/拟人化字段：这些不属于“启发式强度权重”调参范围。）
 */
export const TUNABLE_PARAMS: readonly TunableParamSpec[] = [
  { key: 'gamma', min: 0.3, max: 0.98 },
  { key: 'masterThreshold', min: 0.2, max: 0.9 },
  { key: 'bombWinBase', min: 0.5, max: 1 },
  { key: 'passSoftenWeight', min: 0.2, max: 1 },
  { key: 'wS', min: 0.1 },
  { key: 'wM', min: 0.05 },
  { key: 'wB', min: 0.05 },
  { key: 'lambda', min: 0.1 },
  { key: 'omega', min: 0.05 },
  { key: 'isolatedSingleWeight', min: 0.02 },
  { key: 'leadSizeWeight', min: 0.1 },
  { key: 'leadPowerPenalty', min: 0.05 },
  { key: 'leadTypeBonusLong', min: 0.05 },
  { key: 'leadTypeBonusPair', min: 0.02 },
  { key: 'leadMasterPenalty', min: 0.2 },
  { key: 'leadBombPenalty', min: 0.2 },
  { key: 'leadDefenseBonus', min: 0.1 },
  { key: 'leadSupportOneBonus', min: 0.1 },
  { key: 'leadSupportTwoBonus', min: 0.1 },
  { key: 'followLeadValueTau', min: 0.1 },
  { key: 'followBreakComboPenalty', min: 0.05 },
  { key: 'followBrokenHalfControlFactor', min: 0.1, max: 1 },
  { key: 'followBreakBombPenalty', min: 0.2 },
  { key: 'followOvershootPenalty', min: 0.01 },
  { key: 'followPartnerPenalty', min: 0.2 },
  { key: 'followPartnerBridgePenaltyMultiplier', min: 0.05, max: 1 },
  { key: 'followThreatUrgentBonus', min: 0.1 },
  { key: 'followThreatWarningBonus', min: 0.1 },
  { key: 'followPassRiskFinish', min: 0.1 },
  { key: 'followPassRiskBigCombo', min: 0.01 },
  { key: 'followPassRiskControlBonus', min: 0.1, max: 2 },
  { key: 'followPassRiskControlMasterBonus', min: 0.01, max: 1 },
  { key: 'partnerProtectPiMultiplier', min: 0.5 },
  { key: 'partnerProtectSupportBonus', min: 0 },
  { key: 'partnerFirstDefenseMultiplier', min: 0.5 },
  { key: 'partnerFirstBombPenaltyMultiplier', min: 0.05 },
  { key: 'oppFirstSupporterPiMultiplier', min: 0.5 },
  { key: 'oppFirstSupporterPassBonus', min: 0 },
  { key: 'oppFirstSupporterInterceptValue', min: 0, max: 3 },
  { key: 'oppFirstRunnerShedBonus', min: 0, max: 3 },
  { key: 'partnerProtectLeadValue', min: 0, max: 3 },
  { key: 'returnIsolationWeight', min: 0, max: 3 },
];

export const TUNABLE_KEYS: readonly string[] = TUNABLE_PARAMS.map((spec) => spec.key);

/** 预生成的牌局（同一批牌用于所有候选评估，保证对比公平；不含任何隐藏状态外泄） */
export interface TuneDeal {
  readonly level: Level;
  readonly hands: ReturnType<typeof dealCards>['hands'];
  readonly firstLead: Seat;
}

export function makeDeals(count: number, baseSeed: number): TuneDeal[] {
  const deals: TuneDeal[] = [];
  for (let i = 0; i < count; i += 1) {
    const level = TUNE_LEVELS[i % TUNE_LEVELS.length];
    const deal = dealCards(level, mulberry32(baseSeed + i * 6151));
    const firstLead = determineFirstLead({
      roundNumber: 1,
      level,
      markedCardOwner: deal.markedCardOwner,
    });
    deals.push({ level, hands: deal.hands, firstLead });
  }
  return deals;
}

export interface HeadToHeadResult {
  readonly games: number;
  readonly winsA: number;
  readonly winRateA: number;
  /** A 队每局净升级分（胜 +upgrade，负 -upgrade）的均值（含对调座位后的每局） */
  readonly meanNetA: number;
  /** 按“副”聚合：每副（两局对调座位）A 队净分（两局之和 / 2） */
  readonly perDealNetA: readonly number[];
}

function agentAt(
  seat: Seat,
  aSeats: readonly Seat[],
  configA: AIConfig,
  configB: AIConfig,
): HeuristicAgent {
  return aSeats.includes(seat)
    ? new HeuristicAgent({ config: configA })
    : new HeuristicAgent({ config: configB });
}

/**
 * 复盘对局评估器：同一批牌打两局并交换座位，A 队 vs B 队。
 * 返回 A 队胜率与每局净升级分（meanNetA）；perDealNetA 供折半一致性检验使用。
 */
export function evaluateHeadToHead(
  configA: AIConfig,
  configB: AIConfig,
  deals: readonly TuneDeal[],
): HeadToHeadResult {
  let games = 0;
  let winsA = 0;
  let netSumA = 0;
  const perDealNetA: number[] = [];
  for (const deal of deals) {
    let dealNet = 0;
    for (const aSeats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
      const agents: Record<Seat, HeuristicAgent> = {
        0: agentAt(0, aSeats, configA, configB),
        1: agentAt(1, aSeats, configA, configB),
        2: agentAt(2, aSeats, configA, configB),
        3: agentAt(3, aSeats, configA, configB),
      };
      const outcome = playRound(
        { level: deal.level, roundNumber: 1, hands: deal.hands, firstLead: deal.firstLead },
        agents,
      );
      const won = aSeats.includes(outcome.ranking.first);
      const net = won ? outcome.ranking.upgrade : -outcome.ranking.upgrade;
      games += 1;
      if (won) winsA += 1;
      netSumA += net;
      dealNet += net;
    }
    perDealNetA.push(dealNet / 2);
  }
  return {
    games,
    winsA,
    winRateA: winsA / games,
    meanNetA: netSumA / games,
    perDealNetA,
  };
}

function clampParam(spec: TunableParamSpec, value: number): number {
  const min = spec.min ?? 0;
  const max = spec.max ?? Number.POSITIVE_INFINITY;
  const clamped = Math.min(max, Math.max(min, value));
  return Math.round(clamped * 1e4) / 1e4;
}

/** 取某个配置的调参子集（按 TUNABLE_KEYS 稳定顺序） */
export function extractTunable(config: AIConfig): Record<string, number> {
  const record = config as unknown as Record<string, number>;
  const out: Record<string, number> = {};
  for (const key of TUNABLE_KEYS) out[key] = record[key];
  return out;
}

/**
 * 对参数向量做一次 ±20% 扰动（每个被选中的参数 v × (1 + u)，u ~ U(-0.2, 0.2)）。
 * activeCount 指定本轮随机挑多少个参数参与扰动（缺省 = 全部参数；局部搜索默认每轮随机挑 1 个，
 * 避免 38 维同时随机扰动导致几乎必然变差、无法在 8~10 轮内收敛）。
 */
export function perturbParams(
  params: Readonly<Record<string, number>>,
  rng: () => number,
  bounds: readonly TunableParamSpec[] = TUNABLE_PARAMS,
  activeCount: number = bounds.length,
): Record<string, number> {
  const next: Record<string, number> = { ...params };
  const count = Math.max(0, Math.min(bounds.length, Math.floor(activeCount)));
  // 用 rng 做部分 Fisher–Yates 洗牌，随机挑 count 个下标
  const indices = bounds.map((_, index) => index);
  for (let i = 0; i < count; i += 1) {
    const pick = i + Math.floor(rng() * (bounds.length - i));
    const tmp = indices[i];
    indices[i] = indices[pick];
    indices[pick] = tmp;
  }
  for (let i = 0; i < count; i += 1) {
    const spec = bounds[indices[i]];
    const base = params[spec.key];
    const factor = 1 + (rng() * 0.4 - 0.2);
    next[spec.key] = clampParam(spec, base * factor);
  }
  return next;
}

export interface TuningRoundLog {
  readonly round: number;
  readonly winRate: number;
  readonly meanNet: number;
  readonly accepted: boolean;
  readonly params: Readonly<Record<string, number>>;
}

export interface TuningOptions {
  readonly seed: number;
  readonly rounds: number;
  readonly deals: number;
  /** 评估牌的基础种子（每副种子 = baseSeed + i * 6151） */
  readonly dealSeedBase?: number;
  /** 接受候选所需的最小平均净分优势 */
  readonly minImprovement?: number;
  /** 每轮随机扰动的参数个数（默认 1：每轮随机挑 1 个参数做 ±20% 扰动） */
  readonly perturbCount?: number;
  /** 结束时内部验证集副牌数（默认 = deals；用于防止选出过拟合候选） */
  readonly validationDeals?: number;
  /** 内部验证集基础种子（与调参牌不重叠；默认 dealSeedBase + 777777） */
  readonly validationSeedBase?: number;
  /** 每轮结束回调（用于打印进度） */
  readonly onRound?: (log: TuningRoundLog) => void;
}

export interface TuningValidation {
  readonly games: number;
  readonly winRate: number;
  readonly meanNet: number;
  /** 验证集上不优于默认参数 → 已回退默认参数 */
  readonly fellBackToDefault: boolean;
}

export interface TuningResult {
  readonly bestParams: Readonly<Record<string, number>>;
  readonly bestScore: number;
  readonly rounds: readonly TuningRoundLog[];
  readonly validation: TuningValidation;
}

/**
 * 随机局部搜索调参（确定性：同 seed + 同 rounds/deals → 完全相同的结果与轮次记录）。
 * - 初始最优 = 默认参数（分数基线 0，即与默认对手势均力敌）；
 * - 每轮：对当前最优参数做 ±20% 扰动 → 候选 vs 默认参数（同批牌对调座位）评估；
 * - 接受条件：候选 meanNet > 当前最优 meanNet + minImprovement，且按副折半的两半净分均 > 0；
 * - 每轮记录胜率与参数；返回最终最优参数与其分数。
 */
export function runTuning(options: TuningOptions): TuningResult {
  const rounds = Math.max(0, Math.floor(options.rounds));
  const deals = makeDeals(Math.max(1, Math.floor(options.deals)), options.dealSeedBase ?? 20260701);
  const rng = mulberry32(options.seed);
  const minImprovement = options.minImprovement ?? 0.05;
  const perturbCount = options.perturbCount ?? 1;
  const half = Math.floor(deals.length / 2);

  let best = extractTunable(DEFAULT_AI_CONFIG);
  let bestScore = 0;
  const logs: TuningRoundLog[] = [];

  for (let round = 1; round <= rounds; round += 1) {
    const candidate = perturbParams(best, rng, TUNABLE_PARAMS, perturbCount);
    const configCandidate = loadAIConfig(candidate);
    const result = evaluateHeadToHead(configCandidate, DEFAULT_AI_CONFIG, deals);
    // 折半一致性：直接复用本轮 perDealNetA（无需重复对局）
    const meanOf = (values: readonly number[]): number =>
      values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;
    const firstHalfScore = meanOf(result.perDealNetA.slice(0, half));
    const secondHalfScore = meanOf(result.perDealNetA.slice(Math.max(1, half)));
    const accepted =
      result.meanNetA > bestScore + minImprovement &&
      firstHalfScore > 0 &&
      secondHalfScore > 0;
    const log: TuningRoundLog = {
      round,
      winRate: result.winRateA,
      meanNet: result.meanNetA,
      accepted,
      params: candidate,
    };
    logs.push(log);
    options.onRound?.(log);
    if (accepted) {
      best = candidate;
      bestScore = result.meanNetA;
    }
  }

  // 最终内部验证：若选出的参数在未参与调参的内部验证集上不优于默认参数，则回退默认参数
  const defaultParams = extractTunable(DEFAULT_AI_CONFIG);
  const changed = TUNABLE_KEYS.some((key) => best[key] !== defaultParams[key]);
  let validation: TuningValidation = {
    games: 0,
    winRate: 0.5,
    meanNet: 0,
    fellBackToDefault: false,
  };
  if (changed) {
    const validationDeals = Math.max(
      1,
      Math.floor(options.validationDeals ?? options.deals),
    );
    const validationSet = makeDeals(
      validationDeals,
      options.validationSeedBase ?? (options.dealSeedBase ?? 20260701) + 777777,
    );
    const v = evaluateHeadToHead(loadAIConfig(best), DEFAULT_AI_CONFIG, validationSet);
    if (v.meanNetA <= 0 || v.winRateA < 0.5) {
      best = defaultParams;
      bestScore = 0;
      validation = {
        games: v.games,
        winRate: v.winRateA,
        meanNet: v.meanNetA,
        fellBackToDefault: true,
      };
    } else {
      validation = {
        games: v.games,
        winRate: v.winRateA,
        meanNet: v.meanNetA,
        fellBackToDefault: false,
      };
    }
  }

  return { bestParams: best, bestScore, rounds: logs, validation };
}

/** 把最优参数写成 JSON（只包含调参参数向量；可被 loadAIConfig 直接加载并合并到默认配置） */
export function tuningResultToJson(result: TuningResult): string {
  return serializeAIConfig(
    result.bestParams as unknown as Partial<AIConfig>,
    TUNABLE_KEYS as (keyof AIConfig)[],
  );
}
