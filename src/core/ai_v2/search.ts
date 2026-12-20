/**
 * 模块 F：残局搜索（规格第 6 节）
 *
 * PIMC（确定化采样）+ 2v2 完全信息 alpha-beta（MAX = 我 0 + 对家 2，MIN = 对手 1、3）
 * + 迭代加深（anytime：预算不足时保留已完成的最后一层；一层都没完成则返回 null 降级到启发式）。
 *
 * 约束：
 * - 只依赖 Observation / Belief / AIConfig，不访问对局驱动（harness）里的真实状态；
 * - 合法动作来自引擎 legalActions（adapter.legalCombos），状态转移全部交给引擎 GameRound.play/pass；
 * - 叶子估值在独立文件 leafEvaluation.ts 中，拆牌只用 greedyDecompose；
 * - 采样循环外层与 alphaBeta 递归内层都检查 searchBudgetMs 预算。
 */

import { mulberry32 } from '../Deck';
import type { Rng } from '../Deck';
import { comboPointOf, isBombClass, legalCombos } from './adapter';
import { DEFAULT_AI_CONFIG } from './config';
import type { AIConfig } from './config';
import {
  allowBomb,
  buildContext,
  createRuleInput,
  filterH2,
  filterH3,
  filterH4,
  filterH5,
  filterH6,
  filterH7,
  followScore,
  leadCandidatesFromDecompositions,
  leadScore,
  minimalBeatingPoint,
  passScore,
  preselectFollowCandidates,
} from './decision';
import type { Decision } from './decision';
import { evaluateLeaf } from './leafEvaluation';
import type { LeafScoreCache } from './leafEvaluation';
import { isOpponentSeat, partnerSeatOf } from './seats';
import { GameSimulator } from './simulator';
import { PARTNER_SEAT, SEATS } from './types';
import type { Combo, Observation, Seat } from './types';
import type { HiddenHands } from './belief';
import type { Belief } from './belief';

export interface SearchBestOptions {
  /** 采样随机源（缺省由 Observation 指纹 + searchRngSeed 决定，保证同局面可复现） */
  readonly rng?: Rng;
  /** 时钟（缺省 performance.now，可注入便于测试超时降级） */
  readonly now?: () => number;
}

export interface SearchRootInfo {
  /** 启发式排序后的根候选（前 M 个；一手出完的候选永远保留） */
  readonly candidates: readonly (Combo | 'pass')[];
  readonly minBeatingPoint: number;
  /** 与 candidates 对齐的启发式分数（越大越优；第 0 个即启发式首选） */
  readonly scores: readonly number[];
  /** 「启发式基线决策」（等价于 M4 启发式路径会选择的动作）在 candidates 中的下标；-1 表示无基线 */
  readonly baselineIndex: number;
}

const LONG_TYPES: ReadonlySet<Combo['type']> = new Set([
  'straight',
  'consecutivePairs',
  'steelPlate',
]);

function labelOf(action: Combo | 'pass'): string {
  return action === 'pass' ? 'pass' : `${action.type}@${comboPointOf(action)}x${action.size}`;
}

/** 观测指纹 → 32 位种子（同 Observation + 同基础种子 → 同采样序列，决策可复现） */
export function seedForObservation(observation: Observation, baseSeed: number): number {
  let hash = (baseSeed | 0) ^ 0x9e3779b9;
  const mix = (text: string): void => {
    for (let i = 0; i < text.length; i += 1) {
      hash = Math.imul(hash ^ text.charCodeAt(i), 0x85ebca6b) | 0;
    }
  };
  mix(observation.level);
  for (const card of observation.hand) mix(card.id);
  for (const seat of SEATS) mix(String(observation.handCounts[seat]));
  if (observation.lastPlay) {
    mix(String(observation.lastPlay.key));
    for (const card of observation.lastPlay.cards) mix(card.id);
    mix(String(observation.lastPlaySeat ?? -1));
  }
  for (const seat of observation.finishedOrder) mix(String(seat));
  mix(String(observation.playHistory.length));
  return hash >>> 0;
}

/**
 * 根候选（规格第 6 节 + 与 M4 启发式基线对照）：
 * 1) 先复现「启发式基线决策」（与 decideAction 的 M4 路径一致：H2~H7 + allowBomb 过滤后按
 *    leadScore / followScore / passScore 取最高分；一手出完 H1 优先）；
 * 2) 搜索候选 = 全部合法动作 + pass，套用安全硬规则 H2~H7（不含 allowBomb：是否出炸交给搜索估值，
 *    这样“需要拦截炸弹”场景才能被纠正），按 M3 启发式分数排序取前 M（默认 8）个，
 *    并保证基线动作一定在候选内；
 * 3) 最终由 searchBest 把「搜索最优」与「基线动作」的模拟均值比较，领先不足 searchSwitchMargin 时
 *    保留基线动作（抑制浅层搜索 / 采样噪声造成的无谓偏离）。
 * 手牌超过 searchRootHeuristicMaxCards 张时改用廉价启发式排序，避免把预算耗在根节点的 DFS 打分上。
 */
export function buildSearchRoot(
  observation: Observation,
  belief: Belief,
  config: AIConfig,
  legal: readonly Combo[],
  canPass: boolean,
): SearchRootInfo | null {
  const leading = observation.lastPlay === null;
  const minPoint = minimalBeatingPoint(legal);
  const handSize = observation.hand.length;
  const context = buildContext(observation, belief, config);
  const input = createRuleInput(observation, belief, config, context);
  const cheap = handSize > config.searchRootHeuristicMaxCards;
  const quickCtx = {
    seat: 0 as Seat,
    handSize,
    isLeading: leading,
    lastPlay: observation.lastPlay,
    owner: observation.lastPlaySeat,
    counts: observation.handCounts,
    config,
  };
  const scoreOf = (combo: Combo): number =>
    cheap
      ? quickOrderScore(combo, quickCtx)
      : leading
        ? leadScore(combo, input)
        : followScore(combo, input, minPoint);
  const passScoreValue = cheap ? quickOrderScore('pass', quickCtx) : passScore(input);

  const keyOf = (action: Combo | 'pass'): string => {
    if (action === 'pass') return '\uffff';
    return action.cards
      .map((card) => card.id)
      .sort()
      .join('+');
  };
  const byScore = (
    a: { action: Combo | 'pass'; score: number },
    b: { action: Combo | 'pass'; score: number },
  ): number => {
    if (b.score !== a.score) return b.score - a.score;
    if (a.action === 'pass' || b.action === 'pass') return a.action === 'pass' ? 1 : -1;
    const ka = keyOf(a.action);
    const kb = keyOf(b.action);
    return ka < kb ? -1 : ka > kb ? 1 : 0;
  };

  // ---- 1) 启发式基线决策（逐条复现 decideAction 的 M4 启发式路径；一律用完整 M3 打分） ----
  // 注意：基线必须用 useSearch=false 的配置（M4 行为）——filterH5 在 useSearch=true 时会放开“不拆炸弹”约束，
  // 若用搜索配置做基线会与真实 M4 决策不一致。
  const baselineConfig: AIConfig = config.useSearch ? { ...config, useSearch: false } : config;
  const baselineContext = buildContext(observation, belief, baselineConfig);
  const inputBase = createRuleInput(observation, belief, baselineConfig, baselineContext);
  const fullScoreOf = (combo: Combo): number =>
    leading ? leadScore(combo, inputBase) : followScore(combo, inputBase, minPoint);
  const fullPassScore = passScore(inputBase);
  const tieLess = (a: Combo, b: Combo): boolean => {
    if (a.key !== b.key) return a.key < b.key;
    return keyOf(a) < keyOf(b);
  };
  const pickBestByScore = (combos: readonly Combo[]): Combo => {
    let best = combos[0];
    let bestScore = fullScoreOf(best);
    for (let i = 1; i < combos.length; i += 1) {
      const combo = combos[i];
      const score = fullScoreOf(combo);
      if (score > bestScore || (score === bestScore && tieLess(combo, best))) {
        best = combo;
        bestScore = score;
      }
    }
    return best;
  };

  const finishers = legal.filter((combo) => combo.size === handSize);
  let heuristicPlays: Combo[];
  if (leading) {
    if (legal.length === 1) {
      heuristicPlays = [legal[0]];
    } else {
      const fromDecomp = leadCandidatesFromDecompositions(observation, belief, baselineConfig, legal);
      const filtered = filterH5(fromDecomp, inputBase);
      heuristicPlays = filterH7(filterH3(filterH2(filtered, inputBase), inputBase), inputBase);
    }
  } else {
    let filtered = [...legal];
    if (observation.lastPlaySeat === PARTNER_SEAT) {
      filtered = filterH6(filterH4(filtered, inputBase), inputBase);
    }
    filtered = filterH5(filtered, inputBase);
    heuristicPlays = filtered.filter((combo) => !isBombClass(combo) || allowBomb(combo, inputBase));
  }

  let baselineAction: Combo | 'pass' | null = null;
  if (finishers.length > 0) {
    baselineAction = pickBestByScore(finishers);
  } else if (leading) {
    if (heuristicPlays.length > 0) baselineAction = pickBestByScore(heuristicPlays);
    else baselineAction = legal[0]; // M4 fallbackDecision：候选被清空回退 legal[0]
  } else if (legal.length === 1 && heuristicPlays.length > 0) {
    baselineAction = heuristicPlays[0];
  } else if (heuristicPlays.length > 0) {
    const preselected = preselectFollowCandidates(heuristicPlays, inputBase);
    const bestPlay = pickBestByScore(preselected);
    if (canPass && fullPassScore > fullScoreOf(bestPlay)) baselineAction = 'pass';
    else baselineAction = bestPlay;
  } else if (canPass) {
    baselineAction = 'pass';
  } else {
    baselineAction = legal[0];
  }

  // ---- 2) 搜索候选：安全硬规则（不含 allowBomb）+ 一手出完必留 + M3 启发式排序前 M ----
  let plays: Combo[];
  if (leading) {
    const filtered = filterH5(legal, input);
    plays = filterH7(filterH3(filterH2(filtered, input), input), input);
  } else {
    let filtered = [...legal];
    if (observation.lastPlaySeat === PARTNER_SEAT) {
      filtered = filterH6(filterH4(filtered, input), input);
    }
    plays = filterH5(filtered, input);
  }
  for (const combo of finishers) {
    if (!plays.includes(combo)) plays = [combo, ...plays];
  }
  // 基线动作必须出现在候选集合里（即使被 allowBomb 等过滤，也作为对照候选参与模拟）
  if (baselineAction !== null && baselineAction !== 'pass' && !plays.includes(baselineAction)) {
    plays = [baselineAction, ...plays];
  }

  const scored: { action: Combo | 'pass'; score: number }[] = [];
  for (const combo of plays) scored.push({ action: combo, score: scoreOf(combo) });
  if (canPass) scored.push({ action: 'pass', score: passScoreValue });
  if (scored.length === 0) return null;
  scored.sort(byScore);

  const limit = Math.max(1, Math.floor(config.searchCandidateLimit));
  const candidates: (Combo | 'pass')[] = [];
  const scores: number[] = [];
  const push = (item: { action: Combo | 'pass'; score: number }): void => {
    if (candidates.includes(item.action)) return;
    candidates.push(item.action);
    scores.push(item.score);
  };
  for (const item of scored) {
    if (item.action !== 'pass' && item.action.size === handSize) push(item);
  }
  for (const item of scored) {
    if (candidates.length >= limit) break;
    push(item);
  }
  // 若基线动作因截断不在前 M：替换最后一个候选，保证对照存在
  if (baselineAction !== null && !candidates.includes(baselineAction)) {
    const baseItem = scored.find((item) => item.action === baselineAction);
    if (baseItem) {
      if (candidates.length >= limit && candidates.length > 0) {
        candidates[candidates.length - 1] = baseItem.action;
        scores[scores.length - 1] = baseItem.score;
      } else {
        push(baseItem);
      }
    }
  }
  const baselineIndex = baselineAction === null ? -1 : candidates.indexOf(baselineAction);
  return { candidates, minBeatingPoint: minPoint, scores, baselineIndex };
}

// ---------------------------------------------------------------------------
// 节点动作排序（廉价启发式，权重全部取自 AIConfig）与 alpha-beta
// ---------------------------------------------------------------------------

interface SearchCtx {
  readonly config: AIConfig;
  readonly belief: Belief;
  readonly deadline: number;
  readonly now: () => number;
  aborted: boolean;
  readonly leafCache: LeafScoreCache;
}

/** 是否互为对手（相对座位） */
function areOpponents(a: Seat, b: Seat): boolean {
  return a !== b && partnerSeatOf(a) !== b;
}

/**
 * 节点动作排序分（只用于排序，不参与估值）：
 * 复用 M3 的权重主干（领出 size / 点数 / 牌型 / 炸弹惩罚；跟牌 ε / π / threatBonus / passRisk），
 * 不依赖 belief（不算 master、不拆牌），保证每个节点开销极低。
 */
function quickOrderScore(
  action: Combo | 'pass',
  ctx: {
    readonly seat: Seat;
    readonly handSize: number;
    readonly isLeading: boolean;
    readonly lastPlay: Combo | null;
    readonly owner: Seat | null;
    readonly counts: Readonly<Record<Seat, number>>;
    readonly config: AIConfig;
  },
): number {
  const { config, seat, handSize, isLeading, lastPlay, owner, counts } = ctx;
  if (action === 'pass') {
    let score = 0;
    if (lastPlay && owner !== null && areOpponents(seat, owner)) {
      const k = counts[owner];
      if (k <= config.followPassRiskMaxOpponentCards) score -= config.followPassRiskFinish;
      if (lastPlay.size >= config.followPassRiskBigComboMinSize) score -= config.followPassRiskBigCombo;
    }
    return score;
  }
  // 一手出完的动作永远排最前（与 H1 对齐，避免被前 M 截断）
  if (action.size === handSize) return 1e6;
  const bomb = isBombClass(action);
  const point = comboPointOf(action);
  let score =
    (bomb ? 0 : action.size * config.leadSizeWeight) - config.leadPowerPenalty * point;
  if (LONG_TYPES.has(action.type) || action.type === 'fullHouse') score += config.leadTypeBonusLong;
  else if (action.type === 'pair') score += config.leadTypeBonusPair;
  if (bomb) score -= config.wB;
  if (!isLeading && lastPlay && owner !== null) {
    score -= config.followOvershootPenalty * Math.max(0, point - comboPointOf(lastPlay));
    if (owner === partnerSeatOf(seat)) {
      score -= config.followPartnerPenalty;
    } else if (areOpponents(seat, owner)) {
      const k = counts[owner];
      if (k > 0 && k <= config.threatUrgentCards) score += config.followThreatUrgentBonus;
      else if (k > 0 && k <= config.followThreatMaxCards) score += config.followThreatWarningBonus;
    }
  }
  return score;
}

/** 取当前节点的合法动作（含 pass），按廉价启发式排序后只保留前 M（默认 8）个 */
function orderedSimActions(sim: GameSimulator, sctx: SearchCtx): readonly (Combo | 'pass')[] {
  const { config } = sctx;
  const seat = sim.turnSeat();
  const { combos, canPass } = sim.legalActions();
  const lastPlay = sim.lastPlayCombo();
  const owner = sim.lastPlayOwner();
  const counts: Record<Seat, number> = {
    0: sim.handOf(0).length,
    1: sim.handOf(1).length,
    2: sim.handOf(2).length,
    3: sim.handOf(3).length,
  };
  const scoreCtx = {
    seat,
    handSize: counts[seat],
    isLeading: lastPlay === null,
    lastPlay,
    owner,
    counts,
    config,
  };
  const items: { action: Combo | 'pass'; score: number }[] = [];
  for (const combo of combos) items.push({ action: combo, score: quickOrderScore(combo, scoreCtx) });
  if (canPass) items.push({ action: 'pass', score: quickOrderScore('pass', scoreCtx) });
  items.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (a.action === 'pass' || b.action === 'pass') return a.action === 'pass' ? 1 : -1;
    if (a.action.key !== b.action.key) return a.action.key - b.action.key;
    return labelOf(a.action) < labelOf(b.action) ? -1 : 1;
  });
  const limit = Math.max(1, Math.floor(config.searchCandidateLimit));
  return items.slice(0, limit).map((item) => item.action);
}

/**
 * 2v2 完全信息 alpha-beta（MAX = 我 0 + 对家 2，MIN = 对手 1、3）：
 * - 每个节点只展开启发式排序前 M 个动作；
 * - 递归内层每节点检查 searchBudgetMs 预算，超时置 aborted 并逐层返回；
 * - 终局 / depth ≤ 0 时调用独立文件里的 evaluateLeaf。
 */
function alphaBeta(
  sim: GameSimulator,
  depth: number,
  alpha: number,
  beta: number,
  sctx: SearchCtx,
): number {
  if (sctx.aborted) return 0;
  if (sctx.now() > sctx.deadline) {
    sctx.aborted = true;
    return 0;
  }
  if (sim.isFinished || depth <= 0) {
    return evaluateLeaf(sim, sctx.belief, sctx.config, sctx.leafCache);
  }
  const seat = sim.turnSeat();
  const maximizing = !isOpponentSeat(seat); // 相对座位 0 / 2 为 MAX 方
  const actions = orderedSimActions(sim, sctx);
  if (actions.length === 0) {
    return evaluateLeaf(sim, sctx.belief, sctx.config, sctx.leafCache);
  }
  let value = maximizing ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  let hasValue = false;
  for (const action of actions) {
    const snap = sim.snapshot();
    try {
      sim.apply(action);
    } catch {
      sim.restore(snap);
      continue; // 理论上不会发生（动作来自引擎 legalActions）；防御性跳过
    }
    const child = alphaBeta(sim, depth - 1, alpha, beta, sctx);
    sim.restore(snap);
    if (sctx.aborted) return hasValue ? value : 0;
    if (maximizing) {
      if (!hasValue || child > value) value = child;
      if (value > alpha) alpha = value;
    } else {
      if (!hasValue || child < value) value = child;
      if (value < beta) beta = value;
    }
    hasValue = true;
    if (alpha >= beta) break;
  }
  return hasValue ? value : 0;
}

// ---------------------------------------------------------------------------
// searchBest：PIMC + 迭代加深
// ---------------------------------------------------------------------------

/**
 * 残局搜索入口（规格第 6 节）：
 *   for 每个采样世界（K = searchSamples）：
 *     for 根候选（启发式排序前 M 个，含「启发式基线动作」）：
 *       value[a] += alphaBeta(state_after(a), depth=level, 每节点前 M 个动作)
 * - 迭代加深：level = 1..D；预算内完整跑完一层才采用（第 1 层允许部分采样），
 *   更深一层预估成本超出剩余预算则不再尝试，剩余预算做「整批确定性扩容」到 2K（中途失败回滚），
 *   保证同局面 + 同随机种子可复现；
 * - 采样循环外层与 alphaBeta 递归内层都检查 searchBudgetMs，超时中止当前层；
 * - 与「启发式基线动作」对比：只有当搜索最优在均值上领先 ≥ searchSwitchMargin、
 *   逐世界配对净占比 ≥ searchSwitchMinWorldShare、且完成层数 ≥ searchSwitchMinDepth 时才覆盖基线，
 *   否则保留基线动作（M4 启发式决策），抑制浅层搜索 / 采样噪声导致的无谓偏离；
 * - 预算内一层都没完成 → 返回 null（decideAction 降级走启发式打分）。
 */
export function searchBest(
  observation: Observation,
  belief: Belief,
  config: AIConfig = DEFAULT_AI_CONFIG,
  options: SearchBestOptions = {},
): Decision | null {
  const now = options.now ?? (() => performance.now());
  const start = now();
  const budget = Math.max(1, config.searchBudgetMs);
  const deadline = start + budget;

  const legalInfo = legalCombos(observation.hand, observation.level, observation.lastPlay);
  if (legalInfo.combos.length === 0) {
    return legalInfo.canPass ? { action: 'pass', reason: 'search: 无合法出牌' } : null;
  }
  const root = buildSearchRoot(observation, belief, config, legalInfo.combos, legalInfo.canPass);
  if (!root || root.candidates.length === 0) return null;
  if (root.candidates.length === 1) {
    return {
      action: root.candidates[0],
      reason: `search: 唯一候选 ${labelOf(root.candidates[0])}`,
    };
  }
  if (now() >= deadline) return null;

  const rng = options.rng ?? mulberry32(seedForObservation(observation, config.searchRngSeed));
  const sampleTarget = Math.max(1, Math.floor(config.searchSamples));
  const samples: HiddenHands[] = [];
  for (let i = 0; i < sampleTarget; i += 1) {
    if (i > 0 && now() >= deadline) break;
    samples.push(belief.sampleHiddenHands(rng));
  }
  if (samples.length === 0) return null;

  const maxDepth = Math.max(
    1,
    Math.min(Math.floor(config.searchMaxDepth), Math.floor(config.searchDepth)),
  );
  const candidates = root.candidates;
  const n = candidates.length;
  const leafCache: LeafScoreCache = new Map();

  interface LevelState {
    readonly level: number;
    readonly sums: number[];
    readonly counts: number[];
    /** 与基线动作的逐世界配对净胜数（胜 +1 / 平 0 / 负 −1），用于稳健性门槛 */
    readonly paired: number[];
    readonly costMs: number;
    readonly complete: boolean;
  }

  /** 评估一个采样世界（对该层所有根候选跑 alpha-beta）；超时 / 失败返回 null（该世界作废） */
  const evaluateSample = (
    sample: HiddenHands,
    level: number,
    sctx: SearchCtx,
  ): number[] | null => {
    if (sctx.aborted) return null;
    if (now() >= deadline) {
      sctx.aborted = true;
      return null;
    }
    const sim = GameSimulator.fromObservation(observation, sample);
    const baseSnap = sim.snapshot();
    const values = new Array<number>(n).fill(0);
    for (let ci = 0; ci < n; ci += 1) {
      if (now() >= deadline) {
        sctx.aborted = true;
        return null;
      }
      sim.restore(baseSnap);
      try {
        sim.apply(candidates[ci]);
      } catch {
        return null;
      }
      values[ci] = alphaBeta(
        sim,
        level,
        Number.NEGATIVE_INFINITY,
        Number.POSITIVE_INFINITY,
        sctx,
      );
      if (sctx.aborted) return null;
    }
    return values;
  };

  const baseIdx = root.baselineIndex >= 0 ? root.baselineIndex : 0;
  let last: LevelState | null = null;
  let ratioEstimate = 4.5; // 「更深一层成本 / 当前层成本」的保守估计（测得上一层后修正）

  for (let level = 1; level <= maxDepth; level += 1) {
    if (level > 1) {
      if (now() >= deadline) break;
      // 预估更深一层成本：预算明显不够就不尝试（把剩余预算留给当前层的采样扩容）
      if (last && deadline - now() < last.costMs * ratioEstimate) break;
    }
    const levelStart = now();
    const sums = new Array<number>(n).fill(0);
    const counts = new Array<number>(n).fill(0);
    const paired = new Array<number>(n).fill(0);
    const sctx: SearchCtx = { config, belief, deadline, now, aborted: false, leafCache };
    let aborted = false;

    // 采样循环外层：每个世界检查一次预算
    for (const sample of samples) {
      const values = evaluateSample(sample, level, sctx);
      if (!values) {
        aborted = true;
        break;
      }
      for (let ci = 0; ci < n; ci += 1) {
        sums[ci] += values[ci];
        counts[ci] += 1;
        paired[ci] += values[ci] > values[baseIdx] ? 1 : values[ci] < values[baseIdx] ? -1 : 0;
      }
    }

    const costMs = now() - levelStart;
    if (counts[0] === 0) break;
    const complete = !aborted;
    if (!complete && level > 1) break; // 丢弃未完整的更深层，保留上一层结果
    if (last && level > 1 && costMs > 0 && last.costMs > 0) {
      ratioEstimate = Math.min(10, Math.max(2, (costMs / last.costMs) * 1.15));
    }
    last = { level, sums, counts, paired, costMs, complete };
    if (!complete) break; // 第 1 层部分完成（预算耗尽）：采用部分采样结果
  }

  if (!last) return null; // 预算内一层都没完成 → 降级到启发式

  // 剩余预算：在最后一层（若完整完成）做「确定性批量扩容」——仅当预算足够跑完整批额外样本时才执行，
  // 样本数从 K 整批扩到 2K（中途失败则回滚），保证同一局面的决策可复现
  if (last.complete) {
    const maxSamples = Math.max(sampleTarget, Math.min(sampleTarget * 2, 400));
    const extra = maxSamples - samples.length;
    const perSample = last.costMs / Math.max(1, last.counts[0]);
    if (extra > 0 && deadline - now() > perSample * extra * 1.5) {
      const backupSums = [...last.sums];
      const backupCounts = [...last.counts];
      const backupPaired = [...last.paired];
      const backupLen = samples.length;
      let ok = true;
      for (let e = 0; e < extra; e += 1) {
        const sample = belief.sampleHiddenHands(rng);
        const sctx: SearchCtx = { config, belief, deadline, now, aborted: false, leafCache };
        const values = evaluateSample(sample, last.level, sctx);
        if (!values) {
          ok = false;
          break;
        }
        samples.push(sample);
        for (let ci = 0; ci < n; ci += 1) {
          last.sums[ci] += values[ci];
          last.counts[ci] += 1;
          last.paired[ci] += values[ci] > values[baseIdx] ? 1 : values[ci] < values[baseIdx] ? -1 : 0;
        }
      }
      if (!ok) {
        last.sums.length = 0;
        last.sums.push(...backupSums);
        last.counts.length = 0;
        last.counts.push(...backupCounts);
        last.paired.length = 0;
        last.paired.push(...backupPaired);
        samples.length = backupLen;
      }
    }
  }

  const means = new Array<number>(n);
  for (let ci = 0; ci < n; ci += 1) means[ci] = last.sums[ci] / Math.max(1, last.counts[ci]);
  let bestIdx = 0;
  for (let ci = 1; ci < n; ci += 1) {
    if (means[ci] > means[bestIdx] + 1e-9) bestIdx = ci;
  }
  const switchDelta = means[bestIdx] - means[baseIdx];
  const worldNet = last.paired[bestIdx] / Math.max(1, last.counts[bestIdx]);
  // 覆盖基线动作需同时满足：①均值领先 ≥ searchSwitchMargin；②逐世界配对净占比 ≥ searchSwitchMinWorldShare
  const keepBaseline =
    bestIdx !== baseIdx &&
    (switchDelta < config.searchSwitchMargin ||
      worldNet < config.searchSwitchMinWorldShare ||
      last.level < config.searchSwitchMinDepth);
  const chosenIdx = keepBaseline ? baseIdx : bestIdx;
  const action = candidates[chosenIdx];
  return {
    action,
    reason: keepBaseline
      ? `search: 保留启发式首选 ${labelOf(action)}（领先 ${switchDelta.toFixed(3)} net=${worldNet.toFixed(2)}，depth=${last.level} samples=${last.counts[0]}/${samples.length}）`
      : `search ${labelOf(action)} value=${means[chosenIdx].toFixed(3)} delta=${switchDelta.toFixed(3)} net=${worldNet.toFixed(2)} depth=${last.level} samples=${last.counts[0]}/${samples.length}`,
  };
}
