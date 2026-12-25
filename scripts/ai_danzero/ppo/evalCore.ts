/// <reference types="node" />
/**
 * 评估：训练后残差头（贪心 argmax） vs 基座 DanZero（argmax）——单局配对权益增量。
 * 每个 pairIndex：同一描述符 + 同一发牌打两局（game0 头方=南北，game1 头方=东西）；
 * pair 值 = 头方两局权益增量均值；按 pair 独立 → mean ± 1.96·SD/√n。
 * 头方：基座 Q top-2（H0/H1/H6/H7 前置）→ logits=Q/τ+f → argmax；基座方：全候选 Q argmax。
 */
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { dealCards, mulberry32 } from '../../../src/core/Deck';
import { GameRound, determineFirstLead } from '../../../src/core/GameRound';
import type { TeamLevels } from '../../../src/core/GameRound';
import { legalActions, observeRound } from '../../../src/core/ai_v2/adapter';
import { relativeSeatOf } from '../../../src/core/ai_v2/seats';
import { beginTribute, completeTribute } from '../../../src/core/TributeManager';
import { encodeAction, encodeState } from '../../../src/core/ai_danzero/DanZeroEncoder';
import { applyTeamSafetyRules } from '../../../src/core/ai_danzero/DanZeroSearchEngine';
import { createMatchEquityTable, roundEquityReward } from '../../../src/core/ai_danzero/MatchEquity';
import type { MatchEquityState, MatchEquityTable } from '../../../src/core/ai_danzero/MatchEquity';
import { DanZeroModel } from '../../../src/core/ai_danzero/DanZeroModel';
import { DanZeroWasmKernel } from '../../../src/core/ai_danzero/wasm/kernel';
import { ResidualHeadRuntime } from './headRuntime';
import type { HeadBackend } from './headWasm';
import { defaultTributeStrategy, prevRoundResult } from './actorCore';
import type { EpisodeDescriptor } from './actorCore';
import type { TributeChoiceStrategies } from '../../../src/core/TributeManager';
import type { Card, Combo } from '../../../src/core/types';
import type { Seat as EngineSeat } from '../../../src/core/Deck';

export interface EvalAssets {
  readonly model: DanZeroModel;
  readonly head: ResidualHeadRuntime;
  readonly descriptors: readonly EpisodeDescriptor[];
  readonly equityTable: MatchEquityTable;
  readonly tributeStrategy: TributeChoiceStrategies;
  readonly tauFallback: number;
}

export function loadEvalAssets(options: {
  readonly headPath: string;
  readonly descriptorsPath: string;
  readonly weightsPath?: string;
  readonly kernelPath?: string;
  readonly headBackend?: HeadBackend;
  readonly headKernelPath?: string | null;
}): EvalAssets {
  const weightsPath = options.weightsPath ?? `${process.cwd()}/public/models/danzero_weights.bin`;
  const kernelPath =
    options.kernelPath ?? `${process.cwd()}/src/core/ai_danzero/wasm/danzero_kernel.wasm`;
  const weights = readFileSync(weightsPath);
  const kernel = DanZeroWasmKernel.instantiate(readFileSync(kernelPath), weights);
  const model = new DanZeroModel(weights, { backend: 'wasm', wasmKernel: kernel });
  const raw = JSON.parse(readFileSync(options.descriptorsPath, 'utf8')) as {
    descriptors: EpisodeDescriptor[];
  };
  return {
    model,
    head: ResidualHeadRuntime.fromFile(options.headPath, {
      backend: options.headBackend,
      kernelPath: options.headKernelPath,
    }),
    descriptors: raw.descriptors,
    equityTable: createMatchEquityTable(),
    tributeStrategy: defaultTributeStrategy(),
    tauFallback: 0.1,
  };
}

interface DecisionResult {
  readonly action: Combo | 'pass';
  readonly headChoice: boolean;
  readonly diverged: boolean;
  readonly baseAction?: Combo | 'pass';
}

interface GameOutcome {
  readonly rewardHead: number;
  readonly headDiverges: number;
  readonly headChoices: number;
  readonly flipDeltas: number[];
}

/** 单步决策（isHeadSeat=true 时使用残差头贪心；false 时纯基座 Q argmax） */
function decideAction(
  round: GameRound,
  abs: EngineSeat,
  isHeadSeat: boolean,
  assets: EvalAssets,
): DecisionResult {
  const obs = observeRound(round, abs);
  const legal = legalActions(obs);
  if (legal.combos.length === 0) {
    return { action: 'pass', headChoice: false, diverged: false };
  }
  const handSize = obs.hand.length;
  const finisher = legal.combos.find((c) => c.size === handSize);
  if (legal.combos.length === 1 && !legal.canPass) {
    return { action: legal.combos[0], headChoice: false, diverged: false };
  }
  if (finisher) {
    return { action: finisher, headChoice: false, diverged: false };
  }
  const safe = applyTeamSafetyRules(obs, legal.combos);
  if (safe.length === 0 && legal.canPass) {
    return { action: 'pass', headChoice: false, diverged: false };
  }
  const baseCombos = safe.length > 0 ? safe : legal.combos;
  const candidates: Array<Combo | 'pass'> = [...baseCombos];
  if (legal.canPass) candidates.push('pass');
  if (candidates.length === 1) {
    return { action: candidates[0], headChoice: false, diverged: false };
  }
  const state = encodeState(obs, undefined, { useMinusOneForPassOnly: true });
  const vecs = candidates.map((c) => encodeAction(c));
  const qs = assets.model.predictBatchWithSharedState(state, vecs);
  let i1 = -1;
  let i2 = -1;
  for (let i = 0; i < qs.length; i += 1) {
    if (i1 < 0 || qs[i] > qs[i1]) {
      i2 = i1;
      i1 = i;
    } else if (i2 < 0 || qs[i] > qs[i2]) {
      i2 = i;
    }
  }
  const baseAction = candidates[i1];
  if (!isHeadSeat) {
    return { action: baseAction, headChoice: false, diverged: false };
  }
  const logits = assets.head.forward(state, vecs[i1], vecs[i2], qs[i1], qs[i2]);
  const pickSecond = logits[1] > logits[0];
  const action = pickSecond ? candidates[i2] : baseAction;
  return { action, headChoice: true, diverged: pickSecond, baseAction: pickSecond ? baseAction : undefined };
}

function applyAction(round: GameRound, seat: EngineSeat, action: Combo | 'pass'): void {
  if (action === 'pass') round.pass(seat);
  else round.play(seat, action.cards);
}

/** 从当前（分叉）状态起，四家全部按基座贪心 argmax 打到结束 */
function continueWithBasePolicy(round: GameRound, assets: EvalAssets): void {
  while (!round.isFinished) {
    const abs = round.currentTurn;
    const decided = decideAction(round, abs, false, assets);
    applyAction(round, abs, decided.action);
  }
}

function equityRewardFor(
  descriptor: EpisodeDescriptor,
  headTeam: 'northSouth' | 'eastWest',
  assets: EvalAssets,
  result: NonNullable<GameRound['result']>,
): number {
  const { nsLevel, ewLevel } = descriptor.state;
  const headState: MatchEquityState =
    headTeam === 'northSouth'
      ? { myLevel: nsLevel, oppLevel: ewLevel, activeIsMine: descriptor.state.activeIsMine }
      : { myLevel: ewLevel, oppLevel: nsLevel, activeIsMine: !descriptor.state.activeIsMine };
  return roundEquityReward(
    assets.equityTable,
    headState,
    result.winningTeam === headTeam ? 'me' : 'opp',
    result.upgrade,
  );
}

/** 打一局（headTeam 座位用头策略；另两座位基座 argmax；贪心无采样）；judge=true 时对每个改判点做分叉裁判 */
function playEvalGame(
  descriptor: EpisodeDescriptor,
  dealRng: ReturnType<typeof mulberry32>,
  headTeam: 'northSouth' | 'eastWest',
  assets: EvalAssets,
  judge: boolean,
): GameOutcome {
  const { nsLevel, ewLevel, activeLevel } = descriptor.state;
  const teamLevels: TeamLevels = { northSouth: nsLevel, eastWest: ewLevel };
  const deal = dealCards(activeLevel, dealRng);
  let hands: Readonly<Record<EngineSeat, readonly Card[]>> = deal.hands;
  let firstLead: EngineSeat;
  if (descriptor.prev === null) {
    firstLead = determineFirstLead({
      roundNumber: 1,
      level: activeLevel,
      markedCardOwner: deal.markedCardOwner,
    });
  } else {
    const ctx = beginTribute({
      previousResult: prevRoundResult(descriptor),
      hands: deal.hands,
      level: activeLevel,
    });
    const st = completeTribute(ctx, {}, assets.tributeStrategy);
    hands = st.hands;
    firstLead = st.firstLead;
  }
  const round = new GameRound({
    level: activeLevel,
    roundNumber: descriptor.prev === null ? 1 : 2,
    hands,
    firstLead,
    teamLevels,
  });
  let headDiverges = 0;
  let headChoices = 0;
  const flipDeltas: number[] = [];

  while (!round.isFinished) {
    const abs = round.currentTurn;
    const rel = relativeSeatOf(abs, 'north');
    const absTeam: 'northSouth' | 'eastWest' = rel % 2 === 0 ? 'northSouth' : 'eastWest';
    const isHeadSeat = absTeam === headTeam;
    const decided = decideAction(round, abs, isHeadSeat, assets);
    if (decided.headChoice) headChoices += 1;
    if (decided.diverged) {
      headDiverges += 1;
      if (judge && decided.baseAction !== undefined) {
        const branchReward = (action: Combo | 'pass'): number => {
          const fork = round.clone();
          applyAction(fork, abs, action);
          continueWithBasePolicy(fork, assets);
          const result = fork.result;
          if (result === null) throw new Error('judge: 分叉对局未结束');
          return equityRewardFor(descriptor, headTeam, assets, result);
        };
        const headActionReward = branchReward(decided.action);
        const baseActionReward = branchReward(decided.baseAction);
        flipDeltas.push(headActionReward - baseActionReward);
      }
    }
    applyAction(round, abs, decided.action);
  }

  const result = round.result;
  if (result === null) throw new Error('eval: result 为空');
  const rewardHead = equityRewardFor(descriptor, headTeam, assets, result);
  return { rewardHead, headDiverges, headChoices, flipDeltas };
}

export interface JudgeSummary {
  /** 改判点总数（头贪心选候选 2 而基座选候选 1 的决策点） */
  readonly flips: number;
  /** 改判点平均权益差：头动作分叉 − 基座动作分叉（分叉后四家均按基座贪心续打） */
  readonly meanFlipDelta: number;
  readonly ciLow: number;
  readonly ciHigh: number;
  readonly std: number;
  readonly positive: number;
  readonly negative: number;
}

export interface EvalSummary {
  readonly pairs: number;
  readonly games: number;
  readonly meanEquityDelta: number;
  readonly ciLow: number;
  readonly ciHigh: number;
  readonly std: number;
  readonly headDivergenceRate: number;
  readonly headChoices: number;
  readonly headDiverges: number;
  readonly pairValues: readonly number[];
  readonly judge?: JudgeSummary;
  /** 改判点原始权益差（供分片合并/复核；--judge 时存在） */
  readonly judgeDeltas?: readonly number[];
  readonly elapsedMs: number;
}

export function summarizeFlipDeltas(deltas: readonly number[]): JudgeSummary {
  const flips = deltas.length;
  if (flips === 0) {
    return { flips: 0, meanFlipDelta: 0, ciLow: 0, ciHigh: 0, std: 0, positive: 0, negative: 0 };
  }
  const mean = deltas.reduce((a, b) => a + b, 0) / flips;
  const variance =
    flips > 1 ? deltas.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (flips - 1) : 0;
  const std = Math.sqrt(Math.max(0, variance));
  const half = 1.96 * (std / Math.sqrt(flips));
  return {
    flips,
    meanFlipDelta: mean,
    ciLow: mean - half,
    ciHigh: mean + half,
    std,
    positive: deltas.filter((v) => v > 0).length,
    negative: deltas.filter((v) => v < 0).length,
  };
}

export function runEvalPairs(options: {
  readonly pairs: number;
  readonly seed: number;
  readonly headPath: string;
  readonly descriptorsPath: string;
  readonly pairOffset?: number;
  readonly headBackend?: HeadBackend;
  readonly headKernelPath?: string | null;
  readonly judge?: boolean;
}): EvalSummary {
  const startedAt = Date.now();
  const assets = loadEvalAssets({
    headPath: options.headPath,
    descriptorsPath: options.descriptorsPath,
    headBackend: options.headBackend,
    headKernelPath: options.headKernelPath,
  });
  const judge = options.judge === true;
  const pairValues: number[] = [];
  const judgeDeltas: number[] = [];
  let headDiverges = 0;
  let headChoices = 0;
  let games = 0;
  const offset = options.pairOffset ?? 0;
  for (let i = 0; i < options.pairs; i += 1) {
    const pairIndex = offset + i;
    const selRng = mulberry32((options.seed + Math.imul(pairIndex + 1, 0x9e3779b1)) >>> 0);
    const descriptor =
      assets.descriptors[Math.floor(selRng() * assets.descriptors.length) % assets.descriptors.length];
    const dealSeed = (options.seed ^ Math.imul(pairIndex + 1, 0x85ebca6b)) >>> 0;
    const g0 = playEvalGame(descriptor, mulberry32(dealSeed), 'northSouth', assets, judge);
    const g1 = playEvalGame(descriptor, mulberry32(dealSeed), 'eastWest', assets, judge);
    games += 2;
    headDiverges += g0.headDiverges + g1.headDiverges;
    headChoices += g0.headChoices + g1.headChoices;
    pairValues.push((g0.rewardHead + g1.rewardHead) / 2);
    if (judge) {
      for (const d of g0.flipDeltas) judgeDeltas.push(d);
      for (const d of g1.flipDeltas) judgeDeltas.push(d);
    }
  }
  const n = Math.max(1, pairValues.length);
  const mean = pairValues.reduce((a, b) => a + b, 0) / n;
  const variance = pairValues.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, n - 1);
  const std = Math.sqrt(Math.max(0, variance));
  const half = 1.96 * (std / Math.sqrt(n));
  const summary: EvalSummary = {
    pairs: options.pairs,
    games,
    meanEquityDelta: mean,
    ciLow: mean - half,
    ciHigh: mean + half,
    std,
    headDivergenceRate: headChoices > 0 ? headDiverges / headChoices : 0,
    headChoices,
    headDiverges,
    pairValues,
    ...(judge ? { judge: summarizeFlipDeltas(judgeDeltas), judgeDeltas } : {}),
    elapsedMs: Date.now() - startedAt,
  };
  logEvalSummary(summary);
  return summary;
}

function logEvalSummary(summary: EvalSummary): void {
  const judgeText = summary.judge
    ? ` judgeFlips=${summary.judge.flips} meanFlipΔ=${summary.judge.meanFlipDelta.toFixed(4)} ` +
      `CI[${summary.judge.ciLow.toFixed(4)}, ${summary.judge.ciHigh.toFixed(4)}]`
    : '';
  console.log(
    `[eval] pairs=${summary.pairs} games=${summary.games} meanΔ=${summary.meanEquityDelta.toFixed(4)} ` +
      `CI[${summary.ciLow.toFixed(4)}, ${summary.ciHigh.toFixed(4)}] ` +
      `headDivergence=${(summary.headDivergenceRate * 100).toFixed(2)}% ` +
      `choices=${summary.headChoices}${judgeText} elapsed=${(summary.elapsedMs / 1000).toFixed(1)}s`,
  );
}

function spawnEvalShard(script: string, args: readonly string[]): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [script, ...args], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk: Buffer) => {
      stdout += chunk.toString();
    });
    child.stderr.on('data', (chunk: Buffer) => {
      stderr += chunk.toString();
    });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`eval shard 失败 rc=${code}: ${(stderr || stdout).slice(-1500)}`));
    });
  });
}

function mergeEvalSummaries(parts: readonly EvalSummary[], elapsedMs: number): EvalSummary {
  const pairValues: number[] = [];
  const judgeDeltas: number[] = [];
  let games = 0;
  let headChoices = 0;
  let headDiverges = 0;
  let anyJudge = false;
  for (const part of parts) {
    for (const v of part.pairValues) pairValues.push(v);
    games += part.games;
    headChoices += part.headChoices;
    headDiverges += part.headDiverges;
    if (part.judge !== undefined) {
      anyJudge = true;
      if (part.judgeDeltas) {
        for (const d of part.judgeDeltas) judgeDeltas.push(d);
      }
    }
  }
  const n = Math.max(1, pairValues.length);
  const mean = pairValues.reduce((a, b) => a + b, 0) / n;
  const variance = pairValues.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, n - 1);
  const std = Math.sqrt(Math.max(0, variance));
  const half = 1.96 * (std / Math.sqrt(n));
  return {
    pairs: pairValues.length,
    games,
    meanEquityDelta: mean,
    ciLow: mean - half,
    ciHigh: mean + half,
    std,
    headDivergenceRate: headChoices > 0 ? headDiverges / headChoices : 0,
    headChoices,
    headDiverges,
    pairValues,
    ...(anyJudge ? { judge: summarizeFlipDeltas(judgeDeltas), judgeDeltas } : {}),
    elapsedMs,
  };
}

/** eval CLI 入口（node 直接运行/打包后运行）；支持 --workers N 分片并行与 --judge 改判裁判 */
export async function runEvalCli(argv: readonly string[]): Promise<EvalSummary> {
  const arg = (name: string, fallback = ''): string => {
    const i = argv.indexOf(name);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : fallback;
  };
  const headBackendRaw = arg('--head-backend', '');
  if (headBackendRaw !== '' && headBackendRaw !== 'auto' && headBackendRaw !== 'wasm' && headBackendRaw !== 'js') {
    throw new Error(`evalCli: 非法 --head-backend=${headBackendRaw}（可选 auto|wasm|js）`);
  }
  const headKernelRaw = arg('--head-kernel', '');
  const headPath = arg('--head');
  const descriptorsPath = arg('--descriptors', 'scripts/ai_danzero/out/episodeDescriptors.json');
  const pairs = Number(arg('--pairs', '100'));
  const seed = Number(arg('--seed', '777'));
  const pairOffset = Number(arg('--pair-offset', '0'));
  const workersRaw = Number(arg('--workers', '1'));
  const workers = Number.isFinite(workersRaw) ? Math.floor(workersRaw) : 1;
  const judge = argv.includes('--judge');
  const out = arg('--out');
  if (workers <= 1 || pairs <= 1) {
    const summary = runEvalPairs({
      pairs,
      seed,
      headPath,
      descriptorsPath,
      pairOffset,
      judge,
      headBackend: (headBackendRaw === '' ? undefined : headBackendRaw) as HeadBackend | undefined,
      headKernelPath: headKernelRaw === '' ? undefined : headKernelRaw,
    });
    if (out !== '') writeFileSync(out, JSON.stringify(summary, null, 1));
    return summary;
  }
  const script = process.argv[1];
  if (!script) throw new Error('evalCli: 无法定位当前脚本路径（并行模式）');
  const shardCount = Math.min(workers, pairs);
  const tmpDir = mkdtempSync(join(tmpdir(), 'gdv3-eval-'));
  const startedAt = Date.now();
  const base = Math.floor(pairs / shardCount);
  const rem = pairs % shardCount;
  let cursor = pairOffset;
  const tasks: Promise<void>[] = [];
  const partPaths: string[] = [];
  for (let i = 0; i < shardCount; i += 1) {
    const n = base + (i < rem ? 1 : 0);
    const offset = cursor;
    cursor += n;
    const partPath = join(tmpDir, `part_${i}.json`);
    partPaths.push(partPath);
    const childArgs = [
      '--pairs', String(n),
      '--seed', String(seed),
      '--head', headPath,
      '--descriptors', descriptorsPath,
      '--pair-offset', String(offset),
      '--workers', '1',
      '--out', partPath,
    ];
    if (judge) childArgs.push('--judge');
    if (headBackendRaw !== '') childArgs.push('--head-backend', headBackendRaw);
    if (headKernelRaw !== '') childArgs.push('--head-kernel', headKernelRaw);
    tasks.push(spawnEvalShard(script, childArgs));
  }
  await Promise.all(tasks);
  const parts = partPaths.map((p) => JSON.parse(readFileSync(p, 'utf8')) as EvalSummary);
  const merged = mergeEvalSummaries(parts, Date.now() - startedAt);
  rmSync(tmpDir, { recursive: true, force: true });
  logEvalSummary(merged);
  if (out !== '') writeFileSync(out, JSON.stringify(merged, null, 1));
  return merged;
}
