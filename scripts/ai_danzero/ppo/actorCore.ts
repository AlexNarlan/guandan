/// <reference types="node" />
/**
 * PPO actor（TS/WASM 自对弈采样器）核心。
 *
 * 单局 episode：起始状态从整场存档描述符（episodeDescriptors.json）按出现比例采样；
 * 带上一局结果时执行进贡/还贡（TributeManager + hard 启发式还贡/智能挑牌）；
 * 基座 DanZero Q top-2 候选（H0/H1/H6/H7 前置）+ 残差头 logits=Q/τ+f 采样；
 * 结束奖励=权益增量 roundEquityReward（北南视角；东西取反），γ=1。
 *
 * 样本二进制格式（PPOD v1，小端）：
 *   header: 'PPOD' + u32 version=1
 *   episode: i32 episodeIndex, u32 nDecisions, n×decision(804B), footer(8B: f32 rewardNS, u8 winnerIsNS, u8 upgrade, pad2)
 *   decision 布局：f32 q1@0,q2@4,logprob@8; u8 chosen@16,seat@17; i8 state[513]@20;
 *     u8 a1[54]@533; u8 a2[54]@587; u8 perfect[162]@641; pad@803
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadAIConfig } from '../../../src/core/ai_v2/config';
import type { AIConfig } from '../../../src/core/ai_v2/config';
import { configForDifficulty } from '../../../src/core/ai_v2/difficulty';
import { HeuristicAgent } from '../../../src/core/ai_v2/decision';
import {
  legalActions,
  observeRound,
  observeTributeChoice,
  returnCardOptions,
} from '../../../src/core/ai_v2/adapter';
import { engineSeatOf, relativeSeatOf } from '../../../src/core/ai_v2/seats';
import { dealCards, mulberry32 } from '../../../src/core/Deck';
import { GameRound, determineFirstLead } from '../../../src/core/GameRound';
import type { RoundResult, TeamLevels } from '../../../src/core/GameRound';
import { beginTribute, completeTribute } from '../../../src/core/TributeManager';
import type { TributeChoiceStrategies } from '../../../src/core/TributeManager';
import { DanZeroModel } from '../../../src/core/ai_danzero/DanZeroModel';
import { encodeAction, encodeState, cardSlotOf } from '../../../src/core/ai_danzero/DanZeroEncoder';
import { applyTeamSafetyRules } from '../../../src/core/ai_danzero/DanZeroSearchEngine';
import {
  createMatchEquityTable,
  roundEquityReward,
} from '../../../src/core/ai_danzero/MatchEquity';
import type { MatchEquityState, MatchEquityTable } from '../../../src/core/ai_danzero/MatchEquity';
import { DanZeroWasmKernel } from '../../../src/core/ai_danzero/wasm/kernel';
import { ResidualHeadRuntime, logprob2, softmax2 } from './headRuntime';
import type { HeadBackend } from './headWasm';
import type { Card, Combo, Level } from '../../../src/core/types';
import type { Seat as RelSeat } from '../../../src/core/ai_v2/types';
import type { Seat as EngineSeat } from '../../../src/core/Deck';

export const SAMPLE_MAGIC = 'PPOD';
export const SAMPLE_VERSION = 1;
export const DECISION_BYTES = 804;
export const EPISODE_HEADER_BYTES = 8;
export const EPISODE_FOOTER_BYTES = 8;

export interface ActorAssets {
  readonly model: DanZeroModel;
  readonly head: ResidualHeadRuntime | null;
  readonly descriptors: readonly EpisodeDescriptor[];
  readonly equityTable: MatchEquityTable;
  readonly tributeStrategy: TributeChoiceStrategies;
  readonly tauFallback: number;
}

export interface EpisodeDescriptor {
  readonly state: {
    readonly nsLevel: Level;
    readonly ewLevel: Level;
    readonly activeLevel: Level;
    readonly activeIsMine: boolean;
  };
  readonly prev: null | {
    readonly first: EngineSeat;
    readonly second: EngineSeat;
    readonly third: EngineSeat | null;
    readonly fourth: EngineSeat | null;
    readonly isDoubleDown: boolean;
    readonly winningTeam: 'northSouth' | 'eastWest';
    readonly upgrade: 1 | 2 | 3;
    readonly lastPlace: readonly EngineSeat[];
    readonly tributeModeForNextRound: 'single' | 'double';
  };
}

export interface DecisionRecord {
  readonly q1: number;
  readonly q2: number;
  readonly logprob: number;
  readonly chosen: 0 | 1;
  readonly seat: RelSeat;
  readonly state: Int8Array;
  readonly a1: Uint8Array;
  readonly a2: Uint8Array;
  readonly perfect: Uint8Array;
}

export interface EpisodeResult {
  readonly episodeIndex: number;
  readonly decisions: readonly DecisionRecord[];
  readonly rewardNS: number;
  readonly winnerIsNS: boolean;
  readonly upgrade: 1 | 2 | 3;
}

/** 与 matchCore/App 一致的进贡还贡策略（标准规则：hard 启发式还贡；双贡还牌一一对应，无优先挑牌） */
export function defaultTributeStrategy(): TributeChoiceStrategies {
  const tuned = loadAIConfig(
    readFileSync(resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json'), 'utf8'),
  ) as AIConfig;
  const config = configForDifficulty('hard', tuned) as AIConfig;
  const heuristic = new HeuristicAgent({ config, name: 'ppo-tribute-ai' });
  return {
    chooseReturnCard: (hand, level) => {
      const options = returnCardOptions(hand, level);
      if (options.length === 0) return null;
      return heuristic.chooseReturn(observeTributeChoice(hand, level, 'north'), options);
    },
  };
}

export function loadActorAssets(options: {
  readonly headPath?: string | null;
  readonly descriptorsPath: string;
  readonly weightsPath?: string;
  readonly kernelPath?: string;
  readonly useWasm?: boolean;
  /** 残差头后端（默认 auto：优先 WASM SIMD，失败回退 JS） */
  readonly headBackend?: HeadBackend;
  /** 残差头 WASM 内核路径（null = 禁用内核，强制 JS） */
  readonly headKernelPath?: string | null;
}): ActorAssets {
  const weightsPath =
    options.weightsPath ?? resolve(process.cwd(), 'public/models/danzero_weights.bin');
  const kernelPath =
    options.kernelPath ?? resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
  const weights = readFileSync(weightsPath);
  let model: DanZeroModel;
  if (options.useWasm === false) {
    model = new DanZeroModel(weights);
  } else {
    const kernel = DanZeroWasmKernel.instantiate(readFileSync(kernelPath), weights);
    model = new DanZeroModel(weights, { backend: 'wasm', wasmKernel: kernel });
  }
  const raw = JSON.parse(readFileSync(options.descriptorsPath, 'utf8')) as {
    descriptors: EpisodeDescriptor[];
  };
  return {
    model,
    head: options.headPath
      ? ResidualHeadRuntime.fromFile(options.headPath, {
          backend: options.headBackend,
          kernelPath: options.headKernelPath,
        })
      : null,
    descriptors: raw.descriptors,
    equityTable: createMatchEquityTable(),
    tributeStrategy: defaultTributeStrategy(),
    tauFallback: 0.1,
  };
}

export function prevRoundResult(descriptor: EpisodeDescriptor): RoundResult {
  const prev = descriptor.prev;
  if (prev === null) throw new Error('prevRoundResult: 首局无上一局结果');
  const finishingOrder: EngineSeat[] = [prev.first, prev.second];
  if (prev.third !== null) finishingOrder.push(prev.third);
  if (prev.fourth !== null) finishingOrder.push(prev.fourth);
  return {
    roundNumber: 1,
    levelPlayed: descriptor.state.activeLevel,
    first: prev.first,
    second: prev.second,
    third: prev.third,
    fourth: prev.fourth,
    lastPlace: [...prev.lastPlace],
    finishingOrder,
    winningTeam: prev.winningTeam,
    upgrade: prev.upgrade,
    isDoubleDown: prev.isDoubleDown,
    winnerLevelBefore: descriptor.state.activeLevel,
    nextLevel: descriptor.state.activeLevel,
    teamLevelsAfter: {
      northSouth: descriptor.state.nsLevel,
      eastWest: descriptor.state.ewLevel,
    },
    passedA: false,
    tributeModeForNextRound: prev.tributeModeForNextRound,
  } as RoundResult;
}

function fillPerfectInfo(round: GameRound, actingRel: RelSeat): Uint8Array {
  const perfect = new Uint8Array(162);
  for (let k = 1; k <= 3; k += 1) {
    const otherRel = ((actingRel + k) % 4) as RelSeat;
    const otherAbs = engineSeatOf(otherRel, 'north');
    const hand = round.handOf(otherAbs);
    const base = (k - 1) * 54;
    for (const card of hand) {
      const slot = cardSlotOf(card as Card);
      if (slot >= 0 && slot < 54) perfect[base + slot] += 1;
    }
  }
  return perfect;
}

/** 跑一局单局 episode（确定性：同一 (seed, episodeIndex) → 同一局） */
export function runEpisode(
  episodeIndex: number,
  seed: number,
  assets: ActorAssets,
): EpisodeResult {
  const selRng = mulberry32((seed + Math.imul(episodeIndex + 1, 0x9e3779b1)) >>> 0);
  const dealRng = mulberry32((seed ^ Math.imul(episodeIndex + 1, 0x85ebca6b)) >>> 0);
  const playRng = mulberry32((seed + Math.imul(episodeIndex + 7, 0xc2b2ae35)) >>> 0);

  const dIndex = Math.floor(selRng() * assets.descriptors.length) % assets.descriptors.length;
  const descriptor = assets.descriptors[dIndex];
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
    const context = beginTribute({
      previousResult: prevRoundResult(descriptor),
      hands: deal.hands,
      level: activeLevel,
    });
    const settlement = completeTribute(context, {}, assets.tributeStrategy);
    hands = settlement.hands;
    firstLead = settlement.firstLead;
  }

  const round = new GameRound({
    level: activeLevel,
    roundNumber: descriptor.prev === null ? 1 : 2,
    hands,
    firstLead,
    teamLevels,
  });
  const decisions: DecisionRecord[] = [];

  while (!round.isFinished) {
    const abs = round.currentTurn;
    const rel = relativeSeatOf(abs, 'north');
    const obs = observeRound(round, abs);
    const legal = legalActions(obs);
    let chosenAction: Combo | 'pass';

    if (legal.combos.length === 0) {
      if (!legal.canPass) throw new Error('actor: legal 为空且不允许 pass');
      chosenAction = 'pass';
    } else {
      const handSize = obs.hand.length;
      const finisher = legal.combos.find((combo) => combo.size === handSize);
      if (legal.combos.length === 1 && !legal.canPass) {
        chosenAction = legal.combos[0];
      } else if (finisher) {
        chosenAction = finisher;
      } else {
        const safe = applyTeamSafetyRules(obs, legal.combos);
        if (safe.length === 0 && legal.canPass) {
          chosenAction = 'pass';
        } else {
          const baseCombos = safe.length > 0 ? safe : legal.combos;
          const candidates: Array<Combo | 'pass'> = [...baseCombos];
          if (legal.canPass) candidates.push('pass');
          if (candidates.length === 1) {
            chosenAction = candidates[0];
          } else {
            const state = encodeState(obs, undefined, { useMinusOneForPassOnly: true });
            const actionVecs = candidates.map((c) => encodeAction(c));
            const qs = assets.model.predictBatchWithSharedState(state, actionVecs);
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
            const q1 = qs[i1];
            const q2 = qs[i2];
            const logits: [number, number] = assets.head
              ? assets.head.forward(state, actionVecs[i1], actionVecs[i2], q1, q2)
              : [q1 / assets.tauFallback, q2 / assets.tauFallback];
            const probs = softmax2(logits);
            const sample: 0 | 1 = playRng() < probs[0] ? 0 : 1;
            chosenAction = sample === 0 ? candidates[i1] : candidates[i2];
            const lp = logprob2(logits, sample);
            decisions.push({
              q1,
              q2,
              logprob: lp,
              chosen: sample,
              seat: rel,
              state: Int8Array.from(state, (v) => Math.max(-128, Math.min(127, Math.round(v)))),
              a1: Uint8Array.from(actionVecs[i1], (v) => Math.round(v)),
              a2: Uint8Array.from(actionVecs[i2], (v) => Math.round(v)),
              perfect: fillPerfectInfo(round, rel),
            });
          }
        }
      }
    }
    if (chosenAction === 'pass') round.pass(abs);
    else round.play(abs, chosenAction.cards);
  }

  const result = round.result;
  if (result === null) throw new Error('actor: 对局结束但 result 为空');
  const eqState: MatchEquityState = {
    myLevel: nsLevel,
    oppLevel: ewLevel,
    activeIsMine: descriptor.state.activeIsMine,
  };
  const winnerIsNS = result.winningTeam === 'northSouth';
  const rewardNS = roundEquityReward(
    assets.equityTable,
    eqState,
    winnerIsNS ? 'me' : 'opp',
    result.upgrade,
  );
  return { episodeIndex, decisions, rewardNS, winnerIsNS, upgrade: result.upgrade };
}

/** 把 episodes 序列化为 PPOD v1 二进制 */
export function encodeSamples(episodes: readonly EpisodeResult[]): Buffer {
  const total = 8 + episodes.reduce(
    (acc, ep) => acc + EPISODE_HEADER_BYTES + ep.decisions.length * DECISION_BYTES + EPISODE_FOOTER_BYTES,
    0,
  );
  const buf = Buffer.alloc(total);
  buf.write(SAMPLE_MAGIC, 0, 'ascii');
  buf.writeUInt32LE(SAMPLE_VERSION, 4);
  let off = 8;
  for (const ep of episodes) {
    buf.writeInt32LE(ep.episodeIndex, off);
    buf.writeUInt32LE(ep.decisions.length, off + 4);
    off += EPISODE_HEADER_BYTES;
    for (const d of ep.decisions) {
      buf.writeFloatLE(d.q1, off);
      buf.writeFloatLE(d.q2, off + 4);
      buf.writeFloatLE(d.logprob, off + 8);
      buf.writeUInt8(d.chosen, off + 16);
      buf.writeUInt8(d.seat, off + 17);
      buf.set(d.state, off + 20);
      buf.set(d.a1, off + 533);
      buf.set(d.a2, off + 587);
      buf.set(d.perfect, off + 641);
      off += DECISION_BYTES;
    }
    buf.writeFloatLE(ep.rewardNS, off);
    buf.writeUInt8(ep.winnerIsNS ? 1 : 0, off + 4);
    buf.writeUInt8(ep.upgrade, off + 5);
    off += EPISODE_FOOTER_BYTES;
  }
  if (off !== total) throw new Error(`encodeSamples: 长度不一致 ${off}/${total}`);
  return buf;
}

export interface RunActorOptions {
  readonly seed: number;
  readonly episodes: number;
  readonly episodeOffset: number;
  readonly outPath: string;
  readonly summaryPath?: string;
  readonly headPath?: string | null;
  readonly descriptorsPath: string;
  readonly weightsPath?: string;
  readonly kernelPath?: string;
  readonly useWasm?: boolean;
  readonly headBackend?: HeadBackend;
  readonly headKernelPath?: string | null;
}

export interface ActorSummary {
  readonly seed: number;
  readonly episodeOffset: number;
  readonly episodes: number;
  readonly decisions: number;
  readonly meanDecisionsPerEpisode: number;
  readonly meanRewardNS: number;
  readonly stdRewardNS: number;
  readonly nsWinRate: number;
  readonly meanRewardPerDecision: number;
  readonly fileBytes: number;
}

/** 运行一批 episodes 并写 PPOD 样本文件（actor CLI 与测试共用） */
export function runActorBatch(options: RunActorOptions): ActorSummary {
  const assets = loadActorAssets({
    headPath: options.headPath ?? null,
    descriptorsPath: options.descriptorsPath,
    weightsPath: options.weightsPath,
    kernelPath: options.kernelPath,
    useWasm: options.useWasm,
    headBackend: options.headBackend,
    headKernelPath: options.headKernelPath,
  });
  const results: EpisodeResult[] = [];
  for (let i = 0; i < options.episodes; i += 1) {
    results.push(runEpisode(options.episodeOffset + i, options.seed, assets));
  }
  const buf = encodeSamples(results);
  writeFileSync(options.outPath, buf);
  const n = results.length;
  const rewards = results.map((r) => r.rewardNS);
  const meanReward = rewards.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const variance =
    rewards.reduce((acc, r) => acc + (r - meanReward) ** 2, 0) / Math.max(1, n - 1);
  const decisions = results.reduce((acc, r) => acc + r.decisions.length, 0);
  const summary: ActorSummary = {
    seed: options.seed,
    episodeOffset: options.episodeOffset,
    episodes: n,
    decisions,
    meanDecisionsPerEpisode: decisions / Math.max(1, n),
    meanRewardNS: meanReward,
    stdRewardNS: Math.sqrt(Math.max(0, variance)),
    nsWinRate: results.filter((r) => r.winnerIsNS).length / Math.max(1, n),
    meanRewardPerDecision: decisions > 0 ? rewards.reduce((acc, r, i) => acc + r * results[i].decisions.length, 0) / decisions : 0,
    fileBytes: buf.length,
  };
  if (options.summaryPath) writeFileSync(options.summaryPath, JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary));
  return summary;
}
