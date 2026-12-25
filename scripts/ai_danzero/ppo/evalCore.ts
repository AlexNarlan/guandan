/// <reference types="node" />
/**
 * 评估：训练后残差头（贪心 argmax） vs 基座 DanZero（argmax）——单局配对权益增量。
 * 每个 pairIndex：同一描述符 + 同一发牌打两局（game0 头方=南北，game1 头方=东西）；
 * pair 值 = 头方两局权益增量均值；按 pair 独立 → mean ± 1.96·SD/√n。
 * 头方：基座 Q top-2（H0/H1/H6/H7 前置）→ logits=Q/τ+f → argmax；基座方：全候选 Q argmax。
 */
import { readFileSync, writeFileSync } from 'node:fs';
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

interface GameOutcome {
  readonly rewardHead: number;
  readonly headDiverges: number;
  readonly headChoices: number;
}

/** 打一局（headTeam 座位用头策略；另两座位基座 argmax；贪心无采样） */
function playEvalGame(
  descriptor: EpisodeDescriptor,
  dealRng: ReturnType<typeof mulberry32>,
  headTeam: 'northSouth' | 'eastWest',
  assets: EvalAssets,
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

  while (!round.isFinished) {
    const abs = round.currentTurn;
    const rel = relativeSeatOf(abs, 'north');
    const absTeam: 'northSouth' | 'eastWest' = rel % 2 === 0 ? 'northSouth' : 'eastWest';
    const isHeadSeat = absTeam === headTeam;
    const obs = observeRound(round, abs);
    const legal = legalActions(obs);
    let action: Combo | 'pass';

    if (legal.combos.length === 0) {
      action = 'pass';
    } else {
      const handSize = obs.hand.length;
      const finisher = legal.combos.find((c) => c.size === handSize);
      if (legal.combos.length === 1 && !legal.canPass) {
        action = legal.combos[0];
      } else if (finisher) {
        action = finisher;
      } else {
        const safe = applyTeamSafetyRules(obs, legal.combos);
        if (safe.length === 0 && legal.canPass) {
          action = 'pass';
        } else {
          const baseCombos = safe.length > 0 ? safe : legal.combos;
          const candidates: Array<Combo | 'pass'> = [...baseCombos];
          if (legal.canPass) candidates.push('pass');
          if (candidates.length === 1) {
            action = candidates[0];
          } else {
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
            if (!isHeadSeat) {
              action = candidates[i1];
            } else {
              const logits = assets.head.forward(state, vecs[i1], vecs[i2], qs[i1], qs[i2]);
              const pickSecond = logits[1] > logits[0];
              headChoices += 1;
              if (pickSecond) headDiverges += 1;
              action = pickSecond ? candidates[i2] : candidates[i1];
            }
          }
        }
      }
    }
    if (action === 'pass') round.pass(abs);
    else round.play(abs, action.cards);
  }

  const result = round.result;
  if (result === null) throw new Error('eval: result 为空');
  const headState: MatchEquityState =
    headTeam === 'northSouth'
      ? { myLevel: nsLevel, oppLevel: ewLevel, activeIsMine: descriptor.state.activeIsMine }
      : { myLevel: ewLevel, oppLevel: nsLevel, activeIsMine: !descriptor.state.activeIsMine };
  const rewardHead = roundEquityReward(
    assets.equityTable,
    headState,
    result.winningTeam === headTeam ? 'me' : 'opp',
    result.upgrade,
  );
  return { rewardHead, headDiverges, headChoices };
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
  readonly pairValues: readonly number[];
  readonly elapsedMs: number;
}

export function runEvalPairs(options: {
  readonly pairs: number;
  readonly seed: number;
  readonly headPath: string;
  readonly descriptorsPath: string;
  readonly pairOffset?: number;
  readonly headBackend?: HeadBackend;
  readonly headKernelPath?: string | null;
}): EvalSummary {
  const startedAt = Date.now();
  const assets = loadEvalAssets({
    headPath: options.headPath,
    descriptorsPath: options.descriptorsPath,
    headBackend: options.headBackend,
    headKernelPath: options.headKernelPath,
  });
  const pairValues: number[] = [];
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
    const g0 = playEvalGame(descriptor, mulberry32(dealSeed), 'northSouth', assets);
    const g1 = playEvalGame(descriptor, mulberry32(dealSeed), 'eastWest', assets);
    games += 2;
    headDiverges += g0.headDiverges + g1.headDiverges;
    headChoices += g0.headChoices + g1.headChoices;
    pairValues.push((g0.rewardHead + g1.rewardHead) / 2);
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
    pairValues,
    elapsedMs: Date.now() - startedAt,
  };
  console.log(
    `[eval] pairs=${summary.pairs} games=${summary.games} meanΔ=${summary.meanEquityDelta.toFixed(4)} ` +
      `CI[${summary.ciLow.toFixed(4)}, ${summary.ciHigh.toFixed(4)}] ` +
      `headDivergence=${(summary.headDivergenceRate * 100).toFixed(2)}% elapsed=${(summary.elapsedMs / 1000).toFixed(1)}s`,
  );
  return summary;
}

/** eval CLI 入口（node 直接运行/打包后运行） */
export function runEvalCli(argv: readonly string[]): EvalSummary {
  const arg = (name: string, fallback = ''): string => {
    const i = argv.indexOf(name);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : fallback;
  };
  const headBackendRaw = arg('--head-backend', '');
  if (headBackendRaw !== '' && headBackendRaw !== 'auto' && headBackendRaw !== 'wasm' && headBackendRaw !== 'js') {
    throw new Error(`evalCli: 非法 --head-backend=${headBackendRaw}（可选 auto|wasm|js）`);
  }
  const headKernelRaw = arg('--head-kernel', '');
  const summary = runEvalPairs({
    pairs: Number(arg('--pairs', '100')),
    seed: Number(arg('--seed', '777')),
    headPath: arg('--head'),
    descriptorsPath: arg('--descriptors', 'scripts/ai_danzero/out/episodeDescriptors.json'),
    pairOffset: Number(arg('--pair-offset', '0')),
    headBackend: (headBackendRaw === '' ? undefined : headBackendRaw) as HeadBackend | undefined,
    headKernelPath: headKernelRaw === '' ? undefined : headKernelRaw,
  });
  const out = arg('--out');
  if (out !== '') writeFileSync(out, JSON.stringify(summary, null, 1));
  return summary;
}
