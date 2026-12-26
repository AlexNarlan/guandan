/// <reference types="node" />
/**
 * 级别不对称（双队独立级数）编码护栏（审计补充意见的「隐患检查」）：
 * 当前单局基准两边级别总是相同（2 对 2）→「我方级数 / 对方级数」写反也测不出来。
 * 本文件在 **两队级别不同** 的局面下校验：
 *  A. `observeRound` + `encodeState`：四个座位各自视角的 self_level / opponent_level / current_level one-hot；
 *     显式 levelContext 与自动读取 teamLevels 逐位一致；把两队级数交换后编码必须不同（保证测试能抓到写反）。
 *  B. 模拟节点编码 ≡ 真实对局编码（对四个行动者分别比对；基准观察者故意取非 north 座位 east，
 *     覆盖「绝对南北/东西」与「观察者相对」两套坐标系混用风险）——rollout 续打使用的正是这条重建链路。
 *  C. 残局 rollout 层在级别不对称局面下可正常运行（根分别取高/低级别一方），给出的动作合法。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { deckCards } from '../../__tests__/helpers';
import { dealCards, mulberry32, teamOf } from '../../Deck';
import type { Seat as EngineSeat } from '../../Deck';
import { determineFirstLead, GameRound } from '../../GameRound';
import { NORMAL_RANKS } from '../../types';
import type { Level } from '../../types';
import { legalCombos, observeRound } from '../../ai_v2/adapter';
import { Belief } from '../../ai_v2/belief';
import type { HiddenHands } from '../../ai_v2/belief';
import { DEFAULT_AI_CONFIG } from '../../ai_v2/config';
import { engineSeatOf } from '../../ai_v2/seats';
import { GameSimulator } from '../../ai_v2/simulator';
import type { Card, PlayRecord } from '../../ai_v2/types';
import { DANZERO_STATE_BLOCKS, encodeState } from '../DanZeroEncoder';
import { DanZeroModel } from '../DanZeroModel';
import { DanZeroSearchAgent } from '../DanZeroSearchAgent';
import {
  createMatchEquityTable,
  matchEquityStateOf,
  swingFactor,
} from '../MatchEquity';
import type { MatchEquityState } from '../MatchEquity';
import {
  decideSearch,
  reconstructObservation,
  searchParametersForTier,
} from '../DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../DanZeroSearchEngine';
import { DanZeroWasmKernel } from '../wasm/kernel';

const TEAM_LEVELS = { northSouth: '5', eastWest: 'Q' } as const;
const ACTIVE_LEVEL: Level = 'Q'; // 本局打东西队的 Q（东西上一局获胜）
const SKEW_SEED = 777;

/** 打几步（确定性）得到带历史与桌面牌的中局状态；两队级别保持不对称 */
function playSkewedRound(): GameRound {
  const deal = dealCards(ACTIVE_LEVEL, mulberry32(SKEW_SEED));
  const round = new GameRound({
    level: ACTIVE_LEVEL,
    roundNumber: 2,
    hands: deal.hands,
    firstLead: determineFirstLead({
      roundNumber: 2,
      level: ACTIVE_LEVEL,
      markedCardOwner: deal.markedCardOwner,
    }),
    teamLevels: { ...TEAM_LEVELS },
  });
  const rng = mulberry32(SKEW_SEED + 1);
  for (let step = 0; step < 8; step += 1) {
    if (round.isFinished) break;
    const abs = round.currentTurn;
    const obs = observeRound(round, abs);
    const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
    if (legal.combos.length === 0) {
      round.pass(abs);
      continue;
    }
    if (legal.canPass && rng() < 0.35) {
      round.pass(abs);
      continue;
    }
    const pick = legal.combos[Math.floor(rng() * legal.combos.length)];
    round.play(abs, pick.cards);
  }
  expect(round.isFinished).toBe(false);
  return round;
}

function blockOffset(name: string): number {
  const block = DANZERO_STATE_BLOCKS.find((b) => b.name === name);
  if (!block) throw new Error(`未知特征块 ${name}`);
  return block.offset;
}

function oneHotIndices(state: Float32Array, offset: number, length: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < length; i += 1) {
    if (state[offset + i] === 1) out.push(i);
  }
  return out;
}

function expectStatesEqual(actual: Float32Array, expected: Float32Array, label: string): void {
  expect(actual.length, `${label} 长度`).toBe(expected.length);
  for (let i = 0; i < expected.length; i += 1) {
    if (actual[i] !== expected[i]) {
      expect(actual[i], `${label} idx=${i}(${DANZERO_STATE_BLOCKS.find((b) => i >= b.offset && i < b.offset + b.length)?.name ?? '?'})`).toBe(expected[i]);
    }
  }
}

const VIEWERS: readonly EngineSeat[] = ['north', 'east', 'south', 'west'];

describe('级别不对称 — 编码口径（四个座位视角）', () => {
  it('self_level / opponent_level / current_level 按观察者所在队正确填入；与显式 levelContext 逐位一致', () => {
    const round = playSkewedRound();
    const selfOff = blockOffset('self_level');
    const oppOff = blockOffset('opponent_level');
    const curOff = blockOffset('current_level');
    for (const viewer of VIEWERS) {
      const obs = observeRound(round, viewer);
      expect(obs.teamLevels).toEqual({
        northSouth: TEAM_LEVELS.northSouth,
        eastWest: TEAM_LEVELS.eastWest,
        selfTeam: teamOf(viewer),
      });
      const own: Level = teamOf(viewer) === 'northSouth' ? TEAM_LEVELS.northSouth : TEAM_LEVELS.eastWest;
      const other: Level = teamOf(viewer) === 'northSouth' ? TEAM_LEVELS.eastWest : TEAM_LEVELS.northSouth;
      const state = encodeState(obs);
      expect(oneHotIndices(state, selfOff, 13), `${viewer} self_level`).toEqual([NORMAL_RANKS.indexOf(own)]);
      expect(oneHotIndices(state, oppOff, 13), `${viewer} opponent_level`).toEqual([NORMAL_RANKS.indexOf(other)]);
      expect(oneHotIndices(state, curOff, 13), `${viewer} current_level`).toEqual([NORMAL_RANKS.indexOf(ACTIVE_LEVEL)]);
      // 显式 levelContext 覆盖与自动推导逐位一致
      expectStatesEqual(encodeState(obs, { selfLevel: own, opponentLevel: other }), state, `${viewer} 显式 vs 自动`);
      // 反向保障：若把两队级数写反，编码必然不同（此测试能抓到级别互换 bug）
      const swapped = encodeState(obs, { selfLevel: other, opponentLevel: own });
      expect(Array.from(swapped)).not.toEqual(Array.from(state));
    }
  });
});

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS = readFileSync(WEIGHTS_PATH);
const MODEL = new DanZeroModel(WEIGHTS, {
  backend: 'wasm',
  wasmKernel: DanZeroWasmKernel.instantiate(readFileSync(KERNEL_PATH), WEIGHTS),
});

describe('级别不对称 — 模拟节点编码 ≡ 真实对局编码（四个行动者）', () => {
  it('以非 north 观察者（east）为根重建；四个行动者视角均与真实 observeRound 逐位一致', () => {
    const round = playSkewedRound();
    const baseViewer: EngineSeat = 'east';
    const baseObs = observeRound(round, baseViewer);
    const world: HiddenHands = {
      1: [...round.handOf(engineSeatOf(1, baseViewer))],
      2: [...round.handOf(engineSeatOf(2, baseViewer))],
      3: [...round.handOf(engineSeatOf(3, baseViewer))],
    };
    const sim = GameSimulator.fromObservation(baseObs, world);
    const selfOff = blockOffset('self_level');
    const oppOff = blockOffset('opponent_level');
    for (const mover of [0, 1, 2, 3] as const) {
      const rec = reconstructObservation(
        sim,
        mover,
        baseObs.playHistory as readonly PlayRecord[],
        baseObs,
      );
      const absMover = engineSeatOf(mover, baseViewer);
      const expected = observeRound(round, absMover);
      expect(rec.teamLevels, `mover=${mover} teamLevels`).toEqual(expected.teamLevels);
      expect(rec.teamLevels?.selfTeam).toBe(teamOf(absMover));
      expect(rec.level).toBe(ACTIVE_LEVEL);
      expect(rec.handCounts).toEqual(expected.handCounts);
      expect(rec.finishedOrder).toEqual(expected.finishedOrder);
      expect([...rec.hand.map((c: Card) => c.id)].sort()).toEqual(
        [...expected.hand.map((c) => c.id)].sort(),
      );
      expectStatesEqual(encodeState(rec), encodeState(expected), `mover=${mover}`);
      // 行动者视角的 self_level / opponent_level 必须随行动者队伍切换（与根同队=Q/5，异队=5/Q）
      const stateRec = encodeState(rec);
      const ownLevel: Level =
        teamOf(absMover) === 'northSouth' ? TEAM_LEVELS.northSouth : TEAM_LEVELS.eastWest;
      const otherLevel: Level =
        teamOf(absMover) === 'northSouth' ? TEAM_LEVELS.eastWest : TEAM_LEVELS.northSouth;
      expect(oneHotIndices(stateRec, selfOff, 13), `mover=${mover} self_level`).toEqual([
        NORMAL_RANKS.indexOf(ownLevel),
      ]);
      expect(oneHotIndices(stateRec, oppOff, 13), `mover=${mover} opponent_level`).toEqual([
        NORMAL_RANKS.indexOf(otherLevel),
      ]);
    }
  });
});

/** 极小手的级别不对称局面（总余牌 9，落在 rollout 窗口内；用于 rollout 层的编码链路 smoke） */
function tinySkewRound(
  teamLevels: { northSouth: Level; eastWest: Level },
  level: Level,
  firstLead: EngineSeat,
): GameRound {
  const cards = deckCards('S3', 'H5', 'S7', 'S4', 'S6', 'S9', 'SJ', 'S10', 'SQ');
  return new GameRound({
    level,
    roundNumber: 2,
    hands: {
      north: cards.slice(0, 3),
      east: cards.slice(3, 5),
      south: cards.slice(5, 7),
      west: cards.slice(7, 9),
    },
    firstLead,
    teamLevels: { ...teamLevels },
  });
}

describe('级别不对称 — 残局 rollout 层可正常运行（根分别取高/低级别一方）', () => {
  const cases: Array<{
    readonly label: string;
    readonly teamLevels: { northSouth: Level; eastWest: Level };
    readonly level: Level;
    readonly firstLead: EngineSeat;
  }> = [
    {
      label: '根=南北（自己级 Q，对手 5，本局打我方 Q）',
      teamLevels: { northSouth: 'Q', eastWest: '5' },
      level: 'Q',
      firstLead: 'north',
    },
    {
      label: '根=东西（自己级 5，对手 Q，本局打对手 Q）',
      teamLevels: { northSouth: '5', eastWest: 'Q' },
      level: 'Q',
      firstLead: 'east',
    },
  ];
  for (const c of cases) {
    it(`${c.label}：decideSearch 走 rollout 层并给出合法动作`, () => {
      const round = tinySkewRound(c.teamLevels, c.level, c.firstLead);
      const rootAbs = round.currentTurn;
      const obs = observeRound(round, rootAbs);
      const world: HiddenHands = {
        1: [...round.handOf(engineSeatOf(1, rootAbs))],
        2: [...round.handOf(engineSeatOf(2, rootAbs))],
        3: [...round.handOf(engineSeatOf(3, rootAbs))],
      };
      const params = {
        ...searchParametersForTier('balanced'),
        samples: 2,
        rolloutTotalCards: 30,
        rolloutWorlds: 2,
        rolloutCandidates: 2,
        rolloutMinWorlds: 2,
        rolloutMarginSE: 1.5,
        rolloutBudgetMs: 1_000_000,
        budgetMs: 1_000_000,
        rowBudget: undefined,
      };
      const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
      const result = decideSearch(obs, belief, MODEL, 'balanced', 'tactical', {
        params,
        now: () => 0,
        worlds: [world, world],
      });
      expect(result.mode).toBe('full');
      const r = result.stats.rollout;
      expect(r).toBeDefined();
      if (r) {
        expect(r.worlds).toBe(2);
        expect(r.candidates).toBeGreaterThanOrEqual(2);
      }
      const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
      const action = result.action;
      if (action === 'pass') {
        expect(legal.canPass).toBe(true);
      } else {
        expect(
          legal.combos.some(
            (combo) =>
              combo.type === action.type &&
              combo.key === action.key &&
              combo.size === action.size,
          ),
        ).toBe(true);
      }
    }, 60_000);
  }
});

describe('级别不对称 — rollout 终局权益化（matchEquity 上下文）', () => {
  function tinySetup(): {
    readonly obs: ReturnType<typeof observeRound>;
    readonly world: HiddenHands;
    readonly params: DanZeroSearchParameters;
  } {
    const round = tinySkewRound({ northSouth: 'Q', eastWest: '5' }, 'Q', 'north');
    const obs = observeRound(round, 'north');
    const world: HiddenHands = {
      1: [...round.handOf(engineSeatOf(1, 'north'))],
      2: [...round.handOf(engineSeatOf(2, 'north'))],
      3: [...round.handOf(engineSeatOf(3, 'north'))],
    };
    const params: DanZeroSearchParameters = {
      ...searchParametersForTier('balanced'),
      samples: 2,
      rolloutTotalCards: 30,
      rolloutWorlds: 2,
      rolloutCandidates: 2,
      rolloutMinWorlds: 2,
      rolloutMarginSE: 1.5,
      rolloutBudgetMs: 1_000_000,
      budgetMs: 1_000_000,
      rowBudget: undefined,
    };
    return { obs, world, params };
  }

  it('桩权益表：终局收益 = afterRound(...).equity（0/1）；上下文状态正确；rollout 均值落在 [0,1]', () => {
    const { obs, world, params } = tinySetup();
    const calls: Array<{ state: MatchEquityState; winner: 'me' | 'opp'; upgrade: 1 | 2 | 3 }> = [];
    const stub = {
      afterRound: (state: MatchEquityState, winner: 'me' | 'opp', upgrade: 1 | 2 | 3) => {
        calls.push({ state, winner, upgrade });
        return { matchWinner: null, next: state, equity: winner === 'me' ? 1 : 0 };
      },
    };
    const state = matchEquityStateOf(obs);
    expect(state).toEqual({ myLevel: 'Q', oppLevel: '5', activeIsMine: true });
    if (state === null) return;
    const result = decideSearch(
      obs,
      new Belief(DEFAULT_AI_CONFIG).update(obs),
      MODEL,
      'balanced',
      'tactical',
      { params, now: () => 0, worlds: [world, world], matchEquity: { table: stub, state } },
    );
    expect(result.mode).toBe('full');
    const r = result.stats.rollout;
    expect(r).toBeDefined();
    expect(calls.length).toBeGreaterThan(0);
    for (const call of calls) {
      expect(call.state).toEqual(state);
      expect([1, 2, 3]).toContain(call.upgrade);
    }
    if (r) {
      for (const mean of r.meanScores) {
        expect(mean).toBeGreaterThanOrEqual(0);
        expect(mean).toBeLessThanOrEqual(1);
      }
    }
  }, 60_000);

  it('真实权益表 + DanZeroSearchAgent.matchEquityTable：真实中局自动派生上下文并走 rollout（动作合法）', () => {
    const table = createMatchEquityTable();
    const round = playSkewedRound();
    const rootAbs = round.currentTurn;
    const obs = observeRound(round, rootAbs);
    const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
    const calls: MatchEquityState[] = [];
    const spy = {
      afterRound: (state: MatchEquityState, winner: 'me' | 'opp', upgrade: 1 | 2 | 3) => {
        calls.push(state);
        return table.afterRound(state, winner, upgrade);
      },
    };
    const params = {
      ...searchParametersForTier('balanced'),
      samples: 2,
      rolloutTotalCards: 200, // 强制进 rollout 窗口（真实中局总余牌 ~90）
      rolloutWorlds: 2,
      rolloutCandidates: 2,
      rolloutMinWorlds: 2,
      rolloutMarginSE: 1.5,
      rolloutBudgetMs: 2_000_000,
      budgetMs: 2_000_000,
      rowBudget: undefined,
    };
    const agent = new DanZeroSearchAgent({
      model: MODEL,
      params,
      tier: 'balanced',
      triggerMode: 'tactical',
      now: () => 0,
      useMinusOneForPassOnly: true,
      matchEquityTable: spy as unknown as ReturnType<typeof createMatchEquityTable>,
    });
    const action = agent.chooseAction(obs, legal.combos, legal.canPass);
    expect(agent.lastDecision?.stats.rollout).toBeDefined();
    expect(calls.length).toBeGreaterThan(0);
    expect(calls[0]).toEqual(matchEquityStateOf(obs));
    if (action === 'pass') {
      expect(legal.canPass).toBe(true);
    } else {
      expect(
        legal.combos.some(
          (combo) =>
            combo.type === action.type && combo.key === action.key && combo.size === action.size,
        ),
      ).toBe(true);
    }
  }, 120_000);
});

describe('级别不对称 — 按局面分配算力（adaptiveCompute，opt-in）', () => {
  /** 在指定级数/双方级数下打 8 步（确定性）得到带历史的中局 */
  function midRoundAt(
    level: Level,
    teamLevels: { northSouth: Level; eastWest: Level },
    seed: number,
  ): GameRound {
    const deal = dealCards(level, mulberry32(seed));
    const round = new GameRound({
      level,
      roundNumber: 2,
      hands: deal.hands,
      firstLead: determineFirstLead({
        roundNumber: 2,
        level,
        markedCardOwner: deal.markedCardOwner,
      }),
      teamLevels,
    });
    const rng = mulberry32(seed + 1);
    for (let step = 0; step < 8; step += 1) {
      if (round.isFinished) break;
      const abs = round.currentTurn;
      const obs = observeRound(round, abs);
      const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
      if (legal.combos.length === 0) {
        round.pass(abs);
        continue;
      }
      if (legal.canPass && rng() < 0.35) {
        round.pass(abs);
        continue;
      }
      round.play(abs, legal.combos[Math.floor(rng() * legal.combos.length)].cards);
    }
    return round;
  }

  it('effectiveParamsFor：仅 rollout 窗口内按 swing 缩放 samples/rolloutWorlds/rolloutMinWorlds/rolloutBudgetMs', () => {
    const table = createMatchEquityTable();
    const windowParams: DanZeroSearchParameters = {
      ...searchParametersForTier('balanced'),
      rolloutTotalCards: 200, // 强制进 rollout 窗口（K:K 中局总余牌 ~90）
      samples: 24,
      rolloutWorlds: 16,
      rolloutMinWorlds: 16,
      rolloutBudgetMs: 1200,
      rowBudget: 64,
    };
    const makeAgent = (overrides: {
      params?: DanZeroSearchParameters;
      table?: ReturnType<typeof createMatchEquityTable> | null;
      adaptive?: boolean;
    }) =>
      new DanZeroSearchAgent({
        model: MODEL,
        params: overrides.params ?? windowParams,
        tier: 'balanced',
        triggerMode: 'tactical',
        now: () => 0,
        useMinusOneForPassOnly: true,
        matchEquityTable: overrides.table === undefined ? table : overrides.table,
        adaptiveCompute: overrides.adaptive === true,
      });
    const agent = makeAgent({ adaptive: true });
    // K:K：swing ≈ 2.39× → 缩放
    const roundKK = midRoundAt('K', { northSouth: 'K', eastWest: 'K' }, 904);
    const obsKK = observeRound(roundKK, roundKK.currentTurn);
    const factor = swingFactor(table, matchEquityStateOf(obsKK)!);
    expect(factor).toBeGreaterThan(2);
    const scaled = agent.effectiveParamsFor(obsKK)!;
    expect(scaled.samples).toBe(Math.min(64, Math.round(windowParams.samples * factor)));
    expect(scaled.rolloutWorlds).toBe(Math.round(16 * factor));
    expect(scaled.rolloutMinWorlds).toBe(Math.round(16 * factor));
    expect(scaled.rolloutBudgetMs).toBe(Math.round(1200 * factor));
    // 2:2：因子 1 → 原样
    const round22 = midRoundAt('2', { northSouth: '2', eastWest: '2' }, 902);
    expect(agent.effectiveParamsFor(observeRound(round22, round22.currentTurn))).toBe(windowParams);
    // 非 rollout 窗口（balanced 默认窗口 40，K:K 中局总余牌 >40）→ 原样
    const defaultWindow: DanZeroSearchParameters = {
      ...searchParametersForTier('balanced'),
      rowBudget: 64,
    };
    expect(makeAgent({ params: defaultWindow, adaptive: true }).effectiveParamsFor(obsKK)).toBe(
      defaultWindow,
    );
    // adaptive 关闭 / 无权益表 → 原样
    expect(makeAgent({ adaptive: false }).effectiveParamsFor(obsKK)).toBe(windowParams);
    expect(makeAgent({ adaptive: true, table: null }).effectiveParamsFor(obsKK)).toBe(windowParams);
  });

  it('K:K 残局窗口：adaptive 缩放传到 rollout（worlds 2→预期值），动作合法；关闭时保持 2', () => {
    const table = createMatchEquityTable();
    const base: DanZeroSearchParameters = {
      ...searchParametersForTier('balanced'),
      samples: 2,
      rolloutTotalCards: 200,
      rolloutWorlds: 2,
      rolloutCandidates: 2,
      rolloutMinWorlds: 2,
      rolloutMarginSE: 1.5,
      rolloutBudgetMs: 2_000_000,
      budgetMs: 2_000_000,
      rowBudget: undefined,
    };
    const round = midRoundAt('K', { northSouth: 'K', eastWest: 'K' }, 904);
    const rootAbs = round.currentTurn;
    const obs = observeRound(round, rootAbs);
    const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
    const factor = swingFactor(table, matchEquityStateOf(obs)!);
    const expectedWorlds = Math.round(2 * factor);
    expect(expectedWorlds).toBeGreaterThan(2);
    const makeAgent = (adaptive: boolean) =>
      new DanZeroSearchAgent({
        model: MODEL,
        params: base,
        tier: 'balanced',
        triggerMode: 'tactical',
        now: () => 0,
        useMinusOneForPassOnly: true,
        matchEquityTable: table,
        adaptiveCompute: adaptive,
      });
    const adaptiveAgent = makeAgent(true);
    const adaptiveAction = adaptiveAgent.chooseAction(obs, legal.combos, legal.canPass);
    expect(adaptiveAgent.lastDecision?.stats.rollout).toBeDefined();
    expect(adaptiveAgent.lastDecision?.stats.rollout?.worlds).toBe(expectedWorlds);
    if (adaptiveAction === 'pass') {
      expect(legal.canPass).toBe(true);
    } else {
      expect(
        legal.combos.some(
          (combo) =>
            combo.type === adaptiveAction.type &&
            combo.key === adaptiveAction.key &&
            combo.size === adaptiveAction.size,
        ),
      ).toBe(true);
    }
    const offAgent = makeAgent(false);
    offAgent.chooseAction(obs, legal.combos, legal.canPass);
    expect(offAgent.lastDecision?.stats.rollout?.worlds).toBe(2);
  }, 180_000);
});

