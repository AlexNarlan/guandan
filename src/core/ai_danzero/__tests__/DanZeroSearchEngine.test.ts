/// <reference types="node" />
/**
 * DanZeroSearchEngine 单测：
 * - H0 / H1 短路；
 * - 决策合法性（返回动作必须来自合法集合或 pass）；
 * - 档位参数、残局判定、战术触发判定、种子可复现；
 * - 根候选 / 世界块评估（evaluateSearchChunk / rootCandidateActions）。
 * 不含慢速对战赛。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { deckCards } from '../../__tests__/helpers';
import { dealCards, mulberry32 } from '../../Deck';
import type { Seat as EngineSeat, Rng } from '../../Deck';
import { GameRound } from '../../GameRound';
import { comboFromHand, legalCombos, observeRound } from '../../ai_v2/adapter';
import { DEFAULT_AI_CONFIG } from '../../ai_v2/config';
import { Belief } from '../../ai_v2/belief';
import type { HiddenHands } from '../../ai_v2/belief';
import { GameSimulator } from '../../ai_v2/simulator';
import { relativeSeatOf } from '../../ai_v2/seats';
import type { Card, Combo, Observation, PlayRecord, Seat } from '../../ai_v2/types';
import { DanZeroModel } from '../DanZeroModel';
import { encodeAction, encodeState, getUseMinusOneForPassOnly } from '../DanZeroEncoder';
import {
  applyTeamSafetyRules,
  decideSearch,
  evaluateSearchChunk,
  isEndgameByCounts,
  reconstructObservation,
  rootCandidateActions,
  searchParametersForTier,
  seedForObservation,
  shouldTriggerDeepSearch,
} from '../DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../DanZeroSearchEngine';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const MODEL = new DanZeroModel(readFileSync(WEIGHTS_PATH));

/** 各家剩余张数：三家之和 = 108 − 自己手牌（保证 belief 采样槽位与 unseen 一致） */
function countsFor(handLength: number): Record<Seat, number> {
  const others = 108 - handLength;
  const a = Math.floor(others / 3);
  const b = Math.floor((others - a) / 2);
  const c = others - a - b;
  return { 0: handLength, 1: a, 2: b, 3: c };
}

function observationOf(hand: readonly string[], level: '2'): Observation {
  // 用真实牌库 id：Belief 的 unseen 按牌 id 扣减，手牌 id 必须能在牌库里找到
  const handCards = deckCards(...hand);
  return Object.freeze({
    hand: Object.freeze(handCards),
    handCounts: Object.freeze(countsFor(handCards.length)),
    playHistory: Object.freeze([]),
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: Object.freeze([]),
    level,
    tribute: null,
  });
}

function quickParams(overrides: Partial<DanZeroSearchParameters> = {}): DanZeroSearchParameters {
  // rowBudget: undefined → 本文件按「只测 nodeBudget + budgetMs」的旧语义验证；行预算另有专测（DanZeroSearchBudget.test.ts）
  return { ...searchParametersForTier('deep'), samples: 1, budgetMs: 2000, nodeBudget: 200, rowBudget: undefined, ...overrides };
}

function seedRng(obs: Observation, params: DanZeroSearchParameters): Rng {
  return mulberry32(seedForObservation(obs, params.baseSeed));
}

function isValidPick(action: Combo | 'pass', legal: readonly Combo[], canPass: boolean): boolean {
  if (action === 'pass') return canPass;
  return legal.some((combo) => combo.key === action.key);
}

/**
 * 两张 Combo 是否等价（牌型 + 键 + 张数 + 牌张集合）。
 * decideSearch 内部会重新枚举合法动作，返回的对象与外部枚举的 legal 不是同一引用，故按值比较。
 */
function sameCombo(a: Combo | 'pass', b: Combo | 'pass'): boolean {
  if (a === 'pass' || b === 'pass') return a === b;
  return (
    a.type === b.type &&
    a.key === b.key &&
    a.size === b.size &&
    a.cards
      .map((card) => card.id)
      .sort()
      .join(',') ===
      b.cards
        .map((card) => card.id)
        .sort()
        .join(',')
  );
}

describe('H0 / H1 短路', () => {
  it('H0：唯一合法动作且不允许 pass → 直出，mode=shortcut', () => {
    const obs = observationOf(['S5'], '2');
    const legalInfo = legalCombos(obs.hand, obs.level, null);
    expect(legalInfo.combos).toHaveLength(1);
    expect(legalInfo.canPass).toBe(false);
    const result = decideSearch(obs, new Belief(DEFAULT_AI_CONFIG).update(obs), MODEL, 'deep', 'always');
    expect(result.mode).toBe('shortcut');
    expect(sameCombo(result.action, legalInfo.combos[0])).toBe(true);
  });

  it('H1：一手走完全部手牌 → 直接出完，mode=shortcut', () => {
    const obs = observationOf(['S5', 'C5'], '2');
    const finisher = legalCombos(obs.hand, obs.level, null).combos.find(
      (combo) => combo.size === obs.hand.length,
    );
    expect(finisher).toBeDefined();
    const result = decideSearch(obs, new Belief(DEFAULT_AI_CONFIG).update(obs), MODEL, 'deep', 'always');
    expect(result.mode).toBe('shortcut');
    expect(finisher && sameCombo(result.action, finisher)).toBe(true);
  });
});

describe('决策合法性', () => {
  it('每步必搜（always）返回的动作必来自合法集合（领出时非 pass）', () => {
    const obs = observationOf(['S5', 'C5', 'H10', 'D8'], '2');
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const legalInfo = legalCombos(obs.hand, obs.level, null);
    const result = decideSearch(obs, belief, MODEL, 'deep', 'always', { params: quickParams() });
    expect(result.mode).toBe('full');
    expect(result.stats.rootCandidates).toBeGreaterThanOrEqual(1);
    expect(result.stats.exploredNodes).toBeGreaterThanOrEqual(0);
    expect(result.action).not.toBe('pass'); // 领出必须出牌
    expect(isValidPick(result.action, legalInfo.combos, false)).toBe(true);
  });

  it('战术触发未命中 → 10ms 单步直觉（mode=quick），动作合法', () => {
    // 7 张手牌：不能一手走完（避免命中 H1 短路），也不到生死局（各家 > 5 张）
    const hand7 = ['S5', 'C5', 'H5', 'S6', 'C6', 'H6', 'D9'];
    const obs = observationOf(hand7, '2');
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const legalInfo = legalCombos(obs.hand, obs.level, null);
    const result = decideSearch(obs, belief, MODEL, 'balanced', 'tactical', {
      params: { ...searchParametersForTier('balanced'), tacticalQCloseMargin: 0, samples: 1, budgetMs: 2000, rowBudget: undefined },
    });
    expect(result.mode).toBe('quick');
    expect(result.timing.totalMs).toBeGreaterThanOrEqual(0);
    expect(isValidPick(result.action, legalInfo.combos, false)).toBe(true);
  });

  it('残局（有人 ≤6 张）战术触发 → 走深搜并给出合法动作', () => {
    const obs = observationOf(['S5', 'C5', 'H10', 'D8'], '2'); // 自己仅 4 张，触发生死局
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const legalInfo = legalCombos(obs.hand, obs.level, null);
    const result = decideSearch(obs, belief, MODEL, 'deep', 'tactical', { params: quickParams() });
    expect(result.mode).toBe('full');
    expect(isValidPick(result.action, legalInfo.combos, false)).toBe(true);
  });
});

describe('档位 / 残局 / 触发判定', () => {
  it('三档参数符合规格：极速 K12/D2、平衡 K24/D3~4、深算 K36/D4+残局加深', () => {
    expect(searchParametersForTier('speed').samples).toBe(12);
    expect(searchParametersForTier('speed').depth).toBe(2);
    expect(searchParametersForTier('speed').endgame).toBe(false);
    expect(searchParametersForTier('balanced').samples).toBe(24);
    expect([3, 4]).toContain(searchParametersForTier('balanced').depth);
    expect(searchParametersForTier('deep').samples).toBe(36);
    expect(searchParametersForTier('deep').depth).toBe(4);
    expect(searchParametersForTier('deep').endgame).toBe(true);
  });

  it('三档 topM 均为 3', () => {
    for (const tier of ['speed', 'balanced', 'deep'] as const) {
      expect(searchParametersForTier(tier).topM).toBe(3);
    }
  });

  it('isEndgameByCounts：总余牌 ≤ 阈值或任一家 ≤ 阈值即残局', () => {
    expect(isEndgameByCounts([5, 20, 20, 20], 20, 5)).toBe(true); // 有人 ≤5
    expect(isEndgameByCounts([6, 6, 6, 6], 20, 5)).toBe(false); // 无一家 ≤5 且总数 >20
    expect(isEndgameByCounts([6, 5, 5, 4], 20, 5)).toBe(true);
  });

  it('shouldTriggerDeepSearch：任一家 ≤ 6 张生死局必触发（7 张不因 fatal 触发）', () => {
    const params = searchParametersForTier('balanced');
    const obs6 = observationOf(['S5', 'C5', 'H10', 'D8', 'S3', 'H4'], '2'); // 手牌 6 张
    expect(shouldTriggerDeepSearch(obs6, params)).toBe(true);
    const obs7 = observationOf(['S5', 'C5', 'H10', 'D8', 'S3', 'H4', 'D6'], '2'); // 手牌 7 张
    expect(shouldTriggerDeepSearch(obs7, params)).toBe(false);
  });

  it('seedForObservation：同观测 + 同种子 → 同指纹（决策可复现）', () => {
    const obs = observationOf(['S5', 'C5', 'H10', 'D8'], '2');
    const s1 = seedForObservation(obs, 42);
    const s2 = seedForObservation(obs, 42);
    const s3 = seedForObservation(obs, 43);
    expect(s1).toBe(s2);
    expect(s1).not.toBe(s3);
  });
});

describe('根候选 / 世界块评估', () => {
  it('evaluateSearchChunk：sums/counts 与根候选对齐，且世界数正确', () => {
    const obs = observationOf(['S5', 'C5', 'H10', 'D8'], '2');
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    // 不触发预算截断（nodeBudget / budgetMs 给足、关掉残局加深），保证每个候选都能评估全部世界
    const params = quickParams({
      samples: 4,
      depth: 1,
      endgame: false,
      nodeBudget: 5_000,
      budgetMs: 10_000,
    });
    const rng = seedRng(obs, params);
    const worlds: import('../../ai_v2/belief').HiddenHands[] = [];
    for (let i = 0; i < 4; i += 1) worlds.push(belief.sampleHiddenHands(rng));
    const rootActions = rootCandidateActions(MODEL, obs, worlds[0], params, {});
    expect(rootActions.length).toBeGreaterThanOrEqual(1);
    const chunk = evaluateSearchChunk(MODEL, obs, worlds, rootActions, params, {});
    expect(chunk.sums).toHaveLength(rootActions.length);
    expect(chunk.counts).toHaveLength(rootActions.length);
    for (const count of chunk.counts) {
      expect(count).toBe(worlds.length);
    }
    expect(chunk.sampledWorlds).toBe(worlds.length);
  });
});

describe('团队安全底线 H6 / H7（不炸队友 / 领出禁炸）', () => {
  const LEVEL: Observation['level'] = '7';

  /** 桌面已有队友打出的对 9（相对座位 2），观察者轮到跟牌 */
  function partnerPairOnTable(): Combo {
    const partnerHand = deckCards('S9', 'C9');
    const pair = legalCombos(partnerHand, LEVEL, null).combos.find(
      (combo) => combo.type === 'pair',
    );
    if (!pair) throw new Error('构造失败：对 9 不是合法对子');
    return pair;
  }

  function observationWithTable(
    handSpecs: readonly string[],
    lastPlay: Combo | null,
    lastPlaySeat: Seat | null,
  ): Observation {
    const hand = deckCards(...handSpecs);
    return Object.freeze({
      hand: Object.freeze(hand),
      handCounts: Object.freeze(countsFor(hand.length)),
      playHistory: Object.freeze([]),
      lastPlay,
      lastPlaySeat,
      finishedOrder: Object.freeze([]),
      level: LEVEL,
      tribute: null,
    });
  }

  it('H6：队友在桌面 → 候选剔除全部炸弹类（同花顺 / 炸弹 / 天王炸都不炸队友）', () => {
    const table = partnerPairOnTable();
    // 手牌：5555 炸弹 + 对 10（对 10 能压对 9，属于安全候选）
    const obs = observationWithTable(['S5', 'C5', 'H5', 'D5', 'S10', 'C10'], table, 2);
    const legal = legalCombos(obs.hand, obs.level, table).combos;
    expect(legal.some((combo) => combo.type === 'bomb')).toBe(true);
    const safe = applyTeamSafetyRules(obs, legal);
    expect(safe.length).toBeGreaterThan(0);
    expect(safe.every((combo) => combo.type !== 'bomb')).toBe(true);
  });

  it('H6：队友在桌面且只有炸弹能压 → 单走 PASS（不炸队友），不走深搜', () => {
    const table = partnerPairOnTable();
    // 手牌：5555 炸弹 + 对 3（压不过对 9）→ 唯一候选就是炸弹
    const obs = observationWithTable(['S5', 'C5', 'H5', 'D5', 'S3', 'C3'], table, 2);
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const result = decideSearch(obs, belief, MODEL, 'deep', 'always', { params: quickParams() });
    expect(result.action).toBe('pass');
    expect(result.mode).toBe('shortcut');
    expect(result.reason).toContain('H6');
  });

  it('H7：领出时根候选不含炸弹类（有常规牌型就不用炸弹领出）', () => {
    const obs = observationWithTable(['S5', 'C5', 'H5', 'D5', 'S10', 'C10'], null, null);
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const params = quickParams({ samples: 1, nodeBudget: 200 });
    const rng = seedRng(obs, params);
    const probeWorld = belief.sampleHiddenHands(rng);
    const root = rootCandidateActions(MODEL, obs, probeWorld, params, {});
    expect(root.length).toBeGreaterThan(0);
    expect(root.includes('pass')).toBe(false); // 领出不允许 pass
    for (const action of root) {
      if (action === 'pass') continue;
      expect(action.type).not.toBe('bomb');
    }
  });

  it('编码口径按次覆盖：单步直觉与 useMinusOneForPassOnly 口径一致，且不改全局开关', () => {
    const obs = observationOf(['S5', 'C5', 'H5', 'S6', 'C6', 'H6', 'D9'], '2');
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const params = {
      ...searchParametersForTier('balanced'),
      tacticalQCloseMargin: 0,
      samples: 1,
      budgetMs: 2000,
      rowBudget: undefined,
    };
    const legalInfo = legalCombos(obs.hand, obs.level, obs.lastPlay);
    const safe = applyTeamSafetyRules(obs, legalInfo.combos);
    const candidates: (Combo | 'pass')[] = [
      ...(safe.length > 0 ? safe : legalInfo.combos),
      ...(legalInfo.canPass ? (['pass'] as const) : []),
    ];
    const expectedPick = (useSentinel: boolean): Combo | 'pass' => {
      const state = encodeState(obs, undefined, { useMinusOneForPassOnly: useSentinel });
      const scores = MODEL.predictBatchWithSharedState(
        state,
        candidates.map((candidate) => encodeAction(candidate)),
      );
      let best = 0;
      for (let i = 1; i < scores.length; i += 1) {
        if (scores[i] > scores[best]) best = i;
      }
      return candidates[best];
    };
    for (const flag of [false, true]) {
      const result = decideSearch(obs, belief, MODEL, 'balanced', 'tactical', {
        params,
        useMinusOneForPassOnly: flag,
      });
      expect(result.mode).toBe('quick');
      expect(sameCombo(result.action, expectedPick(flag))).toBe(true);
    }
    // 按次覆盖不影响全局开关（当前默认哨兵口径 true）
    expect(getUseMinusOneForPassOnly()).toBe(true);
  });

  it('H6：队友在桌面时根候选剔除炸弹并保留 PASS', () => {
    const table = partnerPairOnTable();
    const obs = observationWithTable(['S5', 'C5', 'H5', 'D5', 'S10', 'C10'], table, 2);
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const params = quickParams({ samples: 1, nodeBudget: 200 });
    const rng = seedRng(obs, params);
    const probeWorld = belief.sampleHiddenHands(rng);
    const root = rootCandidateActions(MODEL, obs, probeWorld, params, {});
    expect(root.includes('pass')).toBe(true);
    for (const action of root) {
      if (action === 'pass') continue;
      expect(action.type).not.toBe('bomb');
    }
  });
});

// ---------------------------------------------------------------------------
// E1 正确性护栏（Phase 1）：alpha-beta 等价性 + 模拟编码 ≡ 真实对局编码
// ---------------------------------------------------------------------------

describe('E1 正确性护栏', () => {
  it('alpha-beta 与纯 minimax 等价（同一世界/预算放开，sums/counts 逐值一致）', () => {
    const obs = observationOf(['S5', 'C5', 'H5', 'S6', 'C6', 'H6', 'D9', 'D10'], '2');
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const params = {
      ...quickParams(),
      samples: 1,
      depth: 2,
      endgame: false,
      nodeBudget: 1_000_000,
      budgetMs: 1_000_000,
    };
    const rng = seedRng(obs, params);
    const worlds: HiddenHands[] = [belief.sampleHiddenHands(rng)];
    const root = rootCandidateActions(MODEL, obs, worlds[0], params, {});
    expect(root.length).toBeGreaterThanOrEqual(2);
    const pruned = evaluateSearchChunk(MODEL, obs, worlds, root, params, {});
    const pure = evaluateSearchChunk(MODEL, obs, worlds, root, params, {
      disableAlphaBeta: true,
    });
    expect(pure.sums).toHaveLength(pruned.sums.length);
    for (let i = 0; i < pruned.sums.length; i += 1) {
      expect(pure.sums[i]).toBe(pruned.sums[i]);
      expect(pure.counts[i]).toBe(pruned.counts[i]);
    }
    // 纯 minimax 探索节点数应 ≥ 带剪枝（剪枝不得多走节点）
    expect(pure.exploredNodes).toBeGreaterThanOrEqual(pruned.exploredNodes);
  });

  interface Mirror {
    readonly level: '7';
    readonly round: GameRound;
    readonly sim: GameSimulator;
    readonly base: Observation;
    readonly history: PlayRecord[];
  }

  /** 用同一副牌同时建立真实对局（GameRound）与模拟器（GameSimulator，初始观测 + 真实暗牌） */
  function buildMirror(
    hands: Readonly<Record<EngineSeat, readonly Card[]>>,
    firstLead: EngineSeat,
  ): Mirror {
    const level = '7' as const;
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: {
        north: [...hands.north],
        east: [...hands.east],
        south: [...hands.south],
        west: [...hands.west],
      },
      firstLead,
    });
    const base = observeRound(round, 'north'); // 任何动作之前，观察者 = north（相对 0）
    const hidden: HiddenHands = {
      1: [...hands.east],
      2: [...hands.south],
      3: [...hands.west],
    };
    const sim = GameSimulator.fromObservation(base, hidden);
    return { level, round, sim, base, history: [] };
  }

  /** 同一步同时在真实对局与模拟器上执行，并把记录写入模拟历史（与 observeRound 派生的记录同构） */
  function playBoth(m: Mirror, action: readonly Card[] | 'pass'): void {
    const abs = m.round.currentTurn;
    const seat = relativeSeatOf(abs, 'north');
    const leading = m.round.lastValidMove === null;
    if (action === 'pass') {
      m.round.pass(abs);
      m.sim.apply('pass');
      m.history.push({
        seat,
        combo: null,
        remaining: m.round.handSizeOf(abs),
        leading: false,
      });
      return;
    }
    const played = m.round.play(abs, action);
    const combo = comboFromHand(played, m.level);
    m.sim.apply(combo);
    m.history.push({
      seat,
      combo,
      remaining: m.round.handSizeOf(abs),
      leading,
    });
  }

  /** 当前行动者（绝对座位）的「合法单张」；压不过则 PASS */
  function pickSingle(m: Mirror): Card[] | 'pass' {
    const abs = m.round.currentTurn;
    const last = m.round.lastValidMove;
    const previous = last ? comboFromHand(last, m.level) : null;
    const legal = legalCombos(m.round.handOf(abs), m.level, previous);
    const single = legal.combos.find((combo) => combo.type === 'single');
    return single ? [...single.cards] : 'pass';
  }

  /** 断言：北家行动时，「模拟重建观测 + encodeState」与「真实 observeRound + encodeState」逐位一致 */
  function expectMirrorEncodingsEqual(m: Mirror): void {
    expect(m.round.currentTurn).toBe('north');
    expect(m.sim.turnSeat()).toBe(0);
    const realObs = observeRound(m.round, 'north');
    expect(realObs.playHistory).toHaveLength(m.history.length);
    const simObs = reconstructObservation(m.sim, 0, m.history, m.base);
    const realState = encodeState(realObs);
    const simState = encodeState(simObs);
    expect(Array.from(simState)).toEqual(Array.from(realState));
    const realKeys = legalCombos(realObs.hand, realObs.level, realObs.lastPlay).combos.map(
      (combo) => combo.key,
    );
    const simKeys = legalCombos(simObs.hand, simObs.level, simObs.lastPlay).combos.map(
      (combo) => combo.key,
    );
    expect(simKeys).toEqual(realKeys);
  }

  it('模拟编码 ≡ 真实对局编码（中局：含 PASS 历史 / 只 PASS 过哨兵 / 对家台面）', () => {
    const deal = dealCards('7', mulberry32(20261224));
    const m = buildMirror(deal.hands, 'north');
    // 第 1 墩：北领单 → 东 PASS → 南（对家）压单 → 西 PASS → 北 PASS → 东 PASS（本墩结束）
    playBoth(m, pickSingle(m));
    playBoth(m, 'pass');
    const southBeat = pickSingle(m);
    expect(southBeat).not.toBe('pass');
    playBoth(m, southBeat);
    playBoth(m, 'pass');
    playBoth(m, 'pass');
    playBoth(m, 'pass');
    // 第 2 墩：南领单 → 西 PASS → 轮到北（对家台面）
    playBoth(m, pickSingle(m));
    playBoth(m, 'pass');
    expect(m.round.currentTurn).toBe('north');
    expectMirrorEncodingsEqual(m);
  });

  it('模拟编码 ≡ 真实对局编码（残局 + 接风 + 有人已出完）', () => {
    // 小牌局（残局）：北 2 张 / 东 3 张 / 南 2 张 / 西 1 张
    // 注：GameSimulator.fromObservation 以「观察者=0 为当前行动者」建局，故 firstLead 用 north。
    const pool = deckCards('S3', 'S5', 'H7', 'D8', 'S10', 'C9', 'HJ', 'S9');
    const hands = {
      north: [pool[0], pool[1]],
      east: [pool[2], pool[3], pool[4]],
      south: [pool[5], pool[6]],
      west: [pool[7]],
    };
    const m = buildMirror(hands, 'north');
    playBoth(m, pickSingle(m)); // 北领单（S3/S5）
    playBoth(m, 'pass'); // 东 PASS
    playBoth(m, 'pass'); // 南 PASS
    const westPlay = pickSingle(m);
    expect(westPlay).not.toBe('pass'); // 西用唯一一张压过 → 出完
    playBoth(m, westPlay);
    expect(m.round.finishedOrder).toEqual(['west']);
    playBoth(m, 'pass'); // 北 PASS
    playBoth(m, 'pass'); // 东 PASS
    playBoth(m, 'pass'); // 南 PASS → 接风：西的对家东家领出
    expect(m.round.currentTurn).toBe('east');
    playBoth(m, pickSingle(m)); // 东领单
    playBoth(m, 'pass'); // 南 PASS（西已出完跳过）→ 轮到北
    expect(m.round.currentTurn).toBe('north');
    expectMirrorEncodingsEqual(m);
  });
});

