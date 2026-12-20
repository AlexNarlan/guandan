import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { createDeck, mulberry32, shuffle } from '../../Deck';
import { evaluate } from '../../CardEvaluator';
import leafSource from '../leafEvaluation.ts?raw';
import searchSource from '../search.ts?raw';
import simulatorSource from '../simulator.ts?raw';
import { comboFromHand, comboPointOf, isBombClass, legalActions } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import type { AIConfig } from '../config';
import { buildContext, decideAction } from '../decision';
import { greedyDecompose, handScore } from '../decompose';
import { evaluateLeaf } from '../leafEvaluation';
import { buildSearchRoot, searchBest } from '../search';
import { GameSimulator } from '../simulator';
import type { Card, Combo, Level, Observation, Seat } from '../types';

// 单元测试用宽裕预算（2000ms），避免并行测试抢占 CPU 时预算抖动导致结果不稳定；预算行为另有专门用例
const SEARCH_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, useSearch: true, searchBudgetMs: 2000 };

function label(action: unknown): string {
  return action === 'pass'
    ? 'pass'
    : `${(action as Combo).type}@${comboPointOf(action as Combo)}x${(action as Combo).size}`;
}

function comboOf(specs: string[], level: Level = '2'): Combo {
  return comboFromHand(evaluate(cards(...specs), level)!, level);
}

interface Scenario {
  readonly hand: readonly Card[];
  readonly level?: Level;
  readonly table?: Combo | null;
  readonly tableSeat?: Seat | null;
  readonly counts: Record<Seat, number>;
  readonly unseen: readonly Card[];
  readonly knownSeats?: Partial<Record<Seat, readonly Card[]>>;
  readonly finishedOrder?: readonly Seat[];
}

function buildScenario(p: Scenario): { obs: Observation; belief: Belief; following: boolean } {
  const level = p.level ?? '2';
  const following = p.table !== undefined && p.table !== null;
  const obs: Observation = {
    hand: p.hand,
    handCounts: p.counts,
    playHistory: [],
    lastPlay: p.table ?? null,
    lastPlaySeat: p.tableSeat ?? null,
    finishedOrder: p.finishedOrder ?? [],
    level,
    tribute: null,
  };
  const belief = Belief.fromSnapshot({
    level,
    unseen: p.unseen,
    count: p.counts,
    known: {
      0: [],
      1: p.knownSeats?.[1] ?? [],
      2: p.knownSeats?.[2] ?? [],
      3: p.knownSeats?.[3] ?? [],
    },
  });
  return { obs, belief, following };
}

/** 一组固定的随机牌（用于非残局 / 触发条件测试） */
function deckHands(sizes: readonly number[], seed = 7): Card[][] {
  const deck = shuffle(createDeck(), mulberry32(seed));
  const hands: Card[][] = [];
  let cursor = 0;
  for (const size of sizes) {
    hands.push(deck.slice(cursor, cursor + size));
    cursor += size;
  }
  return hands;
}

// ---------------------------------------------------------------------------
// 验收：3 个残局（两个明显最优解 + 一个需要拦截炸弹）
// ---------------------------------------------------------------------------

describe('M5 残局搜索：3 个构造残局', () => {
  it('残局 1（明显最优解）：别拆对子——先领单 9 保留对 3 作最后一手（启发式拆对出单 3，搜索选单 9）', () => {
    const { obs, belief, following } = buildScenario({
      hand: cards('S3', 'H8', 'C9', 'S3'),
      counts: { 0: 4, 1: 4, 2: 3, 3: 0 },
      unseen: cards('S7', 'HJ', 'SQ', 'DA', 'C4', 'H4', 'D9'),
      finishedOrder: [3],
    });
    const legal = legalActions(obs).combos;

    const heuristic = decideAction(obs, legal, following, belief);
    expect(label(heuristic.action)).toBe('single@3x1'); // 启发式拆对 3 出单张 → 选错

    const searched = decideAction(obs, legal, following, belief, SEARCH_CONFIG);
    expect(label(searched.action)).toBe('single@9x1');
    expect(searched.reason).toMatch(/^search/);
    expect(following).toBe(false);
  });

  it('残局 2（明显最优解）：拦截下家报单——用 J 压住 5（下家只剩 10 无法出完），让对家 A 收尾（启发式选 9）', () => {
    const { obs, belief, following } = buildScenario({
      hand: cards('SJ', 'C9', 'S3'),
      table: comboOf(['C5']),
      tableSeat: 3,
      counts: { 0: 3, 1: 1, 2: 1, 3: 2 },
      unseen: cards('SQ', 'D7'),
      knownSeats: { 1: cards('S10'), 2: cards('SA') }, // 记牌：下家 10、对家 A
    });
    const legal = legalActions(obs).combos;

    const heuristic = decideAction(obs, legal, following, belief);
    expect(label(heuristic.action)).toBe('single@9x1'); // 启发式选 9 → 下家 10 出完头游

    const searched = decideAction(obs, legal, following, belief, SEARCH_CONFIG);
    expect(label(searched.action)).toBe('single@11x1');
    expect(searched.reason).toMatch(/^search/);
  });

  it('残局 3（拦截炸弹）：上家已出 4 张 K 炸弹，用级牌 2 的 4 张炸弹拦截（启发式 allowBomb 剔除 → pass）', () => {
    const level: Level = '2';
    const { obs, belief, following } = buildScenario({
      hand: cards('S2', 'C2', 'D2', 'S2', 'S3', 'C4', 'D5'),
      level,
      table: comboOf(['SK', 'CK', 'DK', 'HK'], level),
      tableSeat: 3,
      counts: { 0: 7, 1: 3, 2: 2, 3: 2 },
      unseen: cards('SJ', 'C10', 'D9', 'SA', 'SQ', 'C7', 'D8'),
    });
    const legal = legalActions(obs).combos;
    const bomb = legal.find((combo) => isBombClass(combo));
    expect(bomb).toBeTruthy();

    const heuristic = decideAction(obs, legal, following, belief);
    expect(heuristic.action).toBe('pass'); // allowBomb 条件全不满足 → pass（选错）

    const searched = decideAction(obs, legal, following, belief, SEARCH_CONFIG);
    expect(searched.action).not.toBe('pass');
    const picked = searched.action as Combo;
    expect(isBombClass(picked)).toBe(true);
    expect(picked.size).toBe(4);
    expect(picked.key).toBe(bomb!.key);
    expect(searched.reason).toMatch(/^search/);
  });
});

// ---------------------------------------------------------------------------
// 触发条件 / 开关 / 降级 / 确定性 / 合法性
// ---------------------------------------------------------------------------

describe('M5 基线决策与 M4 启发式一致（对照口径）', () => {
  it('3 个构造残局：buildSearchRoot 的 baselineIndex 动作 = decideAction(useSearch=false) 的动作', () => {
    const cases: Scenario[] = [
      {
        hand: cards('S6', 'C4'),
        counts: { 0: 2, 1: 3, 2: 2, 3: 3 },
        unseen: cards('S9', 'CJ', 'D3', 'SQ', 'H5', 'S10', 'DK', 'C7'),
      },
      {
        hand: cards('SJ', 'C9', 'S3'),
        table: comboOf(['C5']),
        tableSeat: 3,
        counts: { 0: 3, 1: 1, 2: 1, 3: 2 },
        unseen: cards('SQ', 'D7'),
        knownSeats: { 1: cards('S10'), 2: cards('SA') },
      },
      {
        hand: cards('S2', 'C2', 'D2', 'S2', 'S3', 'C4', 'D5'),
        level: '2',
        table: comboOf(['SK', 'CK', 'DK', 'HK'], '2'),
        tableSeat: 3,
        counts: { 0: 7, 1: 3, 2: 2, 3: 2 },
        unseen: cards('SJ', 'C10', 'D9', 'SA', 'SQ', 'C7', 'D8'),
      },
    ];
    const keyOf = (a: unknown): string =>
      a === 'pass' ? 'pass' : ((a as Combo).cards.map((c) => c.id).sort().join());
    for (const c of cases) {
      const { obs, belief, following } = buildScenario(c);
      const legal = legalActions(obs);
      const m4 = decideAction(obs, legal.combos, legal.canPass, belief, {
        ...DEFAULT_AI_CONFIG,
        useSearch: false,
      });
      const root = buildSearchRoot(obs, belief, SEARCH_CONFIG, legal.combos, legal.canPass);
      expect(root).toBeTruthy();
      expect(root!.baselineIndex).toBeGreaterThanOrEqual(0);
      expect(keyOf(root!.candidates[root!.baselineIndex])).toBe(keyOf(m4.action));
      expect(following).toBe(c.table !== undefined && c.table !== null);
    }
  });
});

describe('M5 触发条件与开关', () => {
  it('context.endgame：总张数 ≤ 28 或任一家 ≤ 4 张触发；否则不触发', () => {
    const level: Level = '2';
    const base = (counts: Record<Seat, number>) => {
      const hands = deckHands([counts[0], counts[1], counts[2], counts[3]]);
      const obs: Observation = {
        hand: hands[0],
        handCounts: counts,
        playHistory: [],
        lastPlay: null,
        lastPlaySeat: null,
        finishedOrder: [],
        level,
        tribute: null,
      };
      const belief = Belief.fromSnapshot({
        level,
        unseen: hands.slice(1).flat(),
        count: counts,
      });
      return buildContext(obs, belief, SEARCH_CONFIG);
    };
    expect(base({ 0: 5, 1: 8, 2: 8, 3: 7 }).endgame).toBe(true); // 总 28
    expect(base({ 0: 6, 1: 9, 2: 9, 3: 5 }).endgame).toBe(false); // 总 29，每家 >4
    expect(base({ 0: 6, 1: 10, 2: 10, 3: 4 }).endgame).toBe(true); // 上家 4 张
  });

  it('useSearch 开关：endgame 场景下开启时走搜索，关闭时走启发式', () => {
    const { obs, belief, following } = buildScenario({
      hand: cards('S6', 'C4'),
      counts: { 0: 2, 1: 3, 2: 2, 3: 3 },
      unseen: cards('S9', 'CJ', 'D3', 'SQ', 'H5', 'S10', 'DK', 'C7'),
    });
    const legal = legalActions(obs).combos;
    const off = decideAction(obs, legal, following, belief, { ...DEFAULT_AI_CONFIG, useSearch: false });
    expect(off.reason.startsWith('search')).toBe(false);
    const on = decideAction(obs, legal, following, belief, SEARCH_CONFIG);
    expect(on.reason.startsWith('search')).toBe(true);
  });

  it('预算耗尽：searchBest 返回 null（上层降级到启发式），decideAction 仍给出合法动作', () => {
    const { obs, belief, following } = buildScenario({
      hand: cards('S6', 'C4'),
      counts: { 0: 2, 1: 3, 2: 2, 3: 3 },
      unseen: cards('S9', 'CJ', 'D3', 'SQ', 'H5', 'S10', 'DK', 'C7'),
    });
    // 注入时钟：每次读取推进 50ms，budget=10ms → 采样循环立刻超时
    let t = 0;
    const fakeNow = () => {
      t += 50;
      return t;
    };
    const result = searchBest(obs, belief, { ...SEARCH_CONFIG, searchBudgetMs: 10 }, { now: fakeNow });
    expect(result).toBeNull();

    // 真实超小预算（1ms）：decideAction 仍然返回合法动作（搜索降级 / 或搜索完成）
    const legal = legalActions(obs).combos;
    const decision = decideAction(obs, legal, following, belief, {
      ...SEARCH_CONFIG,
      searchBudgetMs: 1,
    });
    const ok =
      decision.action === 'pass'
        ? following
        : legal.some(
            (combo) =>
              combo.key === (decision.action as Combo).key &&
              combo.cards.map((c) => c.id).sort().join() ===
                (decision.action as Combo).cards.map((c) => c.id).sort().join(),
          );
    expect(ok).toBe(true);
  });

  it('确定性：同 Observation + 同配置 → 同动作与同 reason', () => {
    const { obs, belief, following } = buildScenario({
      hand: cards('S6', 'C4'),
      counts: { 0: 2, 1: 3, 2: 2, 3: 3 },
      unseen: cards('S9', 'CJ', 'D3', 'SQ', 'H5', 'S10', 'DK', 'C7'),
    });
    const legal = legalActions(obs).combos;
    const a = decideAction(obs, legal, following, belief, SEARCH_CONFIG);
    const b = decideAction(obs, legal, following, belief, SEARCH_CONFIG);
    expect(label(a.action)).toBe(label(b.action));
    expect(a.reason).toBe(b.reason);
  });

  it('随机残局不变量：搜索结果永远在合法动作集合内', () => {
    const rng = mulberry32(20260612);
    const level: Level = '2';
    let checked = 0;
    for (let iter = 0; iter < 60 && checked < 12; iter += 1) {
      const all = shuffle(createDeck(), mulberry32(Math.floor(rng() * 1e9) + 1));
      const sizes = [
        2 + Math.floor(rng() * 4),
        2 + Math.floor(rng() * 4),
        2 + Math.floor(rng() * 4),
        2 + Math.floor(rng() * 4),
      ];
      let cursor = 0;
      const hands: Card[][] = [];
      for (const size of sizes) {
        hands.push(all.slice(cursor, cursor + size));
        cursor += size;
      }
      const tableCard = all[cursor]; // 桌面牌不在任何剩余手牌里
      if (!tableCard) continue;
      const tableSeat = ([1, 2, 3] as Seat[])[Math.floor(rng() * 3)];
      const counts = { 0: sizes[0], 1: sizes[1], 2: sizes[2], 3: sizes[3] } as Record<Seat, number>;
      const following = rng() < 0.6;
      const obs: Observation = {
        hand: hands[0],
        handCounts: counts,
        playHistory: [],
        lastPlay: following ? comboFromHand(evaluate([tableCard], level)!, level) : null,
        lastPlaySeat: following ? tableSeat : null,
        finishedOrder: [],
        level,
        tribute: null,
      };
      const belief = Belief.fromSnapshot({ level, unseen: hands.slice(1).flat(), count: counts });
      const legal = legalActions(obs);
      const decision = decideAction(obs, legal.combos, legal.canPass, belief, SEARCH_CONFIG);
      if (decision.action === 'pass') {
        expect(following).toBe(true);
      } else {
        const ids = (decision.action as Combo).cards.map((c) => c.id).sort().join();
        const matched = legal.combos.some((combo) => combo.cards.map((c) => c.id).sort().join() === ids);
        expect(matched).toBe(true);
      }
      checked += 1;
    }
    expect(checked).toBeGreaterThan(5);
  });
});

// ---------------------------------------------------------------------------
// 模拟器 / 叶子估值 / 隔离检查
// ---------------------------------------------------------------------------

describe('M5 模拟器与叶子估值', () => {
  it('模拟器中局状态注入：由 playHistory 推导连续 pass 数；pass 结束一墩回到出牌者领出', () => {
    const level: Level = '2';
    const tableCard = cards('C5')[0];
    const tableCombo = comboFromHand(evaluate([tableCard], level)!, level);
    const obs: Observation = {
      hand: cards('S9'),
      handCounts: { 0: 1, 1: 2, 2: 2, 3: 2 },
      playHistory: [
        { seat: 1, combo: tableCombo, remaining: 2, leading: true },
        { seat: 2, combo: null, remaining: 2, leading: false },
        { seat: 3, combo: null, remaining: 2, leading: false },
      ],
      lastPlay: tableCombo,
      lastPlaySeat: 1,
      finishedOrder: [],
      level,
      tribute: null,
    };
    const hidden = { 1: cards('S6', 'C7'), 2: cards('S8', 'C9'), 3: cards('S10', 'CJ') } as const;
    const sim = GameSimulator.fromObservation(obs, hidden as never);
    expect(sim.turnSeat()).toBe(0);
    expect(sim.consecutivePasses()).toBe(2);
    sim.apply('pass'); // 第 3 个 pass → 一墩结束，出牌者（1 号）领出
    expect(sim.lastPlayCombo()).toBeNull();
    expect(sim.turnSeat()).toBe(1);
  });

  it('叶子估值：我方双下 → +3；对方一三名 → −2；未终局 = MAX 方 HandScore − MIN 方 HandScore（greedy）', () => {
    const level: Level = '2';
    // 我方双下：对家已头游（finishedOrder=[2]），我拿最后一手走完 → 名次 [2,0] 同队
    {
      const obs: Observation = {
        hand: cards('S3'),
        handCounts: { 0: 1, 1: 2, 2: 0, 3: 1 },
        playHistory: [],
        lastPlay: null,
        lastPlaySeat: null,
        finishedOrder: [2],
        level,
        tribute: null,
      };
      const hidden = { 1: cards('S6', 'C7'), 2: cards('SA'), 3: cards('SK') } as const;
      const belief = Belief.fromSnapshot({
        level,
        unseen: cards('S6', 'C7', 'SK'),
        count: { 0: 1, 1: 2, 2: 0, 3: 1 },
      });
      const sim = GameSimulator.fromObservation(obs, hidden as never);
      const single3 = sim.legalActions().combos.find((combo) => combo.size === 1)!;
      sim.apply(single3);
      expect(sim.isFinished).toBe(true);
      expect(sim.terminalValue()).toBe(3);
      expect(evaluateLeaf(sim, belief, SEARCH_CONFIG)).toBe(3 * SEARCH_CONFIG.searchTerminalUpgradeWeight);
    }
    // 对方一三名：对方已头游（finishedOrder=[1]），我出完为二游，对方再出完为三游 → 升级 2
    {
      const obs: Observation = {
        hand: cards('S3'),
        handCounts: { 0: 1, 1: 0, 2: 2, 3: 1 },
        playHistory: [],
        lastPlay: null,
        lastPlaySeat: null,
        finishedOrder: [1],
        level,
        tribute: null,
      };
      const hidden = { 1: cards('SJ'), 2: cards('S6', 'C7'), 3: cards('SK') } as const;
      const belief = Belief.fromSnapshot({
        level,
        unseen: cards('S6', 'C7', 'SK'),
        count: { 0: 1, 1: 0, 2: 2, 3: 1 },
      });
      const sim = GameSimulator.fromObservation(obs, hidden as never);
      sim.apply(sim.legalActions().combos.find((combo) => combo.size === 1)!); // 我出 3 → 二游
      sim.apply('pass'); // 对家过
      sim.apply(sim.legalActions().combos.find((combo) => comboPointOf(combo) === 13)!); // 上家 K 出完
      expect(sim.isFinished).toBe(true);
      expect(sim.terminalValue()).toBe(-2);
      expect(evaluateLeaf(sim, belief, SEARCH_CONFIG)).toBe(-2 * SEARCH_CONFIG.searchTerminalUpgradeWeight);
    }
  });

  it('未终局叶子 = MAX 方（0+2）HandScore 之和 − MIN 方（1+3）之和（全部 greedyDecompose）', () => {
    const level: Level = '2';
    const obs: Observation = {
      hand: cards('SA', 'S4'),
      handCounts: { 0: 2, 1: 2, 2: 2, 3: 2 },
      playHistory: [],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level,
      tribute: null,
    };
    const hidden = {
      1: cards('S6', 'C7'),
      2: cards('S8', 'C9'),
      3: cards('S10', 'CJ'),
    } as const;
    const belief = Belief.fromSnapshot({
      level,
      unseen: cards('S6', 'C7', 'S8', 'C9', 'S10', 'CJ'),
      count: { 0: 2, 1: 2, 2: 2, 3: 2 },
    });
    const sim = GameSimulator.fromObservation(obs, hidden as never);
    // 独立按规格重算：greedyDecompose + handScore
    const scoreOf = (seat: Seat) =>
      handScore(greedyDecompose(sim.handOf(seat), level, belief), belief, SEARCH_CONFIG);
    const expected = scoreOf(0) + scoreOf(2) - scoreOf(1) - scoreOf(3);
    expect(evaluateLeaf(sim, belief, SEARCH_CONFIG)).toBeCloseTo(expected, 9);
  });
});

describe('M5 隔离检查（代码级）', () => {
  it('搜索模块（search / leafEvaluation / simulator）不 import 对局驱动或真实状态', () => {
    for (const src of [searchSource, leafSource, simulatorSource]) {
      expect(/from\s+['"][^'"]*harness[^'"]*['"]/.test(src)).toBe(false);
      expect(/from\s+['"][^'"]*\/ai\/[^'"]*['"]/.test(src)).toBe(false);
      expect(/from\s+['"][^'"]*BasicBot[^'"]*['"]/.test(src)).toBe(false);
    }
    // 模拟器只借用规则引擎：GameRound（apply）+ adapter.legalCombos（合法动作）
    expect(/from '\.\.\/GameRound'/.test(simulatorSource)).toBe(true);
    expect(/legalCombos/.test(simulatorSource)).toBe(true);
  });

  it('叶子估值只用 greedyDecompose，不调用 DFS 版 decompose', () => {
    const m = /import\s*\{([^}]*)\}\s*from\s*'\.\/decompose'/.exec(leafSource);
    expect(m).toBeTruthy();
    const names = m![1].split(',').map((s) => s.trim());
    expect(names).toContain('greedyDecompose');
    expect(names).not.toContain('decompose');
    // 引用处也不得出现裸 decompose( 调用（greedyDecompose( 除外）
    const stripped = leafSource.replace(/greedyDecompose\(/g, '');
    expect(/\bdecompose\(/.test(stripped)).toBe(false);
  });
});
