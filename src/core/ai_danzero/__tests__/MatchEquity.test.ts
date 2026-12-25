/// <reference types="node" />
/**
 * MatchEquity — 整场权益表（过 A 视角）单测：
 * 1. 复现审计表（双方实力相当、默认升级分布 {1:.66,2:.18,3:.16}）：
 *    2 对 2：+1/+2/+3 → 53.5% / 57.1% / 60.6%；
 *    K 对 K（打我方级）：+1/+2/+3 全部相同（≈62.5%）；
 *    A 对 K（打我方 A）：+1 → 62.5%（一四名不过 A）、+2/+3 → 100%；
 * 2. 与引擎规则一致（`advanceTeamLevels`）：含跨队 A 局、打 A 时一四名不过 A；
 * 3. 对称性 / 单调性 / 边界。
 */
import { describe, expect, it } from 'vitest';
import { advanceTeamLevels } from '../../GameRound';
import {
  createMatchEquityTable,
  DEFAULT_UPGRADE_DISTRIBUTION,
  MatchEquityTable,
  matchEquityStateOf,
  roundEquityReward,
  swingFactor,
} from '../MatchEquity';
import type { MatchEquityState } from '../MatchEquity';
import { NORMAL_RANKS } from '../../types';
import { serializableSearchOptions } from '../../../workers/WorkerPool';

const TABLE = createMatchEquityTable();

describe('MatchEquity — 审计表复现（默认分布 0.66/0.18/0.16、每局胜率 0.5）', () => {
  it('2 对 2（打我方级牌）：赢 +1/+2/+3 后的整场胜率 ≈ 53.5% / 57.1% / 60.6%', () => {
    const state: MatchEquityState = { myLevel: '2', oppLevel: '2', activeIsMine: true };
    const e1 = TABLE.afterRound(state, 'me', 1).equity;
    const e2 = TABLE.afterRound(state, 'me', 2).equity;
    const e3 = TABLE.afterRound(state, 'me', 3).equity;
    expect(e1).toBeCloseTo(0.535, 2);
    expect(e2).toBeCloseTo(0.571, 2);
    expect(e3).toBeCloseTo(0.606, 2);
    expect(e1).toBeLessThan(e2);
    expect(e2).toBeLessThan(e3);
  });

  it('K 对 K（打我方级牌）：赢 +1/+2/+3 全部相同（都只是把级数封顶到 A）≈ 62.5%', () => {
    const state: MatchEquityState = { myLevel: 'K', oppLevel: 'K', activeIsMine: true };
    const e1 = TABLE.afterRound(state, 'me', 1).equity;
    const e2 = TABLE.afterRound(state, 'me', 2).equity;
    const e3 = TABLE.afterRound(state, 'me', 3).equity;
    expect(e1).toBeCloseTo(0.625, 2);
    expect(e2).toBeCloseTo(e1, 12);
    expect(e3).toBeCloseTo(e1, 12);
    for (const k of [1, 2, 3] as const) {
      expect(TABLE.afterRound(state, 'me', k).next).toEqual({
        myLevel: 'A',
        oppLevel: 'K',
        activeIsMine: true,
      });
    }
  });

  it('A 对 K（打我方 A）：+1（一四名，搭档末游）不过 A ≈62.5%；+2/+3 直接 100%', () => {
    const state: MatchEquityState = { myLevel: 'A', oppLevel: 'K', activeIsMine: true };
    const e1 = TABLE.afterRound(state, 'me', 1);
    expect(e1.matchWinner).toBeNull();
    expect(e1.next).toEqual(state); // 留在 A 重打
    expect(e1.equity).toBeCloseTo(0.625, 2);

    const e2 = TABLE.afterRound(state, 'me', 2);
    expect(e2.matchWinner).toBe('me');
    expect(e2.equity).toBe(1);
    const e3 = TABLE.afterRound(state, 'me', 3);
    expect(e3.matchWinner).toBe('me');
    expect(e3.equity).toBe(1);
    expect(TABLE.value(state)).toBeCloseTo(e1.equity, 12);
  });

  it('与 upgradeDistribution 参数相关：改变分布会改变权益（默认分布 = 审计标定值）', () => {
    const alt = new MatchEquityTable({
      upgradeDistribution: { 1: 1 / 3, 2: 1 / 3, 3: 1 / 3 },
    });
    expect(DEFAULT_UPGRADE_DISTRIBUTION[1]).toBeCloseTo(0.66, 12);
    const s: MatchEquityState = { myLevel: 'Q', oppLevel: 'J', activeIsMine: true };
    expect(alt.value(s)).not.toBeCloseTo(TABLE.value(s), 3);
  });
});

describe('MatchEquity — 与引擎规则一致性（advanceTeamLevels）', () => {
  const states: MatchEquityState[] = [
    { myLevel: '5', oppLevel: 'Q', activeIsMine: false },
    { myLevel: 'Q', oppLevel: '5', activeIsMine: true },
    { myLevel: 'A', oppLevel: 'K', activeIsMine: true },
    { myLevel: 'K', oppLevel: 'A', activeIsMine: false },
    { myLevel: 'A', oppLevel: 'A', activeIsMine: true },
    { myLevel: '2', oppLevel: 'A', activeIsMine: true }, // 打我方级 2，对手已 A
  ];
  it('所有状态 × 胜方 × 升级数：next 级数 / 过 A 判定与引擎 advanceTeamLevels 完全一致', () => {
    for (const state of states) {
      const playedLevel = state.activeIsMine ? state.myLevel : state.oppLevel;
      for (const winner of ['me', 'opp'] as const) {
        for (const k of [1, 2, 3] as const) {
          const teamLevels = { northSouth: state.myLevel, eastWest: state.oppLevel };
          const winningTeam = winner === 'me' ? 'northSouth' : 'eastWest';
          const engine = advanceTeamLevels(teamLevels, winningTeam, k, playedLevel);
          const mine = TABLE.afterRound(state, winner, k);
          const equitySaysPass = mine.matchWinner !== null;
          expect(equitySaysPass, `state=${JSON.stringify(state)} winner=${winner} k=${k}`).toBe(
            engine.passedA,
          );
          if (equitySaysPass) expect(mine.matchWinner).toBe(winner);
          const nextMy = winner === 'me' ? engine.teamLevels.northSouth : state.myLevel;
          const nextOpp = winner === 'opp' ? engine.teamLevels.eastWest : state.oppLevel;
          expect(mine.next).toEqual({
            myLevel: nextMy,
            oppLevel: nextOpp,
            activeIsMine: winner === 'me',
          });
        }
      }
    }
  });

  it('跨队 A 局：打对手的 A 局获胜不算自己过 A（我方 5、对手 A、本局打对手 A）', () => {
    const state: MatchEquityState = { myLevel: '5', oppLevel: 'A', activeIsMine: false };
    const t = TABLE.afterRound(state, 'me', 3);
    expect(t.matchWinner).toBeNull();
    expect(t.next).toEqual({ myLevel: '8', oppLevel: 'A', activeIsMine: true });
    expect(t.equity).toBeCloseTo(TABLE.value(t.next), 12);
    // 对手在自己 A 局赢 +2 → 对手过 A（我方整场胜率 0）
    const lost = TABLE.afterRound(state, 'opp', 2);
    expect(lost.matchWinner).toBe('opp');
    expect(lost.equity).toBe(0);
    // 对手在自己 A 局只赢 +1（搭档末游）→ 不过 A，留在原状态
    const stall = TABLE.afterRound(state, 'opp', 1);
    expect(stall.matchWinner).toBeNull();
    expect(stall.next).toEqual(state);
    expect(stall.equity).toBeCloseTo(TABLE.value(state), 12);
  });

  it('strict=false（旧引擎「打 A 任意获胜即过 A」）可复现对照：A 对 K 的 +1 也直接 100%', () => {
    const lenient = new MatchEquityTable({ passARequiresNonLastPartner: false });
    const state: MatchEquityState = { myLevel: 'A', oppLevel: 'K', activeIsMine: true };
    const e1 = lenient.afterRound(state, 'me', 1);
    expect(e1.matchWinner).toBe('me');
    expect(e1.equity).toBe(1);
  });
});

describe('MatchEquity — 对称性 / 单调性 / 边界', () => {
  it('对称性：value(a,b,打我方级) + value(b,a,打对方级) = 1', () => {
    const pairs: Array<[MatchEquityState['myLevel'], MatchEquityState['oppLevel']]> = [
      ['2', '2'],
      ['5', 'Q'],
      ['A', 'K'],
      ['K', 'A'],
      ['7', '10'],
    ];
    for (const [a, b] of pairs) {
      const x = TABLE.value({ myLevel: a, oppLevel: b, activeIsMine: true });
      const y = TABLE.value({ myLevel: b, oppLevel: a, activeIsMine: false });
      expect(x + y).toBeCloseTo(1, 10);
    }
  });

  it('单调性：同对手、同 active 下，我方级数越高整场胜率不降；双方同为 2 时起始权益 = 50%', () => {
    const vals = (['2', '5', '7', '10', 'Q', 'K', 'A'] as const).map((l) =>
      TABLE.value({ myLevel: l, oppLevel: '7', activeIsMine: true }),
    );
    for (let i = 1; i < vals.length; i += 1) {
      expect(vals[i]).toBeGreaterThanOrEqual(vals[i - 1] - 1e-9);
    }
    expect(TABLE.value({ myLevel: '2', oppLevel: '2', activeIsMine: true })).toBeCloseTo(0.5, 10);
  });

  it('边界：所有 338 个状态权益都在 [0,1] 且无 NaN', () => {
    const ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'] as const;
    for (const myLevel of ranks) {
      for (const oppLevel of ranks) {
        for (const activeIsMine of [true, false]) {
          const v = TABLE.value({ myLevel, oppLevel, activeIsMine });
          expect(Number.isFinite(v)).toBe(true);
          expect(v).toBeGreaterThanOrEqual(0);
          expect(v).toBeLessThanOrEqual(1);
        }
      }
    }
  });
});

describe('MatchEquity — Observation 上下文派生 & Worker 序列化', () => {
  it('matchEquityStateOf：按观察者 selfTeam 取我方/对方级数；activeIsMine = 本局所打级数是否等于我方级数', () => {
    const teamLevels = (selfTeam: 'northSouth' | 'eastWest') => ({
      northSouth: '5' as const,
      eastWest: 'Q' as const,
      selfTeam,
    });
    expect(matchEquityStateOf({ level: 'Q', teamLevels: teamLevels('northSouth') })).toEqual({
      myLevel: '5',
      oppLevel: 'Q',
      activeIsMine: false,
    });
    expect(matchEquityStateOf({ level: 'Q', teamLevels: teamLevels('eastWest') })).toEqual({
      myLevel: 'Q',
      oppLevel: '5',
      activeIsMine: true,
    });
    // 同级时 activeIsMine = (level === myLevel)
    expect(
      matchEquityStateOf({
        level: '7',
        teamLevels: { northSouth: '7', eastWest: '7', selfTeam: 'northSouth' },
      }),
    ).toEqual({ myLevel: '7', oppLevel: '7', activeIsMine: true });
    // 无 teamLevels（如还贡阶段简化观测）→ null（调用方回落 ±升级分口径）
    expect(matchEquityStateOf({ level: 'Q' })).toBeNull();
    expect(matchEquityStateOf({ level: 'Q', teamLevels: null })).toBeNull();
  });

  it('serializableSearchOptions 剥离 matchEquity（类实例/回调不可结构化克隆）', () => {
    const stripped = serializableSearchOptions({
      useMinusOneForPassOnly: true,
      matchEquity: {
        table: TABLE,
        state: { myLevel: 'A', oppLevel: 'K', activeIsMine: true },
      },
    });
    expect(stripped).toEqual({ useMinusOneForPassOnly: true });
    expect('matchEquity' in stripped).toBe(false);
  });

  it('swing（状态摆幅）：全状态有限且 ≥0；接近 A 的局面摆幅显著更大（2:2≈0.053, K:K≈0.127, A:A≈0.170）', () => {
    for (const myLevel of NORMAL_RANKS) {
      for (const oppLevel of NORMAL_RANKS) {
        for (const activeIsMine of [true, false]) {
          const s = TABLE.swing({ myLevel, oppLevel, activeIsMine });
          expect(Number.isFinite(s)).toBe(true);
          expect(s).toBeGreaterThanOrEqual(0);
        }
      }
    }
    const initial = TABLE.swing({ myLevel: '2', oppLevel: '2', activeIsMine: true });
    expect(initial).toBeGreaterThan(0);
    // 接近 A 的胶着状态：摆幅 ≈ 2.4×~3.2×（算力分配依据）
    expect(TABLE.swing({ myLevel: 'K', oppLevel: 'K', activeIsMine: true })).toBeGreaterThan(initial * 2);
    expect(TABLE.swing({ myLevel: 'A', oppLevel: 'A', activeIsMine: true })).toBeGreaterThan(initial * 3);
    expect(TABLE.swing({ myLevel: 'A', oppLevel: 'K', activeIsMine: true })).toBeGreaterThan(initial * 2);
    expect(TABLE.swing({ myLevel: 'K', oppLevel: 'A', activeIsMine: false })).toBeGreaterThan(initial * 2);
    // 一边倒（A vs 2）摆幅反而小（权益已接近 0/1，单局胜负影响有限）
    expect(TABLE.swing({ myLevel: 'A', oppLevel: '2', activeIsMine: true })).toBeLessThan(
      TABLE.swing({ myLevel: 'A', oppLevel: 'A', activeIsMine: true }),
    );
  });

  it('swingFactor：2:2→1；K:K≈2.39；A:A 默认封顶 2.5；可配 maxFactor/referenceState；异常表→1', () => {
    const at = (
      myLevel: (typeof NORMAL_RANKS)[number],
      oppLevel: (typeof NORMAL_RANKS)[number],
      activeIsMine: boolean,
    ) => swingFactor(TABLE, { myLevel, oppLevel, activeIsMine });
    expect(at('2', '2', true)).toBe(1);
    const kk = at('K', 'K', true);
    expect(kk).toBeGreaterThan(2.2);
    expect(kk).toBeLessThan(2.6);
    expect(at('A', 'A', true)).toBe(2.5); // 默认 maxFactor 封顶（原始 ≈3.20）
    expect(
      swingFactor(TABLE, { myLevel: 'A', oppLevel: 'A', activeIsMine: true }, { maxFactor: 4 }),
    ).toBeGreaterThan(3);
    // 一边倒 / 权益已接近 0/1 → 因子 1（不加算力）
    expect(at('A', '2', true)).toBe(1);
    expect(at('2', 'A', false)).toBe(1);
    // 5:5 摆幅略高于 2:2（0.0576/0.0531≈1.08），轻微缩放
    expect(at('5', '5', true)).toBeGreaterThan(1);
    expect(at('5', '5', true)).toBeLessThan(1.2);
    // 自定义参考状态
    expect(
      swingFactor(
        TABLE,
        { myLevel: 'K', oppLevel: 'K', activeIsMine: true },
        { referenceState: { myLevel: 'K', oppLevel: 'K', activeIsMine: true } },
      ),
    ).toBe(1);
    // 异常表（swing 非正）→ 1
    expect(swingFactor({ swing: () => 0 }, { myLevel: 'A', oppLevel: 'A', activeIsMine: true })).toBe(1);
  });
});

describe('MatchEquity — 单局 episode 权益增量奖励（roundEquityReward，γ=1 用）', () => {
  it('奖励 = afterRound − value；零和；赢 +3 > 赢 +1 > 0；输为负；量级与审计表一致', () => {
    const state: MatchEquityState = { myLevel: '2', oppLevel: '2', activeIsMine: true };
    const swapped: MatchEquityState = {
      myLevel: state.oppLevel,
      oppLevel: state.myLevel,
      activeIsMine: !state.activeIsMine,
    };
    for (const k of [1, 2, 3] as const) {
      const win = roundEquityReward(TABLE, state, 'me', k);
      const loss = roundEquityReward(TABLE, state, 'opp', k);
      expect(win).toBeCloseTo(TABLE.afterRound(state, 'me', k).equity - TABLE.value(state), 12);
      expect(win).toBeGreaterThan(0);
      expect(loss).toBeLessThan(0);
      // 零和：A 视角「A 赢 k」= − B 视角「B 输 k」（对称状态）
      expect(win + roundEquityReward(TABLE, swapped, 'opp', k)).toBeCloseTo(0, 12);
      expect(loss + roundEquityReward(TABLE, swapped, 'me', k)).toBeCloseTo(0, 12);
    }
    const w1 = roundEquityReward(TABLE, state, 'me', 1);
    const w3 = roundEquityReward(TABLE, state, 'me', 3);
    expect(w3).toBeGreaterThan(w1);
    // 与审计表同量级：2:2 打我级牌 赢 +1/+2/+3 ≈ +3.5pp / +7.1pp / +10.6pp
    expect(w1).toBeGreaterThan(0.02);
    expect(w1).toBeLessThan(0.05);
    expect(w3).toBeGreaterThan(0.08);
    expect(w3).toBeLessThan(0.13);
  });
});

