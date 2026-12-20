import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { dealCards, mulberry32, teamOf } from '../../Deck';
import type { Seat as EngineSeat } from '../../Deck';
import { GameRound } from '../../GameRound';
import { comboKey, observeRound } from '../adapter';
import { engineSeatOf } from '../seats';
import {
  DEFAULT_MAX_ACTIONS,
  DeadlockError,
  IllegalActionError,
  playDealtRound,
  playRound,
} from '../harness';
import type { HarnessResult } from '../harness';
import { RandomAgent } from '../randomAgent';
import type { Agent, AgentAction, Card, Combo, Level, Observation, Seat } from '../types';

const LEVELS: readonly Level[] = ['2', '3', '5', '7', '10', 'J', 'K', 'A'];
const ALL_RELATIVE_SEATS: readonly Seat[] = [0, 1, 2, 3];

/** 四个座位各一个随机 Agent（种子互不相同，固定种子可复现） */
function makeAgents(seed: number, passProbability = 0.25): Record<Seat, Agent> {
  return {
    0: new RandomAgent({ rng: mulberry32(seed * 7 + 1), passProbability }),
    1: new RandomAgent({ rng: mulberry32(seed * 7 + 2), passProbability }),
    2: new RandomAgent({ rng: mulberry32(seed * 7 + 3), passProbability }),
    3: new RandomAgent({ rng: mulberry32(seed * 7 + 4), passProbability }),
  };
}

/** 相对座位的队伍编号：0/2 一队（南北）、1/3 一队（东西） */
function relativeTeam(seat: Seat): 0 | 1 {
  return (seat % 2) as 0 | 1;
}

/** 校验一局产生了完整名次与正确的升级数 */
function expectCompleteRanking(outcome: HarnessResult): void {
  const { ranking, result } = outcome;
  expect(ranking.first).not.toBe(ranking.second);
  expect(ranking.order[0]).toBe(ranking.first);
  expect(ranking.order[1]).toBe(ranking.second);
  expect(result.winningTeam).toBe(teamOf(result.first));

  const remaining = ALL_RELATIVE_SEATS.filter(
    (seat) => seat !== ranking.first && seat !== ranking.second,
  );
  if (ranking.doubleDown) {
    // 双下：头游 + 二游同队，剩余两人并列末游
    expect(ranking.order).toHaveLength(2);
    expect(ranking.third).toBeNull();
    expect(ranking.fourth).toBeNull();
    expect(ranking.upgrade).toBe(3);
    expect(relativeTeam(ranking.first)).toBe(relativeTeam(ranking.second));
    expect(result.lastPlace).toHaveLength(2);
    expect(remaining).toHaveLength(2);
  } else {
    // 一三名 / 一四名：三游产生即结束，剩余一人自动末游
    expect(ranking.order).toHaveLength(3);
    expect(ranking.third).toBe(ranking.order[2]);
    const fourth = remaining.find((seat) => seat !== ranking.third);
    expect(fourth).toBeDefined();
    expect(ranking.fourth).toBe(fourth);
    expect(relativeTeam(ranking.first)).not.toBe(relativeTeam(ranking.second));
    expect(ranking.upgrade).toBe(
      relativeTeam(ranking.third as Seat) === relativeTeam(ranking.first) ? 2 : 1,
    );
    expect(result.lastPlace).toHaveLength(1);
  }
}

describe('M0 验收：四个 RandomAgent 连续对局', () => {
  it(
    '连续打 1000 局：无非法动作、无死循环、每局完整名次',
    () => {
      const stats = { doubleDown: 0, oneThree: 0, oneFour: 0, actions: 0 };
      for (let seed = 1; seed <= 1000; seed += 1) {
        const level = LEVELS[seed % LEVELS.length];
        const rng = mulberry32(seed * 7919 + 17);
        const outcome = playDealtRound({ agents: makeAgents(seed), level, rng });

        expectCompleteRanking(outcome);
        expect(outcome.result.roundNumber).toBe(1);
        expect(outcome.result.levelPlayed).toBe(level);
        expect(outcome.actions).toBeGreaterThan(0);
        expect(outcome.actions).toBeLessThanOrEqual(DEFAULT_MAX_ACTIONS);

        if (outcome.ranking.doubleDown) stats.doubleDown += 1;
        else if (outcome.ranking.upgrade === 2) stats.oneThree += 1;
        else stats.oneFour += 1;
        stats.actions += outcome.actions;
      }
      expect(stats.doubleDown + stats.oneThree + stats.oneFour).toBe(1000);
      console.log(
        `【AI v2 M0 · 1000 局随机对局】双下 ${stats.doubleDown} 局，一三名 ${stats.oneThree} 局，` +
          `一四名 ${stats.oneFour} 局；平均每局动作 ${(stats.actions / 1000).toFixed(1)} 次；无非法动作。`,
      );
    },
    300_000,
  );

  it('相同种子下对局过程与结算完全可复现', () => {
    const run = () =>
      playDealtRound({
        agents: makeAgents(777),
        level: 'J',
        rng: mulberry32(424242),
      });
    const first = run();
    const second = run();
    expect(second.result).toEqual(first.result);
    expect(second.actions).toBe(first.actions);
    expect(second.ranking).toEqual(first.ranking);
    expect(second.playHistory.map((record) => record.combo?.key ?? null)).toEqual(
      first.playHistory.map((record) => record.combo?.key ?? null),
    );
    expect(
      second.playHistory.map((record) => record.combo?.cards.map((card) => card.id) ?? []),
    ).toEqual(first.playHistory.map((record) => record.combo?.cards.map((card) => card.id) ?? []));
  });

  it('支持自定义手牌与 base 座位：名次按相对座位输出', () => {
    const hands = {
      north: cards('S4'),
      east: cards('S3'),
      south: cards('S5'),
      west: cards('S6'),
    };
    // passProbability 0：能压就压，保证牌局按确定顺序推进
    const outcome = playRound(
      { level: '2', hands, firstLead: 'east' },
      makeAgents(1, 0),
      { base: 'east' },
    );

    // east 坐相对 0 号位：先出完 → 头游排相对 0
    expect(outcome.result.first).toBe('east');
    expect(outcome.result.finishingOrder).toEqual(['east', 'south', 'west']);
    expect(outcome.ranking.first).toBe(0);
    expect(outcome.ranking.second).toBe(1);
    expect(outcome.ranking.third).toBe(2);
    expect(outcome.ranking.fourth).toBe(3);
    expect(outcome.ranking.order).toEqual([0, 1, 2]);
    expect(outcome.ranking.doubleDown).toBe(false);
    expect(outcome.ranking.upgrade).toBe(2);

    // 同一副牌换回默认 base（north）：名次整体平移
    const northBase = playRound(
      { level: '2', hands, firstLead: 'east' },
      makeAgents(1, 0),
    );
    expect(northBase.result.finishingOrder).toEqual(['east', 'south', 'west']);
    expect(northBase.ranking.first).toBe(1);
    expect(northBase.ranking.second).toBe(2);
    expect(northBase.ranking.third).toBe(3);
    expect(northBase.ranking.fourth).toBe(0);
  });

  it('领出时返回 pass 的 Agent 会被判为非法动作', () => {
    const alwaysPass: Agent = {
      chooseAction: (): AgentAction => 'pass',
      chooseTribute: (_observation: Observation, options: readonly Card[]) => options[0],
      chooseReturn: (_observation: Observation, options: readonly Card[]) => options[0],
    };
    const agents: Record<Seat, Agent> = {
      0: alwaysPass,
      1: alwaysPass,
      2: alwaysPass,
      3: alwaysPass,
    };
    const hands = {
      north: cards('S3', 'S4'),
      east: cards('S5'),
      south: cards('S6'),
      west: cards('S7'),
    };
    let caught: unknown;
    try {
      playRound({ level: '2', hands, firstLead: 'north' }, agents);
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(IllegalActionError);
    expect((caught as IllegalActionError).reason).toBe('mustLead');
    expect((caught as IllegalActionError).seat).toBe(0);
  });

  it('出不在 legal 里的牌会被判为非法动作', () => {
    const ghostCard: Card = { id: 'ghost-card', suit: 'spades', rank: '9' };
    const cheatCombo: Combo = {
      type: 'single',
      cards: Object.freeze([ghostCard]),
      key: comboKey('single', 1, 9),
      size: 1,
      wildUsed: 0,
    };
    const cheat: Agent = {
      chooseAction: () => cheatCombo,
      chooseTribute: (_observation: Observation, options: readonly Card[]) => options[0],
      chooseReturn: (_observation: Observation, options: readonly Card[]) => options[0],
    };
    const agents: Record<Seat, Agent> = { 0: cheat, 1: cheat, 2: cheat, 3: cheat };
    const hands = {
      north: cards('S3', 'S4'),
      east: cards('S5'),
      south: cards('S6'),
      west: cards('S7'),
    };
    let caught: unknown;
    try {
      playRound({ level: '2', hands, firstLead: 'north' }, agents);
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(IllegalActionError);
    expect((caught as IllegalActionError).reason).toBe('notInLegal');
  });

  it('超过动作上限仍未终局时抛出 DeadlockError（死循环保护）', () => {
    const hands = {
      north: cards('S3'),
      east: cards('S4'),
      south: cards('S5'),
      west: cards('S6'),
    };
    let caught: unknown;
    try {
      playRound({ level: '2', hands, firstLead: 'north' }, makeAgents(3, 0), { maxActions: 1 });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(DeadlockError);
    expect((caught as DeadlockError).actions).toBe(1);
  });
});

describe('每个座位的 Observation 都以观察者本人为相对 0 号位', () => {
  it(
    'base 不是观察者本人时，handCounts / playHistory 座号仍然正确',
    () => {
      const base = 'east' as const;
      const deal = dealCards('5', mulberry32(2468));
      const seen: Array<{ absSeat: EngineSeat; observation: Observation }> = [];

      const spyAgents = {} as Record<Seat, Agent>;
      for (const rel of ALL_RELATIVE_SEATS) {
        const absSeat = engineSeatOf(rel, base);
        const inner = new RandomAgent({ rng: mulberry32(1000 + rel) });
        spyAgents[rel] = {
          chooseAction: (observation, legal, canPass) => {
            seen.push({ absSeat, observation });
            return inner.chooseAction(observation, legal, canPass);
          },
          chooseTribute: (observation, options) => inner.chooseTribute(observation, options),
          chooseReturn: (observation, options) => inner.chooseReturn(observation, options),
        };
      }

      const outcome = playRound(
        { level: '5', roundNumber: 1, hands: deal.hands, firstLead: deal.markedCardOwner },
        spyAgents,
        { base },
      );
      expectCompleteRanking(outcome);
      expect(seen.length).toBe(outcome.actions);

      for (const { absSeat, observation } of seen) {
        // 相对 0 号位恒为自己
        expect(observation.handCounts[0]).toBe(observation.hand.length);
        const played: [number, number, number, number] = [0, 0, 0, 0];
        for (const record of observation.playHistory) {
          if (record.combo) played[record.seat] += record.combo.size;
        }
        for (const rel of ALL_RELATIVE_SEATS) {
          const abs = engineSeatOf(rel, absSeat);
          expect(observation.handCounts[rel]).toBe(deal.hands[abs].length - played[rel]);
        }
      }
    },
    60_000,
  );
});

describe('harness 出牌记录与引擎事件日志一致性', () => {
  it('增量维护的 playHistory 与引擎事件重放结果一致', () => {
    const deal = dealCards('5', mulberry32(654));
    const outcome = playRound(
      { level: '5', roundNumber: 1, hands: deal.hands, firstLead: deal.markedCardOwner },
      makeAgents(321),
    );

    // 用 harness 记录的出牌顺序在新牌局上重放，再与“事件日志重放”出的记录逐条比对
    const replay = new GameRound({
      level: '5',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    for (const record of outcome.playHistory) {
      const absSeat = engineSeatOf(record.seat, 'north');
      if (record.combo === null) replay.pass(absSeat);
      else replay.play(absSeat, record.combo.cards);
    }
    expect(replay.isFinished).toBe(true);

    const derived = observeRound(replay, 'north').playHistory;
    expect(derived).toHaveLength(outcome.playHistory.length);
    for (let i = 0; i < derived.length; i += 1) {
      const expected = outcome.playHistory[i];
      const actual = derived[i];
      expect(actual.seat).toBe(expected.seat);
      expect(actual.remaining).toBe(expected.remaining);
      expect(actual.leading).toBe(expected.leading);
      expect(actual.combo?.key ?? null).toBe(expected.combo?.key ?? null);
      expect(actual.combo?.cards.map((card) => card.id).sort() ?? []).toEqual(
        expected.combo?.cards.map((card) => card.id).sort() ?? [],
      );
    }
  });
});
