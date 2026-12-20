import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playDealtRound, playRound } from '../../src/core/ai_v2/harness';
import { RandomAgent } from '../../src/core/ai_v2/randomAgent';
import type { Agent, Level, Seat } from '../../src/core/ai_v2/types';

const LEVELS: readonly Level[] = ['2', '3', '5', '7', '9', 'J', 'K', 'A'];

/** 组装一局：heuristicSeats 使用 HeuristicAgent，其余座位使用固定种子的 RandomAgent */
function buildAgents(heuristicSeats: readonly Seat[], seed: number): Record<Seat, Agent> {
  const agentAt = (seat: Seat): Agent =>
    heuristicSeats.includes(seat)
      ? new HeuristicAgent()
      : new RandomAgent({ rng: mulberry32(seed * 37 + seat) });
  return { 0: agentAt(0), 1: agentAt(1), 2: agentAt(2), 3: agentAt(3) };
}

describe('M3 benchmark（独立基准，不随 npm test 运行）', () => {
  it('复盘对局：HeuristicAgent 队 vs RandomAgent 队，400 副牌（同牌对调座位 = 800 局），胜率 ≥ 90% + 95% CI', () => {
    const deals = 400;
    let wins = 0;
    let games = 0;
    const start = performance.now();

    for (let dealIdx = 0; dealIdx < deals; dealIdx += 1) {
      const level = LEVELS[dealIdx % LEVELS.length];
      const deal = dealCards(level, mulberry32(20260301 + dealIdx * 7919));
      const firstLead = determineFirstLead({
        roundNumber: 1,
        level,
        markedCardOwner: deal.markedCardOwner,
      });
      // 同一副牌打两次并交换双方座位，消除座位与首出优势
      for (const heuristicSeats of [
        [0, 2],
        [1, 3],
      ] as readonly (readonly Seat[])[]) {
        const agents = buildAgents(heuristicSeats, 90000 + dealIdx);
        const outcome = playRound(
          { level, roundNumber: 1, hands: deal.hands, firstLead },
          agents,
        );
        const first = outcome.ranking.first;
        if (heuristicSeats.includes(first)) wins += 1;
        games += 1;
      }
    }

    const elapsed = (performance.now() - start) / 1000;
    const rate = wins / games;
    const se = Math.sqrt((rate * (1 - rate)) / games);
    const ciLow = Math.max(0, rate - 1.96 * se);
    const ciHigh = Math.min(1, rate + 1.96 * se);
    console.log(
      `【M3 复盘对局】${deals} 副牌 × 2（对调座位）= ${games} 局：HeuristicAgent 队胜 ${wins} 局，` +
        `胜率 ${(rate * 100).toFixed(1)}%，95% CI [${(ciLow * 100).toFixed(1)}%, ${(ciHigh * 100).toFixed(1)}%]；` +
        `耗时 ${elapsed.toFixed(0)}s（${((elapsed / games) * 1000).toFixed(0)}ms/局）`,
    );
    expect(rate).toBeGreaterThanOrEqual(0.9);
  });

  it('不变量：500 局自对弈（4 × HeuristicAgent）无非法动作、无异常、每局完整名次', () => {
    const games = 500;
    const start = performance.now();
    let doubleDown = 0;
    for (let seed = 1; seed <= games; seed += 1) {
      const level = LEVELS[seed % LEVELS.length];
      const agents: Record<Seat, Agent> = {
        0: new HeuristicAgent(),
        1: new HeuristicAgent(),
        2: new HeuristicAgent(),
        3: new HeuristicAgent(),
      };
      const outcome = playDealtRound({ agents, level, rng: mulberry32(seed * 104729 + 7) });
      expect(outcome.result.roundNumber).toBe(1);
      expect(outcome.ranking.first).not.toBe(outcome.ranking.second);
      expect(outcome.actions).toBeGreaterThan(0);
      if (outcome.ranking.doubleDown) doubleDown += 1;
    }
    const elapsed = (performance.now() - start) / 1000;
    console.log(
      `【M3 自对弈】${games} 局全部正常终局：双下 ${doubleDown} 局；耗时 ${elapsed.toFixed(0)}s（${((elapsed / games) * 1000).toFixed(0)}ms/局）`,
    );
  });
});
