import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playDealtRound, playRound } from '../../src/core/ai_v2/harness';
import type { AIConfig } from '../../src/core/ai_v2/config';
import type { Agent, Level, Seat } from '../../src/core/ai_v2/types';

const LEVELS: readonly Level[] = ['2', '3', '5', '7', '9', 'J', 'K', 'A'];

/** M3 基线：teamCooperation = false 时 buildContext / 打分完全退化为 M3 的 Normal 行为 */
const M3_BASELINE_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, teamCooperation: false };

function buildAgents(m4Seats: readonly Seat[]): Record<Seat, Agent> {
  const agentAt = (seat: Seat): Agent =>
    m4Seats.includes(seat)
      ? new HeuristicAgent()
      : new HeuristicAgent({ config: M3_BASELINE_CONFIG });
  return { 0: agentAt(0), 1: agentAt(1), 2: agentAt(2), 3: agentAt(3) };
}

describe('M4 benchmark（独立基准，不随 npm test 运行）', () => {
  it('复盘对局（单局）：M4 队 vs M3 队，400 副牌（同牌对调座位 = 800 局）：单局不出现负向倒退（胜率 > 50%）', () => {
    const deals = 400;
    let wins = 0;
    let games = 0;
    const start = performance.now();

    for (let dealIdx = 0; dealIdx < deals; dealIdx += 1) {
      const level = LEVELS[dealIdx % LEVELS.length];
      const deal = dealCards(level, mulberry32(20260401 + dealIdx * 6151));
      const firstLead = determineFirstLead({
        roundNumber: 1,
        level,
        markedCardOwner: deal.markedCardOwner,
      });
      // 同一副牌打两次并交换双方座位，消除座位与首出优势
      for (const m4Seats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
        const agents = buildAgents(m4Seats);
        const outcome = playRound(
          { level, roundNumber: 1, hands: deal.hands, firstLead },
          agents,
        );
        if (m4Seats.includes(outcome.ranking.first)) wins += 1;
        games += 1;
      }
    }

    const elapsed = (performance.now() - start) / 1000;
    const rate = wins / games;
    const se = Math.sqrt((rate * (1 - rate)) / games);
    const ciLow = Math.max(0, rate - 1.96 * se);
    const ciHigh = Math.min(1, rate + 1.96 * se);
    console.log(
      `【M4 复盘对局】${deals} 副牌 × 2（对调座位）= ${games} 局：M4 队胜 ${wins} 局，` +
        `胜率 ${(rate * 100).toFixed(1)}%，95% CI [${(ciLow * 100).toFixed(1)}%, ${(ciHigh * 100).toFixed(1)}%]；` +
        `耗时 ${elapsed.toFixed(0)}s（${((elapsed / games) * 1000).toFixed(0)}ms/局）`,
    );
    // 验收口径（M4 收尾）：M3 已在 4.2~4.5 内建 H4/H6/support 等核心配合，单局只要不出现负向倒退（> 50%）即可；
    // 模块 E 的真实收益由「双局连打复盘赛」（m4DualRoundBenchmark）评估。
    expect(rate).toBeGreaterThan(0.5);
  });

  it('M4 自对弈 200 局：无非法动作、无异常、每局完整名次', () => {
    const games = 200;
    const start = performance.now();
    for (let seed = 1; seed <= games; seed += 1) {
      const level = LEVELS[seed % LEVELS.length];
      const agents: Record<Seat, Agent> = {
        0: new HeuristicAgent(),
        1: new HeuristicAgent(),
        2: new HeuristicAgent(),
        3: new HeuristicAgent(),
      };
      const outcome = playDealtRound({ agents, level, rng: mulberry32(seed * 15485863 + 3) });
      expect(outcome.ranking.first).not.toBe(outcome.ranking.second);
      expect(outcome.actions).toBeGreaterThan(0);
    }
    const elapsed = (performance.now() - start) / 1000;
    console.log(
      `【M4 自对弈】${games} 局全部正常终局；耗时 ${elapsed.toFixed(0)}s（${((elapsed / games) * 1000).toFixed(0)}ms/局）`,
    );
  });
});
