import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playRound } from '../../src/core/ai_v2/harness';
import type { AIConfig } from '../../src/core/ai_v2/config';
import type {
  Agent,
  AgentAction,
  Card,
  Combo,
  Level,
  Observation,
  Seat,
} from '../../src/core/ai_v2/types';

const LEVELS: readonly Level[] = ['2', '3', '5', '7', '9', 'J', 'K', 'A'];

/**
 * M5：默认配置 + 开启残局搜索（K=50 / depth=3 / M=8 / 预算 110ms，
 * 覆盖门控：margin=0.05 / 逐世界净占比 ≥ 0.6 / 层数 ≥ 2）。
 * 调参用环境变量（默认值即验收口径）：M5_DEALS（副牌数，默认 400）、M5_MARGIN、M5_SHARE、M5_MIN_DEPTH。
 */
const M5_CONFIG: AIConfig = {
  ...DEFAULT_AI_CONFIG,
  useSearch: true,
  ...(process.env.M5_MARGIN ? { searchSwitchMargin: Number(process.env.M5_MARGIN) } : {}),
  ...(process.env.M5_SHARE ? { searchSwitchMinWorldShare: Number(process.env.M5_SHARE) } : {}),
  ...(process.env.M5_MIN_DEPTH ? { searchSwitchMinDepth: Number(process.env.M5_MIN_DEPTH) } : {}),
};
/** M4 基线：默认配置（useSearch = false） */
const M4_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, useSearch: false };

/** 计时包装：记录 M5 队每次决策耗时（毫秒） */
class TimedAgent implements Agent {
  private readonly inner: HeuristicAgent;
  private readonly sink: number[];

  constructor(config: AIConfig, sink: number[]) {
    this.inner = new HeuristicAgent({ config });
    this.sink = sink;
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    const t0 = performance.now();
    const action = this.inner.chooseAction(observation, legal, canPass);
    this.sink.push(performance.now() - t0);
    return action;
  }

  chooseTribute(observation: Observation, options: readonly Card[]): Card {
    return this.inner.chooseTribute(observation, options);
  }

  chooseReturn(observation: Observation, options: readonly Card[]): Card {
    return this.inner.chooseReturn(observation, options);
  }
}

function buildAgents(m5Seats: readonly Seat[], m5Times: number[]): Record<Seat, Agent> {
  const agentAt = (seat: Seat): Agent =>
    m5Seats.includes(seat)
      ? new TimedAgent(M5_CONFIG, m5Times)
      : new HeuristicAgent({ config: M4_CONFIG });
  return { 0: agentAt(0), 1: agentAt(1), 2: agentAt(2), 3: agentAt(3) };
}

/** p95（最近秩法） */
function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1));
  return sorted[idx];
}

const DEALS = Number(process.env.M5_DEALS ?? '400');

describe('M5 benchmark（独立基准，不随 npm test 运行）', () => {
  it(`复盘对局：M5 队 vs M4 队，${DEALS} 副牌（同牌对调座位 = ${DEALS * 2} 局），胜率 > 50%，决策耗时 p95 ≤ 预算 × 1.2`, () => {
    let wins = 0;
    let games = 0;
    let searchLike = 0; // 耗时 ≥ 10ms 的决策数（粗判为走了搜索的决策）
    const m5Times: number[] = [];
    const start = performance.now();

    for (let dealIdx = 0; dealIdx < DEALS; dealIdx += 1) {
      const level = LEVELS[dealIdx % LEVELS.length];
      const deal = dealCards(level, mulberry32(20260401 + dealIdx * 6151));
      const firstLead = determineFirstLead({
        roundNumber: 1,
        level,
        markedCardOwner: deal.markedCardOwner,
      });
      // 同一副牌打两次并交换双方座位，消除座位与首出优势
      for (const m5Seats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
        const agents = buildAgents(m5Seats, m5Times);
        const outcome = playRound(
          { level, roundNumber: 1, hands: deal.hands, firstLead },
          agents,
        );
        if (m5Seats.includes(outcome.ranking.first)) wins += 1;
        games += 1;
      }
      if ((dealIdx + 1) % 20 === 0 || dealIdx + 1 === DEALS) {
        const elapsed = (performance.now() - start) / 1000;
        const current = ((wins / games) * 100).toFixed(1);
        console.log(
          `【M5 复盘进度】${dealIdx + 1}/${DEALS} 副（${games} 局）：M5 胜 ${wins}，当前胜率 ${current}%，` +
            `累计 ${elapsed.toFixed(0)}s（${((elapsed / games) * 1000).toFixed(0)}ms/局）`,
        );
      }
    }

    for (const t of m5Times) if (t >= 10) searchLike += 1;
    const p95 = percentile(m5Times, 0.95);
    const p99 = percentile(m5Times, 0.99);
    const max = m5Times.length === 0 ? 0 : Math.max(...m5Times);
    const budget = M5_CONFIG.searchBudgetMs;
    const elapsed = (performance.now() - start) / 1000;
    const rate = wins / games;
    const se = Math.sqrt((rate * (1 - rate)) / games);
    const ciLow = Math.max(0, rate - 1.96 * se);
    const ciHigh = Math.min(1, rate + 1.96 * se);
    console.log(
      `【M5 复盘对局】${DEALS} 副牌 × 2（对调座位）= ${games} 局：M5 队胜 ${wins} 局，` +
        `胜率 ${(rate * 100).toFixed(1)}%，95% CI [${(ciLow * 100).toFixed(1)}%, ${(ciHigh * 100).toFixed(1)}%]；` +
        `耗时 ${elapsed.toFixed(0)}s（${((elapsed / games) * 1000).toFixed(0)}ms/局）`,
    );
    console.log(
      `【M5 决策耗时】M5 队共 ${m5Times.length} 次决策（其中 ≥10ms 的搜索类决策 ${searchLike} 次，` +
        `${((searchLike / Math.max(1, m5Times.length)) * 100).toFixed(1)}%）：` +
        `p95 ${p95.toFixed(1)}ms，p99 ${p99.toFixed(1)}ms，max ${max.toFixed(1)}ms，` +
        `预算 ${budget}ms（验收上限 ${(budget * 1.2).toFixed(1)}ms）`,
    );

    expect(rate).toBeGreaterThan(0.5);
    expect(p95).toBeLessThanOrEqual(budget * 1.2);
  });
});
