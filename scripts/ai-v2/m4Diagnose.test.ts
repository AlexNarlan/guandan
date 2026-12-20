import { describe, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { buildContext, HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playRound } from '../../src/core/ai_v2/harness';
import type { AIConfig } from '../../src/core/ai_v2/config';
import type { Agent, AgentAction, Card, Combo, Level, Observation, Seat } from '../../src/core/ai_v2/types';

const LEVELS: readonly Level[] = ['2', '3', '5', '7', '9', 'J', 'K', 'A'];
const M3_BASELINE_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, teamCooperation: false };

function actionKey(action: AgentAction): string {
  if (action === 'pass') return 'pass';
  return `${action.type}@${action.cards.map((c) => c.id).sort().join('+')}`;
}

interface DiffStats {
  decisions: number;
  diffs: number;
  byBucket: Map<string, number>;
  examples: Map<string, string>;
}

function addBucket(stats: DiffStats, bucket: string, example: string): void {
  stats.byBucket.set(bucket, (stats.byBucket.get(bucket) ?? 0) + 1);
  if (!stats.examples.has(bucket)) stats.examples.set(bucket, example);
}

/** 同一观测上同时算 M4 与 M3 的决策，记录分歧（M4 的决策实际执行） */
class DualAgent implements Agent {
  private readonly m4 = new HeuristicAgent();
  private readonly m3 = new HeuristicAgent({ config: M3_BASELINE_CONFIG });
  private readonly stats: DiffStats;
  private readonly seatLabel: string;

  constructor(stats: DiffStats, seatLabel: string) {
    this.stats = stats;
    this.seatLabel = seatLabel;
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    const d4 = this.m4.decide(observation, legal, canPass);
    const d3 = this.m3.decide(observation, legal, canPass);
    this.stats.decisions += 1;
    if (actionKey(d4.action) !== actionKey(d3.action)) {
      this.stats.diffs += 1;
      const ctx = buildContext(observation, this.m4.currentBelief, DEFAULT_AI_CONFIG);
      const leading = observation.lastPlay === null ? 'lead' : 'follow';
      const partnerTable = observation.lastPlaySeat === 2 ? 'partnerTable' : 'opp/other';
      const bucket = `${ctx.mode}${ctx.role ? '/' + ctx.role : ''}${ctx.partnerProtect ? '+protect' : ''}|${leading}|${partnerTable}`;
      addBucket(
        this.stats,
        bucket,
        `${this.seatLabel} M4=${d4.reason} | M3=${d3.reason}`,
      );
    }
    return d4.action;
  }

  chooseTribute(observation: Observation, options: readonly Card[]) {
    return this.m4.chooseTribute(observation, options);
  }

  chooseReturn(observation: Observation, options: readonly Card[]) {
    return this.m4.chooseReturn(observation, options);
  }
}

describe('M4 诊断：M4 与 M3 决策日志对比', () => {
  it('统计分歧决策点（按 mode/role/是否领出/是否对家桌面分类）', () => {
    const deals = 80;
    const stats: DiffStats = { decisions: 0, diffs: 0, byBucket: new Map(), examples: new Map() };
    let m4Wins = 0;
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
      for (const m4Seats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
        const agents: Record<Seat, Agent> = {
          0: new DualAgent(stats, `${dealIdx}:s0`),
          1: new DualAgent(stats, `${dealIdx}:s1`),
          2: new DualAgent(stats, `${dealIdx}:s2`),
          3: new DualAgent(stats, `${dealIdx}:s3`),
        };
        const outcome = playRound(
          { level, roundNumber: 1, hands: deal.hands, firstLead },
          agents,
        );
        if (m4Seats.includes(outcome.ranking.first)) m4Wins += 1;
        games += 1;
      }
    }
    const elapsed = (performance.now() - start) / 1000;
    console.log(
      `【M4 诊断】${games} 局（${deals} 副牌 ×2）：M4 胜 ${m4Wins}（${((m4Wins / games) * 100).toFixed(1)}%）；` +
        `决策总数 ${stats.decisions}，分歧 ${stats.diffs}（${((stats.diffs / stats.decisions) * 100).toFixed(1)}%）；耗时 ${elapsed.toFixed(0)}s`,
    );
    const sorted = [...stats.byBucket.entries()].sort((a, b) => b[1] - a[1]);
    for (const [bucket, count] of sorted) {
      console.log(`  ${bucket}: ${count}  | 例：${stats.examples.get(bucket)}`);
    }
  });
});
