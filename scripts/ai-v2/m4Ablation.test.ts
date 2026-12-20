import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import { DEFAULT_AI_CONFIG } from '../../src/core/ai_v2/config';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playRound } from '../../src/core/ai_v2/harness';
import type { AIConfig } from '../../src/core/ai_v2/config';
import type { Agent, Level, Seat } from '../../src/core/ai_v2/types';

const LEVELS: readonly Level[] = ['2', '3', '5', '7', '9', 'J', 'K', 'A'];
const M3_BASELINE_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, teamCooperation: false };

interface Ablation {
  readonly name: string;
  readonly overrides: Partial<AIConfig>;
}

/** 4.6 各项：每次只关掉一项（相对 full-M4），看对 M3 基线的胜率是否下降（下降 = 正贡献，上升 = 负贡献） */
const ABLATIONS: readonly Ablation[] = [
  { name: 'full-M4', overrides: {} },
  { name: '-NormalProtect', overrides: { partnerProtectCards: 0 } },
  { name: '-PartnerProtectLeadValue', overrides: { partnerProtectLeadValue: 0 } },
  { name: '-PartnerFirstDefense', overrides: { partnerFirstDefenseMultiplier: 1 } },
  { name: '-PartnerFirstBomb', overrides: { partnerFirstBombPenaltyMultiplier: 1 } },
  { name: '-SupporterPi', overrides: { oppFirstSupporterPiMultiplier: 1 } },
  {
    name: '-SupporterIntercept&Pass',
    overrides: { oppFirstSupporterInterceptValue: 0, oppFirstSupporterPassBonus: 0 },
  },
  { name: '-RunnerShed', overrides: { oppFirstRunnerShedBonus: 0 } },
  { name: 'baseline-M3', overrides: { teamCooperation: false } },
];

function playMatch(
  config: AIConfig,
  deals: number,
): { rate: number; low: number; high: number; games: number } {
  let wins = 0;
  let games = 0;
  for (let dealIdx = 0; dealIdx < deals; dealIdx += 1) {
    const level = LEVELS[dealIdx % LEVELS.length];
    const deal = dealCards(level, mulberry32(20260701 + dealIdx * 7331));
    const firstLead = determineFirstLead({
      roundNumber: 1,
      level,
      markedCardOwner: deal.markedCardOwner,
    });
    for (const m4Seats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
      const agentAt = (seat: Seat): Agent =>
        m4Seats.includes(seat)
          ? new HeuristicAgent({ config })
          : new HeuristicAgent({ config: M3_BASELINE_CONFIG });
      const agents: Record<Seat, Agent> = {
        0: agentAt(0),
        1: agentAt(1),
        2: agentAt(2),
        3: agentAt(3),
      };
      const outcome = playRound(
        { level, roundNumber: 1, hands: deal.hands, firstLead },
        agents,
      );
      if (m4Seats.includes(outcome.ranking.first)) wins += 1;
      games += 1;
    }
  }
  const rate = wins / games;
  const se = Math.sqrt((rate * (1 - rate)) / games);
  return { rate, low: rate - 1.96 * se, high: rate + 1.96 * se, games };
}

describe('M4 消融检查（简短版：100 副牌 × 2 = 200 局 / 项，独立基准）', () => {
  it('逐项关闭 4.6 特性：确认没有负贡献项', () => {
    const deals = 100;
    const rows: string[] = [];
    const start = performance.now();
    let fullRate = 0;
    for (const ablation of ABLATIONS) {
      const config: AIConfig = { ...DEFAULT_AI_CONFIG, ...ablation.overrides };
      const result = playMatch(config, deals);
      if (ablation.name === 'full-M4') fullRate = result.rate;
      rows.push(
        `${ablation.name.padEnd(28)} 胜率 ${(result.rate * 100).toFixed(1)}%  ` +
          `95% CI [${(result.low * 100).toFixed(1)}%, ${(result.high * 100).toFixed(1)}%]  ` +
          `相对 full-M4 ${((result.rate - fullRate) * 100 >= 0 ? '+' : '')}${((result.rate - fullRate) * 100).toFixed(1)}pp`,
      );
    }
    const elapsed = (performance.now() - start) / 1000;
    console.log(
      `【M4 消融检查】${deals} 副牌 × 2 = ${deals * 2} 局/项，耗时 ${elapsed.toFixed(0)}s（200 局/项的 95% CI 约 ±7pp，只用于粗筛“明显负贡献”）\n` +
        rows.join('\n'),
    );
    // 冒烟：全部条目都正常跑完即可（统计口径见上）
    expect(rows).toHaveLength(ABLATIONS.length);
  }, 1_800_000);
});
