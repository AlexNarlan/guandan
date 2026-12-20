import { describe, it } from 'vitest';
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
const M5_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, useSearch: true };
const M4_CONFIG: AIConfig = { ...DEFAULT_AI_CONFIG, useSearch: false };
const DEALS = Number(process.env.M5_DIAG_DEALS ?? '30');

interface DiagSink {
  total: number;
  search: number;
  kept: number; // 搜索后保留启发式首选
  override: number; // 搜索改选其他动作
  unique: number; // 唯一候选 / 无合法出牌
  fallbackLike: number; // 决策耗时 ≥ 10ms 但 reason 不是 search（多为预算内未完成 → 降级 + 启发式重算）
  depth: Record<string, number>;
  overrideDepth: Record<string, number>;
  overrideDelta: number[];
  keptDelta: number[];
  samples: number[];
  timeSearch: number[];
  timeOther: number[];
}

class DiagAgent implements Agent {
  private readonly inner: HeuristicAgent;
  private readonly sink: DiagSink;

  constructor(config: AIConfig, sink: DiagSink) {
    this.inner = new HeuristicAgent({ config });
    this.sink = sink;
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    const t0 = performance.now();
    const decision = this.inner.decide(observation, legal, canPass);
    const dt = performance.now() - t0;
    this.sink.total += 1;
    if (decision.reason.startsWith('search')) {
      this.sink.search += 1;
      this.sink.timeSearch.push(dt);
      const m = /depth=(\d+)/.exec(decision.reason);
      const key = m ? m[1] : '?';
      this.sink.depth[key] = (this.sink.depth[key] ?? 0) + 1;
      const sm = /samples=(\d+)\/(\d+)/.exec(decision.reason);
      if (sm) this.sink.samples.push(Number(sm[1]));
      if (decision.reason.includes('保留启发式首选')) {
        this.sink.kept += 1;
        const km = /领先 (-?[\d.]+)/.exec(decision.reason);
        if (km) this.sink.keptDelta.push(Number(km[1]));
      } else if (decision.reason.includes('唯一候选') || decision.reason.includes('无合法出牌')) {
        this.sink.unique += 1;
      } else {
        this.sink.override += 1;
        this.sink.overrideDepth[key] = (this.sink.overrideDepth[key] ?? 0) + 1;
        const dm = /delta=(-?[\d.]+)/.exec(decision.reason);
        if (dm) this.sink.overrideDelta.push(Number(dm[1]));
      }
    } else {
      this.sink.timeOther.push(dt);
      if (dt >= 10) this.sink.fallbackLike += 1;
    }
    return decision.action;
  }

  chooseTribute(observation: Observation, options: readonly Card[]): Card {
    return this.inner.chooseTribute(observation, options);
  }

  chooseReturn(observation: Observation, options: readonly Card[]): Card {
    return this.inner.chooseReturn(observation, options);
  }
}

function pct(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))];
}

describe('M5 diagnose（独立诊断脚本）', () => {
  it(`搜索占比 / 深度分布 / 耗时分布（${DEALS} 副牌，M5 vs M4）`, () => {
    const sink: DiagSink = {
      total: 0,
      search: 0,
      kept: 0,
      override: 0,
      unique: 0,
      fallbackLike: 0,
      depth: {},
      overrideDepth: {},
      overrideDelta: [],
      keptDelta: [],
      samples: [],
      timeSearch: [],
      timeOther: [],
    };
    for (let dealIdx = 0; dealIdx < DEALS; dealIdx += 1) {
      const level = LEVELS[dealIdx % LEVELS.length];
      const deal = dealCards(level, mulberry32(20260401 + dealIdx * 6151));
      const firstLead = determineFirstLead({
        roundNumber: 1,
        level,
        markedCardOwner: deal.markedCardOwner,
      });
      for (const m5Seats of [[0, 2], [1, 3]] as readonly (readonly Seat[])[]) {
        const agentAt = (seat: Seat): Agent =>
          m5Seats.includes(seat)
            ? new DiagAgent(M5_CONFIG, sink)
            : new HeuristicAgent({ config: M4_CONFIG });
        playRound(
          { level, roundNumber: 1, hands: deal.hands, firstLead },
          { 0: agentAt(0), 1: agentAt(1), 2: agentAt(2), 3: agentAt(3) },
        );
      }
    }
    const avg = (xs: readonly number[]) =>
      xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
    console.log(
      `【M5 诊断】M5 决策 ${sink.total} 次：搜索接管 ${sink.search} 次（${((sink.search / sink.total) * 100).toFixed(1)}%），` +
        `≥10ms 但非 search 的疑似降级 ${sink.fallbackLike} 次；` +
        `深度分布 ${JSON.stringify(sink.depth)}`,
    );
    console.log(
      `【M5 诊断】search 决策耗时：avg ${avg(sink.timeSearch).toFixed(1)}ms / p95 ${pct(sink.timeSearch, 0.95).toFixed(1)}ms；` +
        `其余决策：avg ${avg(sink.timeOther).toFixed(1)}ms / p95 ${pct(sink.timeOther, 0.95).toFixed(1)}ms`,
    );
    const positives = sink.overrideDelta.filter((d) => d > 0).length;
    console.log(
      `【M5 诊断】覆盖/保留：override ${sink.override} 次（按深度 ${JSON.stringify(sink.overrideDepth)}，` +
        `delta avg ${avg(sink.overrideDelta).toFixed(2)}，正值 ${positives}/${sink.overrideDelta.length}）` +
        ` / 若启发式领先不足而保留 ${sink.kept} 次（领先 avg ${avg(sink.keptDelta).toFixed(2)}，max ${Math.max(0, ...sink.keptDelta).toFixed(2)}）` +
        ` / 唯一候选 ${sink.unique}；平均采用样本数 ${avg(sink.samples).toFixed(1)}`,
    );
  });
});
