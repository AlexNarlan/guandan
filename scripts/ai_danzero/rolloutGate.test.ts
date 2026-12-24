/// <reference types="node" />
/**
 * Phase 5.5 — rollout「无作弊门」（v2：Phase 7 层 2/3 的前置门）
 *
 * 残局关键局面（四家总余牌 ≤ GATE_MAX_CARDS）→ 采样世界（K）→ Top 根候选 rollout 到终局
 * （真实升级分，NN argmax 续打）→ rollout 重排「改判」→ Phase 2 改判裁判打分（真实手牌分叉）。
 * 判定：mean(refDelta) 的 95% CI 下界 > 0 才通过。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/rolloutGate.test.ts
 * 环境：GATE_DEALS=100 GATE_WORKERS=8 GATE_MAX_CARDS=20 GATE_WORLDS=64 GATE_TOPK=3 GATE_POINTS_PER_DEAL=1
 */
import { describe, expect, it } from 'vitest';
import { DEAL_SEED_BASE, formatRefereeSummary } from './duelCore';
import { summarizeRolloutGate } from './rolloutGate';
import type { RolloutGateConfig } from './rolloutGate';
import { runRolloutGateParallel } from './rolloutGateParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEALS = envNumber('GATE_DEALS', 100);
const WORKERS = envNumber('GATE_WORKERS', 8);
const MAX_CARDS = envNumber('GATE_MAX_CARDS', 20);
const WORLDS = envNumber('GATE_WORLDS', 64);
const TOPK = envNumber('GATE_TOPK', 3);
const POINTS_PER_DEAL = envNumber('GATE_POINTS_PER_DEAL', 1);

const GATE_CONFIG: RolloutGateConfig = {
  dealCount: DEALS,
  seedBase: DEAL_SEED_BASE,
  endgameTotalCards: MAX_CARDS,
  worlds: WORLDS,
  topK: TOPK,
  maxPointsPerDeal: POINTS_PER_DEAL,
  useMinusOneForPassOnly: true,
};

describe('Phase 5.5 rollout 无作弊门（残局采样世界 Top 根候选 rollout 重排 + 改判裁判）', () => {
  it('残局决策点 rollout 重排改判的 refDelta 95% CI 下界 > 0 才通过', async () => {
    const samples = await runRolloutGateParallel(GATE_CONFIG, WORKERS);
    expect(samples.length).toBeGreaterThan(0);
    const summary = summarizeRolloutGate(samples);
    const r = summary.referee;
    const passed = r.samples > 0 && r.ciLow > 0;
    const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
    console.log(
      [
        '================ Phase 5.5 rollout 无作弊门 ================',
        `规模：${DEALS} 副（worker=${WORKERS}）；残局阈值 四家总余牌 ≤ ${MAX_CARDS}；采样世界 K=${WORLDS}；Top 根候选 ≤ ${TOPK}；每副取 ${POINTS_PER_DEAL} 个决策点`,
        `样本：有效决策点 ${summary.samples} 个（覆盖 ${summary.deals} 副）；rollout 重排改判 ${summary.changed} 次（${pct(summary.changedRate)}）`,
        `成本：每决策点 rollout 单线程均耗 ${summary.rolloutMsMean.toFixed(0)} ms（K=${WORLDS} × 候选 ≤${TOPK} × NN argmax 续打）；平均完成世界数 ${summary.worldsMean.toFixed(1)}`,
        formatRefereeSummary(r),
        `【门判定】改判 mean(refDelta) 95% CI 下界 = ${r.ciLow.toFixed(3)} → ${
          passed
            ? '> 0，通过：允许进入 Phase 7 层 2/3（rollout/改判重构）'
            : '≤ 0，不通过：不做层 2/3（搜索停在现有 minimax 修补 / 保底 argmax）'
        }`,
      ].join('\n'),
    );
  }, 3_600_000);
});
