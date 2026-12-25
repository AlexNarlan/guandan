/// <reference types="node" />
/**
 * 基座 top-2 Q 差分布统计（供 PPO 残差头标定温度 τ 用；独立 benchmark，不进 npm test）。
 *
 * 采样：基座 DanZeroAgent（哨兵编码）自对弈的单局对局；在每个 >=2 候选、非 H1 收尾的决策点，
 * 对全部合法候选（含 PASS）做一次 WASM 批量前向，记录 Q 排序后的 top1−top2 差值；
 * 另导出 30 个真实决策 fixture（state513 + actions54 + Q）供 Python 侧逐位对齐校验。
 *
 * 输出：out/qGapStats.json（分位数、不同 τ 下第二候选被采样的概率、fixtures）。
 * 运行：MASTER_DUEL_WASM=1 QGAP_DEALS=20 npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/qGapStats.test.ts
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { determineFirstLead, GameRound } from '../../src/core/GameRound';
import { legalActions, observeRound } from '../../src/core/ai_v2/adapter';
import type { Combo } from '../../src/core/ai_v2/types';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { encodeAction, encodeState } from '../../src/core/ai_danzero/DanZeroEncoder';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEALS = envNumber('QGAP_DEALS', 20);
const FIXTURES = envNumber('QGAP_FIXTURES', 30);
const OUT_PATH = resolve(process.cwd(), 'scripts/ai_danzero/out/qGapStats.json');
const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');

function quantile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return sorted[idx];
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

describe('基座 top-2 Q 差分布（τ 标定）', () => {
  it(`${DEALS} 副基座自对弈单局：top1−top2 Q 差分布 + fixtures`, () => {
    const weights = readFileSync(WEIGHTS_PATH);
    const kernel = DanZeroWasmKernel.instantiate(readFileSync(KERNEL_PATH), weights);
    const model = new DanZeroModel(weights, { backend: 'wasm', wasmKernel: kernel });

    const gaps: number[] = [];
    const top1s: number[] = [];
    const fixtures: Array<{
      state: number[];
      actions: number[][];
      qs: number[];
      candidates: Array<{ type: string; key: number; size: number } | 'pass'>;
    }> = [];

    for (let dealIdx = 0; dealIdx < DEALS; dealIdx += 1) {
      const deal = dealCards('2', mulberry32(990000 + dealIdx * 7919));
      const round = new GameRound({
        level: '2',
        roundNumber: 1,
        hands: deal.hands,
        firstLead: determineFirstLead({
          roundNumber: 1,
          level: '2',
          markedCardOwner: deal.markedCardOwner,
        }),
      });
      while (!round.isFinished) {
        const abs = round.currentTurn;
        const obs = observeRound(round, abs);
        const legal = legalActions(obs);
        const candidates: Array<Combo | 'pass'> = [...legal.combos];
        if (legal.canPass) candidates.push('pass');

        let action: Combo | 'pass';
        const handSize = obs.hand.length;
        const finisher = legal.combos.find((c) => c.size === handSize);
        if (legal.combos.length === 0) {
          action = 'pass';
        } else if (legal.combos.length === 1 && !legal.canPass) {
          action = legal.combos[0];
        } else if (finisher) {
          action = finisher;
        } else if (candidates.length >= 2) {
          const state = encodeState(obs, undefined, { useMinusOneForPassOnly: true });
          const actionVecs = candidates.map((c) => encodeAction(c));
          const qs = model.predictBatchWithSharedState(state, actionVecs);
          const sortedQ = Array.from(qs).sort((a, b) => b - a);
          gaps.push(sortedQ[0] - sortedQ[1]);
          top1s.push(sortedQ[0]);
          if (fixtures.length < FIXTURES) {
            fixtures.push({
              state: Array.from(state),
              actions: actionVecs.map((v) => Array.from(v)),
              qs: Array.from(qs),
              candidates: candidates.map((c) =>
                c === 'pass' ? 'pass' : { type: c.type, key: c.key, size: c.size },
              ),
            });
          }
          let best = 0;
          for (let i = 1; i < qs.length; i += 1) if (qs[i] > qs[best]) best = i;
          action = candidates[best];
        } else {
          action = legal.combos[0] ?? 'pass';
        }
        if (action === 'pass') round.pass(abs);
        else round.play(abs, action.cards);
      }
    }

    gaps.sort((a, b) => a - b);
    top1s.sort((a, b) => a - b);
    const meanGap = gaps.reduce((a, b) => a + b, 0) / Math.max(1, gaps.length);
    const varGap =
      gaps.reduce((acc, g) => acc + (g - meanGap) ** 2, 0) / Math.max(1, gaps.length - 1);
    const tauProbs: Record<string, number> = {};
    for (const tau of [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]) {
      // softmax(Q/τ) 采样：第二候选概率 = sigmoid(-gap/τ)（两候选情形），取均值
      tauProbs[String(tau)] =
        gaps.reduce((acc, g) => acc + sigmoid(-g / tau), 0) / Math.max(1, gaps.length);
    }
    const payload = {
      deals: DEALS,
      decisions: gaps.length,
      gapQuantiles: {
        p10: quantile(gaps, 0.1),
        p25: quantile(gaps, 0.25),
        p50: quantile(gaps, 0.5),
        p75: quantile(gaps, 0.75),
        p90: quantile(gaps, 0.9),
        p95: quantile(gaps, 0.95),
        p99: quantile(gaps, 0.99),
        max: gaps[gaps.length - 1] ?? 0,
        mean: meanGap,
        std: Math.sqrt(Math.max(0, varGap)),
      },
      top1Quantiles: {
        p10: quantile(top1s, 0.1),
        p50: quantile(top1s, 0.5),
        p90: quantile(top1s, 0.9),
      },
      tauSamplingSecondProb: tauProbs,
      fixtures,
    };
    mkdirSync(dirname(OUT_PATH), { recursive: true });
    writeFileSync(OUT_PATH, JSON.stringify(payload));
    console.log(
      [
        `\n=== top-2 Q 差分布：${DEALS} 副，${gaps.length} 个决策 ===`,
        `gap: p25=${payload.gapQuantiles.p25.toFixed(3)} p50=${payload.gapQuantiles.p50.toFixed(3)} ` +
          `p75=${payload.gapQuantiles.p75.toFixed(3)} p90=${payload.gapQuantiles.p90.toFixed(3)} ` +
          `mean=${meanGap.toFixed(3)} std=${payload.gapQuantiles.std.toFixed(3)}`,
        `τ 下第二候选被采样平均概率: ${Object.entries(tauProbs)
          .map(([t, p]) => `τ=${t}:${(p * 100).toFixed(1)}%`)
          .join(' | ')}`,
        `fixtures: ${fixtures.length} 个 → ${OUT_PATH}`,
      ].join('\n'),
    );
    expect(gaps.length).toBeGreaterThan(100);
  }, 600_000);
});
