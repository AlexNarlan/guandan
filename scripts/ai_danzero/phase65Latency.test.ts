/// <reference types="node" />
/**
 * Phase 6.5 验收 — p50/p95 延迟记录（Node 26 侧）
 *
 * 场景：balanced 档、trigger=always（强制走深搜路径）、不同手牌张数（4/8/12/16）；
 * 对比：JS 后端 vs WASM(SIMD) 后端；同步 chooseAction vs 异步 chooseActionAsync（内联异步 + 全局 deadline）。
 * 两套预算口径：
 *   A. 生产默认：budgetMs=28 + rowBudget=64（JS 受墙钟 28ms 截断；WASM 由行预算 64 行确定性截断）
 *   B. 行预算主导：budgetMs 极大 + rowBudget=64（纯速度/确定性对比：两后端都跑满 64 行）
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/phase65Latency.test.ts
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { deckCards } from '../../src/core/__tests__/helpers';
import { legalCombos } from '../../src/core/ai_v2/adapter';
import type { Observation, Seat } from '../../src/core/ai_v2/types';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { DanZeroSearchAgent } from '../../src/core/ai_danzero/DanZeroSearchAgent';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const ITERS = envNumber('LAT_ITERS', 20);
const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS = readFileSync(WEIGHTS_PATH);
const JS_MODEL = new DanZeroModel(WEIGHTS);
const KERNEL = DanZeroWasmKernel.instantiate(readFileSync(KERNEL_PATH), WEIGHTS);
const WASM_MODEL = new DanZeroModel(WEIGHTS, { backend: 'wasm', wasmKernel: KERNEL });

function countsFor(handLength: number): Record<Seat, number> {
  const others = 108 - handLength;
  const a = Math.floor(others / 3);
  const b = Math.floor((others - a) / 2);
  return { 0: handLength, 1: a, 2: b, 3: others - a - b };
}

const HANDS: Record<number, readonly string[]> = {
  4: ['S5', 'C5', 'H10', 'D8'],
  8: ['S5', 'C5', 'H5', 'S6', 'C6', 'H6', 'D9', 'S9'],
  12: ['S5', 'C5', 'H5', 'S6', 'C6', 'H6', 'D9', 'S9', 'C9', 'SA', 'DA', 'HA'],
  16: [
    'S5', 'C5', 'H5', 'S6', 'C6', 'H6', 'D9', 'S9', 'C9',
    'SA', 'DA', 'HA', 'S10', 'C10', 'H10', 'D10',
  ],
};

function observationOf(hand: readonly string[]): Observation {
  const cards = deckCards(...hand);
  return Object.freeze({
    hand: Object.freeze(cards),
    handCounts: Object.freeze(countsFor(cards.length)),
    playHistory: Object.freeze([]),
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: Object.freeze([]),
    level: '2',
    tribute: null,
  });
}

function percentile(sorted: readonly number[], p: number): number {
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return sorted[idx];
}

interface Row {
  readonly label: string;
  readonly p50: number;
  readonly p95: number;
  readonly rowsMean: number;
  readonly firstKey: string;
}

async function measure(
  label: string,
  params: DanZeroSearchParameters,
  handSize: number,
  run: (agent: DanZeroSearchAgent, obs: Observation, legal: ReturnType<typeof legalCombos>) => Promise<void> | void,
  model: DanZeroModel,
): Promise<Row> {
  const obs = observationOf(HANDS[handSize]);
  const legal = legalCombos(obs.hand, obs.level, obs.lastPlay);
  const agent = new DanZeroSearchAgent({
    model,
    params,
    tier: 'balanced',
    triggerMode: 'always',
    useMinusOneForPassOnly: true,
    name: label,
  });
  await run(agent, obs, legal); // 预热
  const durations: number[] = [];
  let rowsTotal = 0;
  let firstKey = '';
  for (let i = 0; i < ITERS; i += 1) {
    const started = performance.now();
    await run(agent, obs, legal);
    durations.push(performance.now() - started);
    rowsTotal += agent.lastDecision?.stats.rowsUsed ?? 0;
    if (firstKey === '') firstKey = agent.lastDecision?.stats.chosenKey ?? '';
  }
  durations.sort((a, b) => a - b);
  return {
    label,
    p50: percentile(durations, 0.5),
    p95: percentile(durations, 0.95),
    rowsMean: rowsTotal / ITERS,
    firstKey,
  };
}

describe('Phase 6.5 — p50/p95 延迟记录（balanced / trigger=always）', () => {
  it('A. 生产默认（budgetMs=28 + rowBudget=64）与 B. 行预算主导（budgetMs=1e9 + rowBudget=64）', async () => {
    const prodParams: DanZeroSearchParameters = { ...searchParametersForTier('balanced') };
    const rowOnlyParams: DanZeroSearchParameters = {
      ...searchParametersForTier('balanced'),
      budgetMs: 1_000_000_000,
    };
    const lines: string[] = [];
    for (const [title, params] of [
      ['A. 生产默认（budgetMs=28 + rowBudget=64）', prodParams],
      ['B. 行预算主导（budgetMs=1e9 + rowBudget=64）', rowOnlyParams],
    ] as const) {
      lines.push(`================ ${title} ================`);
      for (const handSize of [4, 8, 12, 16]) {
        const rows: Row[] = [];
        rows.push(
          await measure(
            'js-sync',
            params,
            handSize,
            (agent, obs, legal) => {
              agent.chooseAction(obs, legal.combos, legal.canPass);
            },
            JS_MODEL,
          ),
        );
        rows.push(
          await measure(
            'wasm-sync',
            params,
            handSize,
            (agent, obs, legal) => {
              agent.chooseAction(obs, legal.combos, legal.canPass);
            },
            WASM_MODEL,
          ),
        );
        rows.push(
          await measure(
            'wasm-async',
            params,
            handSize,
            async (agent, obs, legal) => {
              await agent.chooseActionAsync(obs, legal.combos, legal.canPass);
            },
            WASM_MODEL,
          ),
        );
        lines.push(
          `  手牌 ${String(handSize).padStart(2)} 张：` +
            rows
              .map(
                (r) =>
                  `${r.label} p50=${r.p50.toFixed(1)}ms p95=${r.p95.toFixed(1)}ms rows=${r.rowsMean.toFixed(1)}`,
              )
              .join(' ｜ '),
        );
        const wasmSync = rows.find((r) => r.label === 'wasm-sync');
        const wasmAsync = rows.find((r) => r.label === 'wasm-async');
        expect(wasmSync?.firstKey).toBeDefined();
        // wasm 同步 / 异步（全局 deadline 充足时）给出同一决策
        expect(wasmAsync?.firstKey).toBe(wasmSync?.firstKey);
        expect(wasmSync?.rowsMean).toBeGreaterThan(0);
      }
    }
    console.log(['[phase65 延迟]', ...lines].join('\n'));
    expect(prodParams.rowBudget).toBe(64);
  }, 900_000);
});
