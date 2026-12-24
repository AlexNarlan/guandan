/// <reference types="node" />
/**
 * Phase 6 验收 — WASM SIMD 内核（Node 26 侧）
 *
 * 验收项（方案 v2 Phase 6）：
 * 1. 数值：逐值 max |ΔQ| ≤ 1e-4（JS 前向 vs wasm 前向），在 ≥1 万个 state×action fixture 上验证；
 * 2. 排序：凡 argmax 不一致处，JS 的 top1 − top2 Q 差必须 < 1e-4（仅允许近似平局翻序）；
 * 3. 速度：predictBatch ≥ 4×（目标 6×）；
 * 4. 黄金样本：wasm 前向 vs Python/NumPy 参考值 < 1e-4。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/wasmBenchmark.test.ts
 * 环境：WASM_FIXTURES=10000（state×action 对数，按 10 动作/状态成组）、WASM_BENCH_ITERS=40、WASM_BENCH_ROUNDS=5
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../../src/core/Deck';
import {
  DANZERO_ACTION_DIM,
  DANZERO_STATE_DIM,
  DanZeroModel,
} from '../../src/core/ai_danzero/DanZeroModel';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';
import goldenRaw from '../../src/core/ai_danzero/danzero_golden_samples.json?raw';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS = readFileSync(WEIGHTS_PATH);
const KERNEL_BYTES = readFileSync(KERNEL_PATH);

const FIXTURE_PAIRS = envNumber('WASM_FIXTURES', 10_000);
const BENCH_ITERS = envNumber('WASM_BENCH_ITERS', 40);
const BENCH_ROUNDS = envNumber('WASM_BENCH_ROUNDS', 5);
const ACTIONS_PER_STATE = 10;

interface GoldenFile {
  readonly samples: readonly { readonly id: number; readonly input: readonly number[]; readonly q: number; readonly q_hex: string }[];
}

const GOLDEN = JSON.parse(goldenRaw) as GoldenFile;

/** 模拟编码器输出的状态特征：大量 0/±1 + 少量小计数（贴近真实稀疏分布） */
function makeStateFixture(rng: () => number): Float32Array {
  const state = new Float32Array(DANZERO_STATE_DIM);
  for (let i = 0; i < state.length; i += 1) {
    const r = rng();
    if (r < 0.72) state[i] = 0;
    else if (r < 0.86) state[i] = 1;
    else if (r < 0.94) state[i] = -1;
    else state[i] = Math.floor(rng() * 5);
  }
  return state;
}

/** 模拟 card2array 动作编码：约 15% 为 PASS（全 -1），其余为稀疏计数（0..3） */
function makeActionFixture(rng: () => number): Float32Array {
  const action = new Float32Array(DANZERO_ACTION_DIM);
  if (rng() < 0.15) {
    action.fill(-1);
    return action;
  }
  const slots = 1 + Math.floor(rng() * 3);
  for (let k = 0; k < slots; k += 1) {
    const slot = Math.floor(rng() * DANZERO_ACTION_DIM);
    action[slot] = 1 + Math.floor(rng() * 3);
  }
  return action;
}

function argmaxWithSecond(qs: Float32Array): { top1: number; top2: number; index: number } {
  let top1 = Number.NEGATIVE_INFINITY;
  let top2 = Number.NEGATIVE_INFINITY;
  let index = 0;
  for (let i = 0; i < qs.length; i += 1) {
    const q = qs[i];
    if (q > top1) {
      top2 = top1;
      top1 = q;
      index = i;
    } else if (q > top2) {
      top2 = q;
    }
  }
  return { top1, top2, index };
}

function backendModels(): { js: DanZeroModel; wasm: DanZeroModel; kernel: DanZeroWasmKernel } {
  const kernel = DanZeroWasmKernel.instantiate(KERNEL_BYTES, WEIGHTS);
  const wasm = new DanZeroModel(WEIGHTS, { backend: 'wasm', wasmKernel: kernel });
  const js = new DanZeroModel(WEIGHTS);
  expect(wasm.backend).toBe('wasm');
  expect(js.backend).toBe('js');
  return { js, wasm, kernel };
}

describe('Phase 6 — WASM SIMD 内核验收（黄金 / 数值 / 排序 / 速度）', () => {
  it('黄金样本：wasm 前向 vs Python/NumPy 参考值 < 1e-4，且与 JS 前向逐值差异 < 1e-4', () => {
    const { js, wasm } = backendModels();
    let maxGoldenErr = 0;
    let maxJsDiff = 0;
    for (const sample of GOLDEN.samples) {
      const input = Float32Array.from(sample.input);
      const qWasm = wasm.predict(input);
      const qJs = js.predict(input);
      maxGoldenErr = Math.max(maxGoldenErr, Math.abs(qWasm - Math.fround(sample.q)));
      maxJsDiff = Math.max(maxJsDiff, Math.abs(qWasm - qJs));
      expect(Math.abs(qWasm - Math.fround(sample.q)), `样本 ${sample.id} 黄金误差`).toBeLessThan(1e-4);
      expect(Math.abs(qWasm - qJs), `样本 ${sample.id} wasm vs js`).toBeLessThan(1e-4);
    }
    console.log(
      `[wasm] 黄金 10 组：max |wasm − Python| = ${maxGoldenErr.toExponential(3)}，max |wasm − js| = ${maxJsDiff.toExponential(3)}`,
    );
  }, 120_000);

  it('≥1 万个 state×action fixture：逐值 max|ΔQ| ≤ 1e-4；argmax 不一致处 JS top1−top2 < 1e-4', () => {
    const { js, wasm } = backendModels();
    const rng = mulberry32(20261224);
    const stateCount = Math.ceil(FIXTURE_PAIRS / ACTIONS_PER_STATE);
    let pairs = 0;
    let maxAbsDiff = 0;
    let argmaxMismatch = 0;
    let worstMismatchMargin = 0;
    for (let s = 0; s < stateCount; s += 1) {
      const state = makeStateFixture(rng);
      const actions: Float32Array[] = [];
      for (let a = 0; a < ACTIONS_PER_STATE; a += 1) actions.push(makeActionFixture(rng));
      const qJs = js.predictBatchWithSharedState(state, actions);
      const qWasm = wasm.predictBatchWithSharedState(state, actions);
      for (let a = 0; a < actions.length; a += 1) {
        pairs += 1;
        const diff = Math.abs(qJs[a] - qWasm[a]);
        if (diff > maxAbsDiff) maxAbsDiff = diff;
        expect(diff, `state ${s} action ${a} |ΔQ|`).toBeLessThan(1e-4);
      }
      const jsBest = argmaxWithSecond(qJs);
      const wasmBest = argmaxWithSecond(qWasm);
      if (jsBest.index !== wasmBest.index) {
        argmaxMismatch += 1;
        const margin = jsBest.top1 - jsBest.top2;
        worstMismatchMargin = Math.max(worstMismatchMargin, margin);
        expect(margin, `state ${s} argmax 翻序处的 JS top1−top2 差`).toBeLessThan(1e-4);
      }
    }
    console.log(
      `[wasm] fixtures：${pairs} 个 state×action，max |ΔQ| = ${maxAbsDiff.toExponential(3)}；argmax 不一致 ${argmaxMismatch}/${stateCount} 组（最差 JS top1−top2 差 = ${worstMismatchMargin.toExponential(3)}）`,
    );
    expect(pairs).toBeGreaterThanOrEqual(10_000);
  }, 600_000);

  it('速度：predictBatchWithSharedState ≥ 4×（目标 6×），打印 batch=1/10/27 表', () => {
    const { js, wasm } = backendModels();
    const rng = mulberry32(777);
    const state = makeStateFixture(rng);
    const batches: Record<number, Float32Array[]> = {
      1: [makeActionFixture(rng)],
      10: Array.from({ length: 10 }, () => makeActionFixture(rng)),
      27: Array.from({ length: 27 }, () => makeActionFixture(rng)),
    };
    const timeOf = (fn: () => Float32Array): number => {
      const started = performance.now();
      for (let i = 0; i < BENCH_ITERS; i += 1) fn();
      return performance.now() - started;
    };
    const median = (values: number[]): number => {
      const sorted = [...values].sort((a, b) => a - b);
      return sorted[Math.floor(sorted.length / 2)];
    };
    const rows: string[] = [];
    const ratios: number[] = [];
    for (const batchSize of [1, 10, 27]) {
      const actions = batches[batchSize];
      js.predictBatchWithSharedState(state, actions);
      wasm.predictBatchWithSharedState(state, actions);
      const jsRuns: number[] = [];
      const wasmRuns: number[] = [];
      for (let round = 0; round < BENCH_ROUNDS; round += 1) {
        jsRuns.push(timeOf(() => js.predictBatchWithSharedState(state, actions)));
        wasmRuns.push(timeOf(() => wasm.predictBatchWithSharedState(state, actions)));
      }
      const jsMs = median(jsRuns) / BENCH_ITERS;
      const wasmMs = median(wasmRuns) / BENCH_ITERS;
      const ratio = jsMs / wasmMs;
      ratios.push(ratio);
      rows.push(
        `  batch=${String(batchSize).padStart(2)}：js ${jsMs.toFixed(3)} ms/次，wasm ${wasmMs.toFixed(3)} ms/次 → ${ratio.toFixed(2)}×`,
      );
    }
    console.log(
      [`[wasm] predictBatchWithSharedState 速度（${BENCH_ITERS} 次/轮 × ${BENCH_ROUNDS} 轮取中位）：`, ...rows].join('\n'),
    );
    for (const ratio of ratios) expect(ratio).toBeGreaterThanOrEqual(4);
  }, 300_000);
});
