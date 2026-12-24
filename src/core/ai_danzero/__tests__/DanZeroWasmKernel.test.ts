/// <reference types="node" />
/**
 * Phase 6 — WASM SIMD 内核单测（进常规 `npm test`，保持快速）：
 * - 维度常量与 DanZeroModel 导出常量互相守卫；
 * - 实例化 / 黄金样本一致（< 1e-4）/ 批量 vs 单条一致；
 * - 默认 js 后端 + wasm 不可用/无效时自动回退 js；
 * - 维度与权重字节错误信息与 JS 路径一致；批量容量自动扩容；
 * - 轻量速度门槛（batch=10，wasm ≥ 4× js，中位）。
 *
 * 完整验收（≥1 万 fixture、batch=1/10/27 速度表）见 scripts/ai_danzero/wasmBenchmark.test.ts。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../../Deck';
import {
  DANZERO_ACTION_DIM,
  DANZERO_INPUT_DIM,
  DANZERO_STATE_DIM,
  DANZERO_TOTAL_BYTES,
  DANZERO_TOTAL_FLOATS,
  DanZeroModel,
} from '../DanZeroModel';
import {
  DanZeroWasmKernel,
  KERNEL_ACTION_DIM,
  KERNEL_INPUT_DIM,
  KERNEL_STATE_DIM,
  KERNEL_TOTAL_BYTES,
  KERNEL_TOTAL_FLOATS,
} from '../wasm/kernel';
import goldenRaw from '../danzero_golden_samples.json?raw';

interface GoldenFile {
  readonly samples: readonly {
    readonly id: number;
    readonly input: readonly number[];
    readonly q: number;
  }[];
}

const GOLDEN = JSON.parse(goldenRaw) as GoldenFile;
const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS = readFileSync(WEIGHTS_PATH);
const KERNEL_BYTES = readFileSync(KERNEL_PATH);

function makeKernel(): DanZeroWasmKernel {
  return DanZeroWasmKernel.instantiate(KERNEL_BYTES, WEIGHTS);
}

function makeModels(): { js: DanZeroModel; wasm: DanZeroModel; kernel: DanZeroWasmKernel } {
  const kernel = makeKernel();
  const js = new DanZeroModel(WEIGHTS);
  const wasm = new DanZeroModel(WEIGHTS, { backend: 'wasm', wasmKernel: kernel });
  return { js, wasm, kernel };
}

function randomBatch(seed: number, stateCount: number, actionsPerState: number): {
  states: Float32Array[];
  actions: Float32Array[][];
} {
  const rng = mulberry32(seed);
  const states: Float32Array[] = [];
  const actions: Float32Array[][] = [];
  for (let s = 0; s < stateCount; s += 1) {
    const state = new Float32Array(DANZERO_STATE_DIM);
    for (let i = 0; i < state.length; i += 1) {
      const r = rng();
      state[i] = r < 0.7 ? 0 : r < 0.85 ? 1 : r < 0.95 ? -1 : Math.floor(rng() * 4);
    }
    states.push(state);
    const list: Float32Array[] = [];
    for (let a = 0; a < actionsPerState; a += 1) {
      const action = new Float32Array(DANZERO_ACTION_DIM);
      if (rng() < 0.15) {
        action.fill(-1);
      } else {
        const slot = Math.floor(rng() * DANZERO_ACTION_DIM);
        action[slot] = 1 + Math.floor(rng() * 3);
      }
      list.push(action);
    }
    actions.push(list);
  }
  return { states, actions };
}

describe('DanZeroWasmKernel — 常量 / 黄金样本 / 一致性', () => {
  it('内核维度常量与 DanZeroModel 导出一致（防 ABI 漂移）', () => {
    expect(KERNEL_INPUT_DIM).toBe(DANZERO_INPUT_DIM);
    expect(KERNEL_STATE_DIM).toBe(DANZERO_STATE_DIM);
    expect(KERNEL_ACTION_DIM).toBe(DANZERO_ACTION_DIM);
    expect(KERNEL_TOTAL_FLOATS).toBe(DANZERO_TOTAL_FLOATS);
    expect(KERNEL_TOTAL_BYTES).toBe(DANZERO_TOTAL_BYTES);
  });

  it('wasm 后端黄金样本：与 JS 及 Python 参考值差异 < 1e-4', () => {
    const { js, wasm } = makeModels();
    expect(wasm.backend).toBe('wasm');
    for (const sample of GOLDEN.samples) {
      const input = Float32Array.from(sample.input);
      const qWasm = wasm.predict(input);
      const qJs = js.predict(input);
      expect(Math.abs(qWasm - qJs), `样本 ${sample.id} wasm vs js`).toBeLessThan(1e-4);
      expect(Math.abs(qWasm - Math.fround(sample.q)), `样本 ${sample.id} 黄金`).toBeLessThan(1e-4);
    }
  });

  it('批量 vs 单条：wasm predictBatch([action]) 与 wasm predict 一致（< 1e-5）；小规模 fixture 与 JS 一致（< 1e-4）', () => {
    const { js, wasm } = makeModels();
    const { states, actions } = randomBatch(20261224, 20, 10);
    let maxBatchVsSingle = 0;
    let maxJsDiff = 0;
    for (let s = 0; s < states.length; s += 1) {
      const state = states[s];
      const batchedWasm = wasm.predictBatchWithSharedState(state, actions[s]);
      const batchedJs = js.predictBatchWithSharedState(state, actions[s]);
      for (let a = 0; a < actions[s].length; a += 1) {
        const diff = Math.abs(batchedWasm[a] - batchedJs[a]);
        maxJsDiff = Math.max(maxJsDiff, diff);
        expect(diff).toBeLessThan(1e-4);
      }
      const full = new Float32Array(DANZERO_INPUT_DIM);
      full.set(state, 0);
      full.set(actions[s][0], DANZERO_STATE_DIM);
      maxBatchVsSingle = Math.max(maxBatchVsSingle, Math.abs(batchedWasm[0] - wasm.predict(full)));
      expect(Math.abs(batchedWasm[0] - wasm.predict(full))).toBeLessThan(1e-5);
    }
    expect(maxJsDiff).toBeLessThan(1e-4);
    expect(maxBatchVsSingle).toBeLessThan(1e-5);
  });

  it('批量容量：超过初始 64 个候选动作时自动扩容且结果仍与 JS 一致', () => {
    const { js, wasm, kernel } = makeModels();
    expect(kernel.batchCapacity).toBeGreaterThanOrEqual(64);
    const { states, actions } = randomBatch(4242, 1, 70);
    const qWasm = wasm.predictBatchWithSharedState(states[0], actions[0]);
    const qJs = js.predictBatchWithSharedState(states[0], actions[0]);
    expect(qWasm).toHaveLength(70);
    expect(kernel.batchCapacity).toBeGreaterThanOrEqual(70);
    for (let i = 0; i < qWasm.length; i += 1) expect(Math.abs(qWasm[i] - qJs[i])).toBeLessThan(1e-4);
  });
});

describe('DanZeroModel 后端切换 / 回退 / 错误处理', () => {
  it('默认 js；backend=wasm 缺内核或无效内核时自动回退 js；attachWasmKernel 可来回切换', () => {
    const js = new DanZeroModel(WEIGHTS);
    expect(js.backend).toBe('js');

    // backend=wasm 但未提供内核 → 回退 js
    const noKernel = new DanZeroModel(WEIGHTS, { backend: 'wasm' });
    expect(noKernel.backend).toBe('js');

    // 无效内核对象（缺 predict/predictBatch 方法）→ 回退 js
    const bogus = new DanZeroModel(WEIGHTS, {
      backend: 'wasm',
      wasmKernel: {} as unknown as DanZeroWasmKernel,
    });
    expect(bogus.backend).toBe('js');

    // 正常挂载 → wasm，结果与 js 一致；卸载 → js
    const kernel = makeKernel();
    const switched = new DanZeroModel(WEIGHTS);
    expect(switched.attachWasmKernel(kernel)).toBe('wasm');
    expect(switched.backend).toBe('wasm');
    const input = Float32Array.from(GOLDEN.samples[2].input);
    expect(Math.abs(switched.predict(input) - js.predict(input))).toBeLessThan(1e-4);
    expect(switched.attachWasmKernel(null)).toBe('js');
    expect(switched.backend).toBe('js');
    expect(switched.predict(input)).toBe(js.predict(input));
  });

  it('内核/权重异常：损坏 wasm 抛错、权重字节数不符抛错、tryInstantiate 返回 null', () => {
    expect(() => DanZeroWasmKernel.instantiate(new Uint8Array([0, 1, 2, 3]), WEIGHTS)).toThrow();
    expect(DanZeroWasmKernel.tryInstantiate(new Uint8Array([0, 1, 2, 3]), WEIGHTS)).toBeNull();
    expect(() => DanZeroWasmKernel.instantiate(KERNEL_BYTES, new Uint8Array(DANZERO_TOTAL_BYTES - 4))).toThrow(
      /权重字节数必须为 5367812/,
    );
    expect(DanZeroWasmKernel.tryInstantiate(KERNEL_BYTES, new Uint8Array(16))).toBeNull();
  });

  it('wasm 后端维度校验与 JS 路径错误信息一致；空候选返回空数组', () => {
    const { wasm } = makeModels();
    expect(() => wasm.predict(new Float32Array(DANZERO_INPUT_DIM - 1))).toThrow(/输入特征维度必须为 567/);
    const state = new Float32Array(DANZERO_STATE_DIM);
    expect(() => wasm.predictBatchWithSharedState(new Float32Array(DANZERO_STATE_DIM - 1), [])).toThrow(
      /状态特征维度必须为 513/,
    );
    expect(() =>
      wasm.predictBatchWithSharedState(state, [new Float32Array(DANZERO_ACTION_DIM - 1)]),
    ).toThrow(/第 0 个候选动作维度必须为 54/);
    expect(wasm.predictBatchWithSharedState(state, [])).toHaveLength(0);
  });

  it('instantiateAsync：BufferSource 与 Response 两种来源均可实例化并推理', async () => {
    const fromBytes = await DanZeroWasmKernel.instantiateAsync(KERNEL_BYTES, WEIGHTS);
    const fromResponses = await DanZeroWasmKernel.instantiateAsync(
      new Response(new Uint8Array(KERNEL_BYTES)),
      new Response(new Uint8Array(WEIGHTS)),
    );
    const input = Float32Array.from(GOLDEN.samples[3].input);
    const expected = Math.fround(GOLDEN.samples[3].q);
    expect(Math.abs(fromBytes.predict(input) - expected)).toBeLessThan(1e-4);
    expect(Math.abs(fromResponses.predict(input) - expected)).toBeLessThan(1e-4);
  });
});

describe('DanZeroWasmKernel — 轻量速度门槛', () => {
  it('predictBatch(batch=10)：wasm ≥ 4× js（5 轮中位）', () => {
    const { js, wasm } = makeModels();
    const { states, actions } = randomBatch(99, 1, 10);
    const state = states[0];
    const list = actions[0];
    const iterations = 10;
    const rounds = 5;
    const timeOf = (fn: () => Float32Array): number => {
      const started = performance.now();
      for (let i = 0; i < iterations; i += 1) fn();
      return performance.now() - started;
    };
    js.predictBatchWithSharedState(state, list);
    wasm.predictBatchWithSharedState(state, list);
    const jsRuns: number[] = [];
    const wasmRuns: number[] = [];
    for (let r = 0; r < rounds; r += 1) {
      jsRuns.push(timeOf(() => js.predictBatchWithSharedState(state, list)));
      wasmRuns.push(timeOf(() => wasm.predictBatchWithSharedState(state, list)));
    }
    jsRuns.sort((a, b) => a - b);
    wasmRuns.sort((a, b) => a - b);
    const ratio = jsRuns[2] / wasmRuns[2];
    expect(ratio).toBeGreaterThanOrEqual(4);
  });
});
