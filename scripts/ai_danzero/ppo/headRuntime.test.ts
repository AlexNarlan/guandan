/// <reference types="node" />
/**
 * 残差头运行时与 PyTorch 参考逐值对齐（benchmark 配置下运行）：
 * - WASM SIMD 内核（默认后端）与 JS f64 回退都与 out/head_fixtures.json 对齐；
 * - 内核缺失/损坏 → auto 自动回退 JS；显式 backend='wasm' 则抛错；
 * - 零残差头（head_init.bin）→ 残差严格为 0（logits = Q/τ）。
 * 需要先由 Python 生成 out/head_test.bin / head_init.bin / head_fixtures.json（见 ppo/head_io.py）。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ResidualHeadRuntime, logprob2, softmax2 } from './headRuntime';

const OUT_DIR = resolve(process.cwd(), 'scripts/ai_danzero/out');
const HEAD_TEST = resolve(OUT_DIR, 'head_test.bin');
const HEAD_INIT = resolve(OUT_DIR, 'head_init.bin');
const FIXTURES_PATH = resolve(OUT_DIR, 'head_fixtures.json');

interface Fixture {
  state: number[];
  a1: number[];
  a2: number[];
  q1: number;
  q2: number;
  logits: number[];
}

function loadFixtures(): Fixture[] {
  return JSON.parse(readFileSync(FIXTURES_PATH, 'utf8')) as Fixture[];
}

function maxAbsDiff(a: readonly [number, number], b: readonly [number, number]): number {
  return Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
}

describe('ResidualHeadRuntime（WASM SIMD / JS）≡ PyTorch 前向', () => {
  it('WASM 内核（默认）+ JS 回退：logits 与 Python 参考逐值一致，且 softmax/logprob 自洽', () => {
    const fixtures = loadFixtures();
    expect(fixtures.length).toBeGreaterThan(3);

    const headWasm = ResidualHeadRuntime.fromFile(HEAD_TEST, { backend: 'wasm' });
    expect(headWasm.backend).toBe('wasm');
    const headAuto = ResidualHeadRuntime.fromFile(HEAD_TEST);
    expect(headAuto.backend).toBe('wasm');
    const headJs = ResidualHeadRuntime.fromFile(HEAD_TEST, { backend: 'js' });
    expect(headJs.backend).toBe('js');

    let maxDiffWasm = 0;
    let maxDiffJs = 0;
    let maxDiffWasmVsJs = 0;
    for (const fx of fixtures) {
      const wasmLogits = headWasm.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      const autoLogits = headAuto.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      const jsLogits = headJs.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      const ref: [number, number] = [fx.logits[0], fx.logits[1]];
      maxDiffWasm = Math.max(maxDiffWasm, maxAbsDiff(wasmLogits, ref));
      maxDiffJs = Math.max(maxDiffJs, maxAbsDiff(jsLogits, ref));
      maxDiffWasmVsJs = Math.max(
        maxDiffWasmVsJs,
        maxAbsDiff(wasmLogits, jsLogits),
        maxAbsDiff(autoLogits, jsLogits),
      );

      for (const logits of [wasmLogits, jsLogits]) {
        const probs = softmax2(logits);
        expect(probs[0] + probs[1]).toBeCloseTo(1, 10);
        expect(logprob2(logits, 0)).toBeCloseTo(Math.log(probs[0]), 10);
        expect(logprob2(logits, 1)).toBeCloseTo(Math.log(probs[1]), 10);
      }
    }
    console.log(
      `[headRuntime] fixtures=${fixtures.length} wasmMax|Δ|=${maxDiffWasm} jsMax|Δ|=${maxDiffJs} wasmVsJs=${maxDiffWasmVsJs}`,
    );
    // 验收：WASM 与 PyTorch fixtures 逐值误差 < 1e-5；JS 历史误差 < 1e-5；两者互差 < 1e-5
    expect(maxDiffWasm).toBeLessThan(1e-5);
    expect(maxDiffJs).toBeLessThan(1e-5);
    expect(maxDiffWasmVsJs).toBeLessThan(1e-5);
  });

  it('零残差头 head_init.bin：残差 f≡0（logits = Q/τ），WASM 与 JS 一致', () => {
    const fixtures = loadFixtures().slice(0, 3);
    const headWasm = ResidualHeadRuntime.fromFile(HEAD_INIT, { backend: 'wasm' });
    const headJs = ResidualHeadRuntime.fromFile(HEAD_INIT, { backend: 'js' });
    expect(headWasm.backend).toBe('wasm');
    for (const fx of fixtures) {
      const wasmLogits = headWasm.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      const jsLogits = headJs.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      expect(wasmLogits[0]).toBeCloseTo(fx.q1 / 0.1, 5);
      expect(wasmLogits[1]).toBeCloseTo(fx.q2 / 0.1, 5);
      expect(jsLogits[0]).toBeCloseTo(fx.q1 / 0.1, 6);
      expect(jsLogits[1]).toBeCloseTo(fx.q2 / 0.1, 6);
      expect(maxAbsDiff(wasmLogits, jsLogits)).toBeLessThan(1e-5);
    }
  });

  it('内核缺失/损坏：auto 回退 JS（结果与 JS 一致），显式 wasm 抛错', () => {
    const fixtures = loadFixtures().slice(0, 2);
    const missing = resolve('/tmp/gdv3-head-kernel-does-not-exist.wasm');
    const fallback = ResidualHeadRuntime.fromFile(HEAD_TEST, { kernelPath: missing });
    expect(fallback.backend).toBe('js');
    const noKernel = new ResidualHeadRuntime(readFileSync(HEAD_TEST), { kernelPath: null });
    expect(noKernel.backend).toBe('js');
    const corrupted = new ResidualHeadRuntime(readFileSync(HEAD_TEST), {
      kernelBytes: new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]),
    });
    expect(corrupted.backend).toBe('js');
    const js = ResidualHeadRuntime.fromFile(HEAD_TEST, { backend: 'js' });
    for (const fx of fixtures) {
      const ref = js.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      expect(
        maxAbsDiff(fallback.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2), ref),
      ).toBe(0);
      expect(maxAbsDiff(noKernel.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2), ref)).toBe(0);
      expect(maxAbsDiff(corrupted.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2), ref)).toBe(0);
    }
    expect(() =>
      ResidualHeadRuntime.fromFile(HEAD_TEST, { backend: 'wasm', kernelPath: missing }),
    ).toThrow();
    expect(() =>
      new ResidualHeadRuntime(readFileSync(HEAD_TEST), {
        backend: 'wasm',
        kernelBytes: new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]),
      }),
    ).toThrow();
  });
});

