/// <reference types="node" />
/**
 * TS 残差头运行时与 Python 实现逐值对齐校验（benchmark 配置下运行）。
 * 需要先由 Python 生成 out/head_test.bin 与 out/head_fixtures.json（见 ppo/head_io.py）。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ResidualHeadRuntime, logprob2, softmax2 } from './headRuntime';

const OUT_DIR = resolve(process.cwd(), 'scripts/ai_danzero/out');

describe('ResidualHeadRuntime（TS）≡ PyTorch 前向', () => {
  it('随机权重头 + 随机输入：logits 与 Python 参考逐值一致', () => {
    const head = ResidualHeadRuntime.fromFile(resolve(OUT_DIR, 'head_test.bin'));
    const fixtures = JSON.parse(
      readFileSync(resolve(OUT_DIR, 'head_fixtures.json'), 'utf8'),
    ) as Array<{ state: number[]; a1: number[]; a2: number[]; q1: number; q2: number; logits: number[] }>;
    expect(fixtures.length).toBeGreaterThan(3);
    let maxDiff = 0;
    for (const fx of fixtures) {
      const logits = head.forward(fx.state, fx.a1, fx.a2, fx.q1, fx.q2);
      maxDiff = Math.max(maxDiff, Math.abs(logits[0] - fx.logits[0]), Math.abs(logits[1] - fx.logits[1]));
      const probs = softmax2(logits);
      expect(probs[0] + probs[1]).toBeCloseTo(1, 10);
      expect(logprob2(logits, 0)).toBeCloseTo(Math.log(probs[0]), 10);
      expect(logprob2(logits, 1)).toBeCloseTo(Math.log(probs[1]), 10);
    }
    console.log(`[headRuntime] fixtures=${fixtures.length} max|Δlogits|=${maxDiff}`);
    expect(maxDiff).toBeLessThan(1e-4);
  });
});
