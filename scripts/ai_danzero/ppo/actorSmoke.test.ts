/// <reference types="node" />
/** actor 采样器 smoke：20 局自对弈（零残差头）→ PPOD 样本文件；检查确定性/结构/指标。 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DECISION_BYTES, EPISODE_FOOTER_BYTES, EPISODE_HEADER_BYTES, SAMPLE_MAGIC, loadActorAssets, runActorBatch } from './actorCore';

const OUT_DIR = resolve(process.cwd(), 'scripts/ai_danzero/out');

describe('PPO actor smoke：单局自对弈采样（TS/WASM）', () => {
  it('20 局零残差头采样：残差头走 WASM、样本文件结构/奖励/确定性', () => {
    const outA = resolve(OUT_DIR, 'actor_smoke_a.bin');
    const outB = resolve(OUT_DIR, 'actor_smoke_b.bin');
    const common = {
      seed: 20261225,
      episodes: 20,
      episodeOffset: 0,
      descriptorsPath: resolve(OUT_DIR, 'episodeDescriptors.json'),
      headPath: resolve(OUT_DIR, 'head_init.bin'),
    };
    // 默认 auto 后端应命中残差头 WASM SIMD 内核
    const assets = loadActorAssets({
      headPath: common.headPath,
      descriptorsPath: common.descriptorsPath,
    });
    expect(assets.head?.backend).toBe('wasm');
    const a = runActorBatch({ ...common, outPath: outA });
    const b = runActorBatch({ ...common, outPath: outB });
    expect(a.decisions).toBeGreaterThan(500);
    expect(a.meanDecisionsPerEpisode).toBeGreaterThan(20);
    expect(Number.isFinite(a.meanRewardNS)).toBe(true);
    expect(a.nsWinRate).toBeGreaterThanOrEqual(0);
    expect(a.nsWinRate).toBeLessThanOrEqual(1);
    // 确定性：同 seed/head/offset → 字节完全一致
    expect(readFileSync(outA).equals(readFileSync(outB))).toBe(true);
    // 文件结构
    const buf = readFileSync(outA);
    expect(buf.subarray(0, 4).toString('ascii')).toBe(SAMPLE_MAGIC);
    expect(buf.readUInt32LE(4)).toBe(1);
    let off = 8;
    let episodes = 0;
    let decisions = 0;
    while (off < buf.length) {
      const n = buf.readUInt32LE(off + 4);
      off += EPISODE_HEADER_BYTES + n * DECISION_BYTES + EPISODE_FOOTER_BYTES;
      episodes += 1;
      decisions += n;
    }
    expect(off).toBe(buf.length);
    expect(episodes).toBe(20);
    expect(decisions).toBe(a.decisions);
    console.log(
      `[actorSmoke] episodes=${a.episodes} decisions=${a.decisions} meanRewardNS=${a.meanRewardNS.toFixed(4)} nsWinRate=${(a.nsWinRate * 100).toFixed(1)}% bytes=${a.fileBytes}`,
    );
  }, 300_000);

  it('JS 回退后端 smoke（3 局）：headBackend=js 与 kernelPath=null 均可用且确定性', () => {
    const outJsA = resolve(OUT_DIR, 'actor_smoke_js_a.bin');
    const outJsB = resolve(OUT_DIR, 'actor_smoke_js_b.bin');
    const common = {
      seed: 20261225,
      episodes: 3,
      episodeOffset: 0,
      descriptorsPath: resolve(OUT_DIR, 'episodeDescriptors.json'),
      headPath: resolve(OUT_DIR, 'head_init.bin'),
    };
    const a = runActorBatch({ ...common, outPath: outJsA, headBackend: 'js' });
    const b = runActorBatch({ ...common, outPath: outJsB, headBackend: 'js' });
    expect(a.decisions).toBeGreaterThan(50);
    expect(readFileSync(outJsA).equals(readFileSync(outJsB))).toBe(true);
    // kernelPath=null 的 auto 也回退 JS，且应产生与显式 js 一致的样本
    const c = runActorBatch({ ...common, outPath: resolve(OUT_DIR, 'actor_smoke_fallback.bin'), headKernelPath: null });
    expect(readFileSync(outJsA).equals(readFileSync(resolve(OUT_DIR, 'actor_smoke_fallback.bin')))).toBe(true);
    expect(c.decisions).toBe(a.decisions);
    console.log(`[actorSmoke] js fallback episodes=3 decisions=${a.decisions}`);
  }, 300_000);
});
