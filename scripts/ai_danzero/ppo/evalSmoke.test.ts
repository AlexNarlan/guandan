/// <reference types="node" />
/** eval CLI 打包 + 零残差自检（head_init 与基座贪心动作完全一致 → divergence 应为 0）。 */
import { execFileSync } from 'node:child_process';
import { copyFileSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { bundleNodeEntry } from '../bundleNodeWorker';

const OUT_DIR = resolve(process.cwd(), 'scripts/ai_danzero/out');

describe('eval head vs base（零残差自检 + 打包）', () => {
  it('eval.mjs：head_init 贪心评估 8 对（16 局）→ divergence=0', async () => {
    const script = await bundleNodeEntry('ppo/evalCli.ts', 'eval.mjs');
    copyFileSync(script, resolve(OUT_DIR, 'eval.mjs'));
    const outPath = resolve(OUT_DIR, 'eval_smoke.json');
    execFileSync(
      process.execPath,
      [
        script,
        '--head', resolve(OUT_DIR, 'head_init.bin'),
        '--descriptors', resolve(OUT_DIR, 'episodeDescriptors.json'),
        '--pairs', '8',
        '--seed', '777',
        '--out', outPath,
      ],
      { cwd: process.cwd(), stdio: 'pipe', timeout: 180_000 },
    );
    const summary = JSON.parse(readFileSync(outPath, 'utf8'));
    expect(summary.pairs).toBe(8);
    expect(summary.games).toBe(16);
    expect(summary.headChoices).toBeGreaterThan(100);
    expect(summary.headDivergenceRate).toBe(0); // 零残差头 ≡ 基座 argmax
    expect(Number.isFinite(summary.meanEquityDelta)).toBe(true);
    console.log(
      `[evalSmoke] meanΔ=${summary.meanEquityDelta.toFixed(4)} CI[${summary.ciLow.toFixed(4)},${summary.ciHigh.toFixed(4)}] choices=${summary.headChoices} elapsed=${(summary.elapsedMs / 1000).toFixed(1)}s`,
    );
  }, 300_000);
});
