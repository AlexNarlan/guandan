/// <reference types="node" />
/**
 * actor CLI 打包与独立进程运行 smoke（rolldown 单文件 mjs；供 Python 协调器 spawn）。
 * 也用更新后的 head（head_v1.bin 若存在）跑 2 局，验证「actor→learner→导出新头→actor」闭环。
 */
import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { bundleNodeEntry } from '../bundleNodeWorker';

const OUT_DIR = resolve(process.cwd(), 'scripts/ai_danzero/out');

describe('actor CLI bundle & run', () => {
  it('rolldown 打包 actor.mjs → node 独立运行 4 局（初始头）', async () => {
    const script = await bundleNodeEntry('ppo/actorCli.ts', 'actor.mjs');
    copyFileSync(script, resolve(OUT_DIR, 'actor.mjs')); // 供 ppo_loop.py 使用（out/ 已 gitignore）
    const outPath = resolve(OUT_DIR, 'bundle_smoke.bin');
    const summaryPath = resolve(OUT_DIR, 'bundle_smoke.json');
    execFileSync(
      process.execPath,
      [
        script,
        '--seed', '77',
        '--episodes', '4',
        '--episode-offset', '0',
        '--head', resolve(OUT_DIR, 'head_init.bin'),
        '--descriptors', resolve(OUT_DIR, 'episodeDescriptors.json'),
        '--out', outPath,
        '--summary', summaryPath,
      ],
      { cwd: process.cwd(), stdio: 'pipe', timeout: 120_000 },
    );
    const summary = JSON.parse(readFileSync(summaryPath, 'utf8'));
    expect(summary.episodes).toBe(4);
    expect(summary.decisions).toBeGreaterThan(50);
    expect(existsSync(outPath)).toBe(true);
    console.log(`[actorBundle] decisions=${summary.decisions} meanRewardNS=${summary.meanRewardNS.toFixed(4)}`);
  }, 300_000);

  it('用 learner 更新后的 head_v1.bin 再跑 2 局（若存在）', async () => {
    const headV1 = resolve(OUT_DIR, 'head_v1.bin');
    if (!existsSync(headV1)) {
      console.log('[actorBundle] head_v1.bin 不存在，跳过（先跑 train_ppo smoke）');
      return;
    }
    // 直接复用同目录的 bundle（上一用例已生成）
    const outPath = resolve(OUT_DIR, 'bundle_smoke_v1.bin');
    const summaryPath = resolve(OUT_DIR, 'bundle_smoke_v1.json');
    const actorScript = await bundleNodeEntry('ppo/actorCli.ts', 'actor.mjs');
    copyFileSync(actorScript, resolve(OUT_DIR, 'actor.mjs'));
    execFileSync(
      process.execPath,
      [
        actorScript,
        '--seed', '77',
        '--episodes', '2',
        '--episode-offset', '100',
        '--head', headV1,
        '--descriptors', resolve(OUT_DIR, 'episodeDescriptors.json'),
        '--out', outPath,
        '--summary', summaryPath,
      ],
      { cwd: process.cwd(), stdio: 'pipe', timeout: 120_000 },
    );
    const summary = JSON.parse(readFileSync(summaryPath, 'utf8'));
    expect(summary.episodes).toBe(2);
    expect(summary.decisions).toBeGreaterThan(10);
    console.log(`[actorBundle] v1 head: decisions=${summary.decisions} meanRewardNS=${summary.meanRewardNS.toFixed(4)}`);
  }, 300_000);
});
