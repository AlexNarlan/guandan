/// <reference types="node" />
/**
 * 把 nodeSearchWorker.ts 打成单文件 ESM（rolldown，项目已是 Vite 8 / rolldown 依赖）。
 *
 * 原因：worker_threads 无法直接执行仓库里的 TS（Node 原生 TS 需显式扩展名，而仓库源码为
 * 无扩展名相对导入 + Vite 解析规则）。打包后 Worker 只需一个 .mjs 文件即可独立运行，
 * 计算逻辑仍是同一份 evaluateSearchChunk，没有任何复制品。
 */

import { mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build as rolldownBuild } from 'rolldown';

/** 把 scripts/ai_danzero 下的某个 TS worker 入口打成单文件 ESM，返回其绝对路径（输出到系统临时目录） */
export async function bundleNodeEntry(entryFile: string, outFile: string): Promise<string> {
  const here = dirname(fileURLToPath(import.meta.url));
  const outDir = join(tmpdir(), 'gdv3-danzero-node-worker');
  mkdirSync(outDir, { recursive: true });
  const outPath = join(outDir, outFile);
  await rolldownBuild({
    input: join(here, entryFile),
    platform: 'node',
    output: {
      file: outPath,
      format: 'esm',
    },
  });
  return outPath;
}

/** 产出树搜索 worker 单文件（约 1~2MB）并返回其绝对路径；输出目录固定在系统临时目录 */
export async function bundleNodeSearchWorker(): Promise<string> {
  return bundleNodeEntry('nodeSearchWorker.ts', 'searchWorker.mjs');
}
