/// <reference types="node" />
/**
 * 百局复式对决的多核执行器（node:worker_threads）。
 *
 * 设计：把「副（两局）」作为独立任务分发给 N 个 worker 线程并行运行（每线程单线程跑决策引擎），
 * 主线程汇总各线程回传的单局结果并按 (dealIndex, roundIndex) 排序 → **与串行逐局结果完全一致**，
 * 只改变墙钟时间，不改变任何决策（各局之间没有共享状态；同牌对调的公平性不受影响）。
 *
 * workerCount <= 1 时直接在主线程串行执行（不做打包，便于调试）。
 */

import { Worker } from 'node:worker_threads';
import { bundleNodeEntry } from './bundleNodeWorker';
import { duelDeals, loadDuelAssets, runDuelDeal } from './duelCore';
import type { DuelConfig, GameOutcome } from './duelCore';

interface DuelTaskMessage {
  readonly indices: readonly number[];
  readonly config: DuelConfig;
}

interface DuelReplyMessage {
  readonly outcomes: readonly GameOutcome[];
}

function chunkIndices(indices: readonly number[], parts: number): number[][] {
  const count = Math.max(1, Math.min(parts, indices.length));
  const base = Math.floor(indices.length / count);
  const remainder = indices.length % count;
  const chunks: number[][] = [];
  let cursor = 0;
  for (let i = 0; i < count; i += 1) {
    const size = base + (i < remainder ? 1 : 0);
    chunks.push(indices.slice(cursor, cursor + size));
    cursor += size;
  }
  return chunks;
}

/** 串行执行（主线程，无 worker） */
export function runDuelSerial(config: DuelConfig): GameOutcome[] {
  const assets = loadDuelAssets();
  const deals = duelDeals(config);
  const outcomes: GameOutcome[] = [];
  for (let i = 0; i < deals.length; i += 1) {
    outcomes.push(...runDuelDeal(deals[i], i, config, assets));
  }
  return outcomes;
}

/** 多核并行执行：N 个 worker 线程各自跑一部分副数，主线程合并并排序 */
export async function runDuelParallel(
  config: DuelConfig,
  workerCount: number,
): Promise<GameOutcome[]> {
  const count = Math.max(1, Math.trunc(workerCount));
  if (count <= 1) return runDuelSerial(config);
  const script = await bundleNodeEntry('nodeDuelWorker.ts', 'duelWorker.mjs');
  const allIndices = Array.from({ length: config.dealCount }, (_, index) => index);
  const chunks = chunkIndices(allIndices, count);
  const workers: Worker[] = [];
  try {
    const replies = await Promise.all(
      chunks.map(
        (indices) =>
          new Promise<readonly GameOutcome[]>((resolve, reject) => {
            const worker = new Worker(script);
            workers.push(worker);
            worker.once('message', (reply: DuelReplyMessage) => resolve(reply.outcomes));
            worker.once('error', (error: Error) => reject(error));
            const task: DuelTaskMessage = { indices, config };
            worker.postMessage(task);
          }),
      ),
    );
    const outcomes = replies.flat().slice();
    outcomes.sort((a, b) => a.dealIndex - b.dealIndex || a.roundIndex - b.roundIndex);
    return outcomes;
  } finally {
    for (const worker of workers) void worker.terminate();
  }
}
