/// <reference types="node" />
/**
 * Phase 5.5 rollout 门的多核执行器（node:worker_threads）。
 * 按「副」把任务分给 N 个 worker（各副独立 → 并行与串行结果一致，仅改变墙钟）；
 * workerCount <= 1 时直接在主线程串行执行。
 */

import { Worker } from 'node:worker_threads';
import { bundleNodeEntry } from './bundleNodeWorker';
import { loadDuelAssets } from './duelCore';
import { runRolloutGateDeals } from './rolloutGate';
import type { RolloutGateConfig, RolloutGateSample } from './rolloutGate';

interface GateTaskMessage {
  readonly indices: readonly number[];
  readonly config: RolloutGateConfig;
}

interface GateReplyMessage {
  readonly samples: readonly RolloutGateSample[];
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
export function runRolloutGateSerial(config: RolloutGateConfig): RolloutGateSample[] {
  const assets = loadDuelAssets();
  const all = Array.from({ length: config.dealCount }, (_, index) => index);
  return runRolloutGateDeals(all, config, assets);
}

/** 多核并行执行：N 个 worker 各跑一部分副，主线程合并并按 (dealIndex, recordIndex) 排序 */
export async function runRolloutGateParallel(
  config: RolloutGateConfig,
  workerCount: number,
): Promise<RolloutGateSample[]> {
  const count = Math.max(1, Math.trunc(workerCount));
  if (count <= 1) return runRolloutGateSerial(config);
  const script = await bundleNodeEntry('nodeRolloutGateWorker.ts', 'rolloutGateWorker.mjs');
  const allIndices = Array.from({ length: config.dealCount }, (_, index) => index);
  const chunks = chunkIndices(allIndices, count);
  const workers: Worker[] = [];
  try {
    const replies = await Promise.all(
      chunks.map(
        (indices) =>
          new Promise<readonly RolloutGateSample[]>((resolve, reject) => {
            const worker = new Worker(script);
            workers.push(worker);
            worker.once('message', (reply: GateReplyMessage) => resolve(reply.samples));
            worker.once('error', (error: Error) => reject(error));
            const task: GateTaskMessage = { indices, config };
            worker.postMessage(task);
          }),
      ),
    );
    const samples = replies.flat().slice();
    samples.sort((a, b) => a.dealIndex - b.dealIndex || a.recordIndex - b.recordIndex);
    return samples;
  } finally {
    for (const worker of workers) void worker.terminate();
  }
}
