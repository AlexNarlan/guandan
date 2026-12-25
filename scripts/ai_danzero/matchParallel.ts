/// <reference types="node" />
/**
 * 整场（过 A）对战的多核执行器（node:worker_threads）。
 *
 * - 任务单元 = (pairIndex, seatMode)：每个 pairIndex 两场（新大师坐南北 / 东西），两场独立可并行；
 * - workerCount <= 1 时主线程串行（不走打包）；
 * - 各场之间无共享状态 → 并行与串行结果完全一致（主线程按 pairIndex/seatMode 排序）；
 * - 若 config.recordGames=true，逐局 record 随 outcome 回传主线程（可能较大，由调用方决定是否落盘）。
 */

import { Worker } from 'node:worker_threads';
import { bundleNodeEntry } from './bundleNodeWorker';
import { loadDuelAssets } from './duelCore';
import { runWholeMatch } from './matchCore';
import type { WholeMatchConfig, WholeMatchOutcome } from './matchCore';

export interface WholeMatchTask {
  readonly pairIndex: number;
  readonly seatMode: 0 | 1;
}

interface MatchTaskMessage {
  readonly tasks: readonly WholeMatchTask[];
  readonly config: WholeMatchConfig;
}

interface MatchReplyMessage {
  readonly outcomes: readonly WholeMatchOutcome[];
}

export function wholeMatchTasks(config: WholeMatchConfig): WholeMatchTask[] {
  const tasks: WholeMatchTask[] = [];
  for (let pairIndex = 0; pairIndex < config.pairs; pairIndex += 1) {
    tasks.push({ pairIndex, seatMode: 0 });
    tasks.push({ pairIndex, seatMode: 1 });
  }
  return tasks;
}

function chunkTasks(tasks: readonly WholeMatchTask[], parts: number): WholeMatchTask[][] {
  const count = Math.max(1, Math.min(parts, tasks.length));
  const base = Math.floor(tasks.length / count);
  const remainder = tasks.length % count;
  const chunks: WholeMatchTask[][] = [];
  let cursor = 0;
  for (let i = 0; i < count; i += 1) {
    const size = base + (i < remainder ? 1 : 0);
    chunks.push(tasks.slice(cursor, cursor + size));
    cursor += size;
  }
  return chunks;
}

/** 串行执行（主线程，无 worker） */
export function runWholeMatchesSerial(config: WholeMatchConfig): WholeMatchOutcome[] {
  const assets = loadDuelAssets();
  return wholeMatchTasks(config).map((task) =>
    runWholeMatch(task.pairIndex, task.seatMode, config, assets),
  );
}

/** 多核并行执行：N 个 worker 各自跑一部分场次，主线程合并排序 */
export async function runWholeMatchesParallel(
  config: WholeMatchConfig,
  workerCount: number,
): Promise<WholeMatchOutcome[]> {
  const count = Math.max(1, Math.trunc(workerCount));
  if (count <= 1) return runWholeMatchesSerial(config);
  const script = await bundleNodeEntry('nodeMatchWorker.ts', 'matchWorker.mjs');
  const chunks = chunkTasks(wholeMatchTasks(config), count);
  const workers: Worker[] = [];
  try {
    const replies = await Promise.all(
      chunks.map(
        (tasks) =>
          new Promise<readonly WholeMatchOutcome[]>((resolve, reject) => {
            const worker = new Worker(script);
            workers.push(worker);
            worker.once('message', (reply: MatchReplyMessage) => resolve(reply.outcomes));
            worker.once('error', (error: Error) => reject(error));
            const message: MatchTaskMessage = { tasks, config };
            worker.postMessage(message);
          }),
      ),
    );
    const outcomes = replies.flat().slice();
    outcomes.sort((a, b) => a.pairIndex - b.pairIndex || a.seatMode - b.seatMode);
    return outcomes;
  } finally {
    for (const worker of workers) void worker.terminate();
  }
}
