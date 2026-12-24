/// <reference types="node" />
/**
 * NodeSearchThreadPool：用 node:worker_threads 复刻浏览器 WorkerPool 的多核分发（基准脚本专用）。
 *
 * - 构造时 spawn `coreCount` 个线程，并各下发一份权重副本（结构化克隆，只发一次）；
 * - 暴露 ChunkDispatcher 给生产代码 WorkerPool：WorkerPool 负责切分世界块 / 汇总各块 sums，
 *   本类只负责「把一块世界交给某个线程并等回传」，因此与浏览器路径共用同一套调度逻辑；
 * - 线程间轮询分配（0,1,2,3,0,…），每块用独立 sessionId 配对响应；
 * - ready() 等待所有线程完成 init，便于压测前先热身、不把初始化计入耗时。
 */

import { Worker } from 'node:worker_threads';
import type { ChunkDispatcher, DistributedChunkResult, WorkerPoolJob } from '../../src/workers/WorkerPool';
import type { HiddenHands } from '../../src/core/ai_v2/belief';

interface PendingRequest {
  resolve(result: DistributedChunkResult): void;
  reject(error: Error): void;
}

interface WorkerReply {
  readonly type?: string;
  readonly sessionId?: number;
  readonly result?: DistributedChunkResult;
  readonly ok?: boolean;
}

export class NodeSearchThreadPool {
  private readonly workers: Worker[] = [];
  private readonly pending = new Map<number, PendingRequest>();
  private readonly readyPromise: Promise<void>;
  private nextWorker = 0;
  private nextSession = 1;

  constructor(workerScript: string, weights: ArrayBuffer, coreCount: number) {
    const count = Math.max(1, Math.trunc(coreCount));
    const readyWaiters: Promise<void>[] = [];
    for (let index = 0; index < count; index += 1) {
      const worker = new Worker(workerScript);
      worker.on('message', (data: WorkerReply) => this.onMessage(worker, data));
      worker.on('error', (error: Error) => {
        for (const [sessionId, request] of this.pending) {
          this.pending.delete(sessionId);
          request.reject(error);
        }
      });
      // 权重按结构化克隆下发（weights.slice(0) 由 postMessage 克隆，主线程保留自己的副本）
      worker.postMessage({ type: 'init', weights: weights.slice(0) });
      this.workers.push(worker);
      readyWaiters.push(this.waitReady(worker));
    }
    this.readyPromise = Promise.all(readyWaiters).then(() => undefined);
  }

  /** 等待全部工作线程完成权重 init */
  ready(): Promise<void> {
    return this.readyPromise;
  }

  /** 并发核心数 */
  get size(): number {
    return this.workers.length;
  }

  /** 生成供 WorkerPool 使用的调度器（把一块世界评估交给下一个线程） */
  dispatcher(): ChunkDispatcher {
    return (chunk, job) => this.evaluateChunk(chunk, job);
  }

  /** 终止所有线程 */
  dispose(): void {
    for (const worker of this.workers) void worker.terminate();
    this.workers.length = 0;
    for (const [sessionId, request] of this.pending) {
      this.pending.delete(sessionId);
      request.reject(new Error('NodeSearchThreadPool: 已 dispose'));
    }
  }

  private waitReady(worker: Worker): Promise<void> {
    return new Promise<void>((resolve, reject) => {
      const onMessage = (data: WorkerReply): void => {
        if (data?.type === 'ready') {
          worker.off('message', onMessage);
          worker.off('error', onError);
          if (data.ok === false) reject(new Error('nodeSearchWorker: init 失败'));
          else resolve();
        }
      };
      const onError = (error: Error): void => {
        worker.off('message', onMessage);
        reject(error);
      };
      worker.on('message', onMessage);
      worker.on('error', onError);
    });
  }

  private onMessage(worker: Worker, data: WorkerReply): void {
    if (data?.type !== 'chunkResult' || typeof data.sessionId !== 'number' || !data.result) return;
    const request = this.pending.get(data.sessionId);
    if (!request) return;
    this.pending.delete(data.sessionId);
    void worker;
    request.resolve(data.result);
  }

  private evaluateChunk(
    chunk: readonly HiddenHands[],
    job: WorkerPoolJob,
  ): Promise<DistributedChunkResult> {
    const sessionId = this.nextSession;
    this.nextSession += 1;
    const worker = this.workers[this.nextWorker % this.workers.length];
    this.nextWorker += 1;
    return new Promise<DistributedChunkResult>((resolve, reject) => {
      this.pending.set(sessionId, { resolve, reject });
      worker.postMessage({
        type: 'search',
        sessionId,
        observation: job.observation,
        rootActions: job.rootActions,
        worlds: chunk,
        params: job.params,
        options: job.options,
      });
    });
  }
}
