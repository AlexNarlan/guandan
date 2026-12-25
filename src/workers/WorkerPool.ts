/**
 * WorkerPool：DanZero 树搜索的多核并行调度。
 *
 * 职责：
 * - 把 PIMC 采样的 K 组独立世界均匀分发到多个后台 Worker 并行计算，主线程汇总累加动作得分；
 * - 权重 ArrayBuffer 由主线程在启动时分发给各 Worker（结构化克隆，只发一次，绝不重复网络请求）；
 * - 支持并发核心数切换：1 核（单线程主线程）/ 2 核 / 4 核；
 * - 环境不支持 Worker 时自动降级回主线程异步执行，保证页面永不假死；
 * - 调度器可注入（ChunkDispatcher）：单测用伪调度替换 Worker 边界，校验切分/汇总一致性。
 *
 * 一致性保证：每个 Worker（或主线程降级）都调用同一个 evaluateSearchChunk 处理一个世界子块，
 * 主线程把各块的 Sums/Counts 累加，未触发预算截断时其结果与「单线程跑全部 K 个世界」逐位一致；
 * 注意 nodeBudget / budgetMs 按块独立计量，触发截断后多核会投入更多搜索量（不再逐位一致）。
 */

import { DanZeroModel } from '../core/ai_danzero/DanZeroModel';
import {
  emptyQStats,
  evaluateSearchChunk,
  mergeQStats,
} from '../core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroSearchOptions,
  DanZeroSearchParameters,
  QStats,
} from '../core/ai_danzero/DanZeroSearchEngine';
import type { Combo, Observation } from '../core/ai_v2/types';
import type { HiddenHands } from '../core/ai_v2/belief';

/** 全局是否支持 Web Worker */
export function supportsWorkers(): boolean {
  return typeof Worker !== 'undefined';
}

/** 校验并归一到 1 / 2 / 4 */
export function clampCores(cores: number): number {
  const c = Math.trunc(cores);
  if (c >= 4) return 4;
  if (c >= 2) return 2;
  return 1;
}

/** 一次搜索任务的完整输入 */
export interface WorkerPoolJob {
  readonly model: DanZeroModel;
  readonly observation: Observation;
  readonly rootActions: readonly (Combo | 'pass')[];
  readonly worlds: readonly HiddenHands[];
  readonly params: DanZeroSearchParameters;
  readonly options: DanZeroSearchOptions;
}

/** 一块世界的评估结果（与 SearchChunkResult 的统计子集一致，含耗时切片；探针字段可选） */
export interface DistributedChunkResult {
  readonly sums: readonly number[];
  readonly counts: readonly number[];
  readonly exploredNodes: number;
  readonly sampledWorlds: number;
  readonly timing: {
    readonly actionEnumMs: number;
    readonly encodeMs: number;
    readonly nnMs: number;
  };
  /** Phase 6.5：本块 NN 行数（跨块求和） */
  readonly rowsUsed?: number;
  // ---- E2 插桩（可选；跨块合并见 mergeChunkResults）----
  readonly candidateTerminalWorlds?: readonly number[];
  readonly terminalLeaves?: number;
  readonly maxPly?: number;
  readonly qStats?: QStats;
  readonly leafQBySide?: { readonly mine: QStats; readonly opp: QStats };
}

/** 块调度器：把一个世界子块交给某个执行源（真实 Worker 或注入的伪调度） */
export type ChunkDispatcher = (
  chunk: readonly HiddenHands[],
  job: WorkerPoolJob,
) => Promise<DistributedChunkResult>;

export interface WorkerPoolOptions {
  /** 覆盖调度器（测试注入）；提供时走「分发」路径但不 spawn 真实 Worker */
  readonly dispatcher?: ChunkDispatcher;
  /** 强制走分发路径（即使 1 核/不支持 Worker），供一致性单测使用 */
  readonly forceDistributed?: boolean;
  /** 覆盖是否支持 Worker（测试注入环境能力） */
  readonly supported?: boolean;
  /** 可选：WASM 内核字节；提供时随 init 消息下发给各 Worker（worker 内启用 wasm 后端，失败回退 js） */
  readonly wasmKernelBytes?: ArrayBuffer | null;
}

/** Worker init 消息（权重与可选内核字节各自拷贝，避免多 worker 共享/转移同一 buffer） */
export interface WorkerInitPayload {
  readonly type: 'init';
  readonly weights: ArrayBuffer;
  readonly kernel?: ArrayBuffer;
}

/** 构造 worker init 消息（拷贝权重/内核；主线程保留自己的副本） */
export function workerInitPayload(
  weightBuffer: ArrayBuffer,
  kernelBytes: ArrayBuffer | null = null,
): WorkerInitPayload {
  if (kernelBytes === null) {
    return { type: 'init', weights: weightBuffer.slice(0) };
  }
  return {
    type: 'init',
    weights: weightBuffer.slice(0),
    kernel: kernelBytes.slice(0),
  };
}

/**
 * 把世界列表均分为至多 parts 个子块（每块大小相差不超过 1，前 remainder 块多一个，总顺序不变）。
 * 空列表 → 一个空子块；世界数少于 cores 时只切出「世界数」个块（不产生空块）。
 */
export function splitWorlds<T>(worlds: readonly T[], parts: number): readonly T[][] {
  const target = Math.max(1, Math.floor(parts));
  if (worlds.length === 0) return [[]];
  const count = Math.min(target, worlds.length);
  const base = Math.floor(worlds.length / count);
  const remainder = worlds.length % count;
  const out: T[][] = [];
  let cursor = 0;
  for (let i = 0; i < count; i += 1) {
    const size = base + (i < remainder ? 1 : 0);
    out.push(worlds.slice(cursor, cursor + size));
    cursor += size;
  }
  return out;
}

/** 把多个子块结果累加为一个总结果（与单线程全量结果逐位一致；耗时切片逐块求和） */
export function mergeChunkResults(
  results: readonly DistributedChunkResult[],
): DistributedChunkResult {
  const len = results.length > 0 ? results[0].sums.length : 0;
  const sums = new Array<number>(len).fill(0);
  const counts = new Array<number>(len).fill(0);
  let exploredNodes = 0;
  let sampledWorlds = 0;
  let rowsUsed = 0;
  const timing = { actionEnumMs: 0, encodeMs: 0, nnMs: 0 };
  // E2 探针合并
  const candidateTerminalWorlds = new Array<number>(len).fill(0);
  let terminalLeaves = 0;
  let maxPly = 0;
  const qParts: QStats[] = [];
  const mineParts: QStats[] = [];
  const oppParts: QStats[] = [];
  for (const result of results) {
    exploredNodes += result.exploredNodes;
    sampledWorlds += result.sampledWorlds;
    rowsUsed += result.rowsUsed ?? 0;
    timing.actionEnumMs += result.timing.actionEnumMs;
    timing.encodeMs += result.timing.encodeMs;
    timing.nnMs += result.timing.nnMs;
    for (let i = 0; i < len && i < result.sums.length; i += 1) {
      sums[i] += result.sums[i];
      counts[i] += result.counts[i];
    }
    const terminalWorlds = result.candidateTerminalWorlds;
    if (terminalWorlds) {
      for (let i = 0; i < len && i < terminalWorlds.length; i += 1) {
        candidateTerminalWorlds[i] += terminalWorlds[i];
      }
    }
    terminalLeaves += result.terminalLeaves ?? 0;
    if ((result.maxPly ?? 0) > maxPly) maxPly = result.maxPly ?? 0;
    if (result.qStats) qParts.push(result.qStats);
    if (result.leafQBySide) {
      mineParts.push(result.leafQBySide.mine);
      oppParts.push(result.leafQBySide.opp);
    }
  }
  const qStats = qParts.length > 0 ? mergeQStats(...qParts) : emptyQStats();
  const leafQBySide =
    mineParts.length > 0
      ? { mine: mergeQStats(...mineParts), opp: mergeQStats(...oppParts) }
      : { mine: emptyQStats(), opp: emptyQStats() };
  return {
    sums,
    counts,
    exploredNodes,
    sampledWorlds,
    timing,
    rowsUsed,
    candidateTerminalWorlds,
    terminalLeaves,
    maxPly,
    qStats,
    leafQBySide,
  };
}

/**
 * 多核调度池。
 * - 生产：1 核 = 主线程单线程；2/4 核且支持 Worker = 分发到真实 Worker；
 * - 不支持 Worker / 未分发模式 = 主线程异步内联（永不假死）。
 */
export class WorkerPool {
  private coreCount: number;
  private readonly weightBuffer: ArrayBuffer;
  private readonly kernelBytes: ArrayBuffer | null;
  private readonly dispatcher: ChunkDispatcher;
  private readonly useCustomDispatcher: boolean;
  private readonly forceDistributed: boolean;
  private readonly supported: boolean;
  private workers: Worker[] = [];
  private nextSession = 0;
  private initialized = false;
  /** 在途 Worker 请求的拒绝回调（dispose 时统一拒绝，避免异步任务永久悬挂） */
  private readonly pending = new Map<number, (error: Error) => void>();

  constructor(weightBuffer: ArrayBuffer, coreCount: number, options: WorkerPoolOptions = {}) {
    this.weightBuffer = weightBuffer;
    this.kernelBytes = options.wasmKernelBytes ?? null;
    this.coreCount = clampCores(coreCount);
    this.useCustomDispatcher = options.dispatcher !== undefined;
    this.forceDistributed = options.forceDistributed ?? false;
    this.supported = options.supported ?? supportsWorkers();
    this.dispatcher =
      options.dispatcher ??
      ((chunk, job) => this.dispatchToWorker(chunk, job, this.pickWorker()));
  }

  /** 当前并发核心数（1 / 2 / 4） */
  get activeCoreCount(): number {
    return this.coreCount;
  }

  /** 运行时切换并发核心数 */
  setCores(cores: number): void {
    this.coreCount = clampCores(cores);
  }

  /** 本池当前是否走「多 Worker 分发」路径 */
  usesWorkers(): boolean {
    if (this.useCustomDispatcher) return true;
    if (this.forceDistributed) return true;
    return this.supported && this.coreCount > 1;
  }

  /** 分发或内联启动前确保就绪（仅真实 Worker 模式 spawn） */
  async ensureReady(): Promise<void> {
    if (this.initialized) return;
    this.initialized = true;
    if (this.useCustomDispatcher) return; // 自定义调度：不 spawn 真实 Worker
    if (!this.supported || this.coreCount <= 1) return; // 单线程 / 不支持：主线程内联
    this.spawnWorkers();
  }

  /**
   * 执行一次搜索任务的 K 世界分块并行评估，返回汇总结果。
   * 未触发预算截断时，该结果与「单线程对全部世界跑 evaluateSearchChunk」逐位一致。
   */
  async runSearch(job: WorkerPoolJob): Promise<DistributedChunkResult> {
    if (job.worlds.length === 0) {
      return {
        sums: [],
        counts: [],
        exploredNodes: 0,
        sampledWorlds: 0,
        timing: { actionEnumMs: 0, encodeMs: 0, nnMs: 0 },
      };
    }
    // Phase 6.5：行预算按**总世界数**均分（分块后每块仍用同一每世界上限 → 跨核逐位一致）
    if (job.options.rowBudgetWorlds === undefined) {
      job = { ...job, options: { ...job.options, rowBudgetWorlds: job.worlds.length } };
    }
    if (!this.usesWorkers()) {
      // 1 核 / 不支持 Worker：主线程内联（异步任务，保证页面不假死）
      await Promise.resolve();
      const inline = evaluateSearchChunk(
        job.model,
        job.observation,
        job.worlds,
        job.rootActions,
        job.params,
        job.options,
      );
      return {
        sums: inline.sums,
        counts: inline.counts,
        exploredNodes: inline.exploredNodes,
        sampledWorlds: inline.sampledWorlds,
        timing: {
          actionEnumMs: inline.timing.actionEnumMs,
          encodeMs: inline.timing.encodeMs,
          nnMs: inline.timing.nnMs,
        },
        rowsUsed: inline.rowsUsed,
        candidateTerminalWorlds: inline.candidateTerminalWorlds,
        terminalLeaves: inline.terminalLeaves,
        maxPly: inline.maxPly,
        qStats: inline.qStats,
        leafQBySide: inline.leafQBySide,
      };
    }
    await this.ensureReady();
    const chunks = splitWorlds(job.worlds, this.coreCount);
    const results = await Promise.all(
      chunks.map((chunk) => this.dispatcher(chunk, job)),
    );
    return mergeChunkResults(results);
  }

  /** 释放所有 Worker（同时拒绝在途请求，调用方的 await 不会永久挂起） */
  dispose(): void {
    for (const reject of this.pending.values()) {
      reject(new Error('WorkerPool: 已释放（dispose）'));
    }
    this.pending.clear();
    for (const worker of this.workers) worker.terminate();
    this.workers = [];
    this.initialized = false;
  }

  /** 生成 coreCount 个 Worker，并按结构化克隆一次性下发权重（主线程保留副本） */
  private spawnWorkers(): void {
    for (let i = 0; i < this.coreCount; i += 1) {
      const worker = new Worker(new URL('./searchWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.workers.push(worker);
    }
    for (const worker of this.workers) {
      worker.postMessage(workerInitPayload(this.weightBuffer, this.kernelBytes));
    }
  }

  private pickWorker(): Worker {
    return this.workers[this.nextSession % this.workers.length];
  }

  /** 真实 Worker 分发：把一个世界子块发给某个 Worker 并等待回传 */
  private dispatchToWorker(
    chunk: readonly HiddenHands[],
    job: WorkerPoolJob,
    worker: Worker,
  ): Promise<DistributedChunkResult> {
    const sessionId = this.nextSession;
    this.nextSession += 1;
    return new Promise<DistributedChunkResult>((resolve, reject) => {
      const cleanup = (): void => {
        this.pending.delete(sessionId);
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
      };
      function onMessage(event: MessageEvent): void {
        const data = event.data as { type?: string; sessionId?: number };
        if (data?.type === 'chunkResult' && data.sessionId === sessionId) {
          cleanup();
          const result = (event.data as { result: DistributedChunkResult }).result;
          resolve(result);
        }
      }
      function onError(event: ErrorEvent): void {
        cleanup();
        reject(new Error(event.message || 'Worker error'));
      }
      this.pending.set(sessionId, (error) => {
        cleanup();
        reject(error);
      });
      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);
      worker.postMessage({
        type: 'search',
        sessionId,
        observation: job.observation,
        rootActions: job.rootActions,
        worlds: chunk,
        params: job.params,
        options: serializableSearchOptions(job.options),
      });
    });
  }
}

/**
 * Phase 6.5：Worker 可结构化克隆的搜索选项（去掉函数字段 now / wallNow / rng 与 worlds）。
 * - deadline（绝对时间戳）**保留**：所有分块共用同一全局截止（Worker 内用本地 now + Date.now 换算）；
 * - Worker 内 `now` 缺省 performance.now、`wallNow` 缺省 Date.now，均为线程本地可用时钟。
 */
export function serializableSearchOptions(options: DanZeroSearchOptions): DanZeroSearchOptions {
  const out: {
    useMinusOneForPassOnly?: boolean;
    disableAlphaBeta?: boolean;
    forceQuick?: boolean;
    deadline?: number;
    rowBudgetWorlds?: number;
  } = {};
  if (options.useMinusOneForPassOnly !== undefined) {
    out.useMinusOneForPassOnly = options.useMinusOneForPassOnly;
  }
  if (options.disableAlphaBeta !== undefined) out.disableAlphaBeta = options.disableAlphaBeta;
  if (options.forceQuick !== undefined) out.forceQuick = options.forceQuick;
  if (options.deadline !== undefined) out.deadline = options.deadline;
  if (options.rowBudgetWorlds !== undefined) out.rowBudgetWorlds = options.rowBudgetWorlds;
  return out;
}
