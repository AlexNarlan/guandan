/**
 * searchWorker：DanZero 树搜索的后台 Worker。
 *
 * 职责：
 * - 接收主线程一次性下发的权重 ArrayBuffer（init 消息，结构化克隆，主线程保留副本，绝不重复网络请求）；
 * - 接收待评估的世界子块（search 消息：observation / rootActions / worlds 子块 / params），
 *   调用 DanZeroSearchEngine.evaluateSearchChunk 对「本块世界 × 根候选」跑 minimax；
 * - 把本块的 Sums / Counts 等结果回传主线程，由 WorkerPool 汇总。
 *
 * 说明：本模块为生产 Worker 代码（需 tsc/build 通过、由 Vite 打包为 Worker 模块）；
 * 在本机 Node 单测环境不真实运行 Worker API，分发一致性由注入式模拟调度校验。
 */

import { DanZeroModel } from '../core/ai_danzero/DanZeroModel';
import { evaluateSearchChunk } from '../core/ai_danzero/DanZeroSearchEngine';
import { DanZeroWasmKernel } from '../core/ai_danzero/wasm/kernel';
import type {
  DanZeroSearchOptions,
  DanZeroSearchParameters,
} from '../core/ai_danzero/DanZeroSearchEngine';
import type { Combo, Observation } from '../core/ai_v2/types';
import type { HiddenHands } from '../core/ai_v2/belief';

/** Worker 全局的最小接口（不依赖 WebWorker lib，仅声明本协议用到的成员） */
interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent) => void): void;
}

const scope = self as unknown as WorkerScope;

/** init：一次性下发权重字节（+ 可选 WASM 内核字节） */
interface WorkerInitMessage {
  readonly type: 'init';
  readonly weights: ArrayBuffer;
  /** Phase 6 线上：WASM SIMD 内核字节；缺省或失败回退 JS 后端 */
  readonly kernel?: ArrayBuffer;
}

/** init 完成回执 */
interface WorkerReadyMessage {
  readonly type: 'ready';
  readonly ok: boolean;
}

/** search：一个世界子块的任务 */
interface WorkerSearchMessage {
  readonly type: 'search';
  readonly sessionId: number;
  readonly observation: Observation;
  readonly rootActions: readonly (Combo | 'pass')[];
  readonly worlds: readonly HiddenHands[];
  readonly params: DanZeroSearchParameters;
  readonly options: DanZeroSearchOptions;
}

/** 本块评估结果 */
interface WorkerChunkResultMessage {
  readonly type: 'chunkResult';
  readonly sessionId: number;
  readonly result: {
    readonly sums: readonly number[];
    readonly counts: readonly number[];
    readonly exploredNodes: number;
    readonly sampledWorlds: number;
    readonly timing: {
      readonly actionEnumMs: number;
      readonly encodeMs: number;
      readonly nnMs: number;
    };
    readonly rowsUsed?: number;
    // E2 探针（与 DistributedChunkResult 一致）
    readonly candidateTerminalWorlds?: readonly number[];
    readonly terminalLeaves?: number;
    readonly maxPly?: number;
    readonly qStats?: import('../core/ai_danzero/DanZeroSearchEngine').QStats;
    readonly leafQBySide?: {
      readonly mine: import('../core/ai_danzero/DanZeroSearchEngine').QStats;
      readonly opp: import('../core/ai_danzero/DanZeroSearchEngine').QStats;
    };
  };
}

type InboundMessage = WorkerInitMessage | WorkerSearchMessage;

let model: DanZeroModel | null = null;
let weightsReceived = false;

scope.addEventListener('message', (event: MessageEvent) => {
  const data = event.data as InboundMessage;
  if (data.type === 'init') {
    try {
      let next: DanZeroModel;
      if (data.kernel) {
        // WASM 内核（SIMD）优先；实例化失败自动回退纯 JS 后端（不抛错）
        const kernel = DanZeroWasmKernel.tryInstantiate(data.kernel, data.weights);
        next = kernel
          ? new DanZeroModel(data.weights, { backend: 'wasm', wasmKernel: kernel })
          : new DanZeroModel(data.weights);
      } else {
        next = new DanZeroModel(data.weights);
      }
      model = next;
      weightsReceived = true;
      const ready: WorkerReadyMessage = { type: 'ready', ok: true };
      scope.postMessage(ready);
    } catch {
      const ready: WorkerReadyMessage = { type: 'ready', ok: false };
      scope.postMessage(ready);
    }
    return;
  }
  if (data.type === 'search') {
    const m = model;
    if (!m || !weightsReceived) return; // 权重未就绪：忽略（主线程应保证 init 先行）
    const req = data as WorkerSearchMessage;
    const chunk = evaluateSearchChunk(
      m,
      req.observation,
      req.worlds,
      req.rootActions,
      req.params,
      req.options,
    );
    const reply: WorkerChunkResultMessage = {
      type: 'chunkResult',
      sessionId: req.sessionId,
      result: {
        sums: chunk.sums,
        counts: chunk.counts,
        exploredNodes: chunk.exploredNodes,
        sampledWorlds: chunk.sampledWorlds,
        timing: {
          actionEnumMs: chunk.timing.actionEnumMs,
          encodeMs: chunk.timing.encodeMs,
          nnMs: chunk.timing.nnMs,
        },
        rowsUsed: chunk.rowsUsed,
        candidateTerminalWorlds: chunk.candidateTerminalWorlds,
        terminalLeaves: chunk.terminalLeaves,
        maxPly: chunk.maxPly,
        qStats: chunk.qStats,
        leafQBySide: chunk.leafQBySide,
      },
    };
    scope.postMessage(reply);
  }
});
