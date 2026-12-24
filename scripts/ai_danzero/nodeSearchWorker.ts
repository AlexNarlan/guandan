/// <reference types="node" />
/**
 * nodeSearchWorker：Node（worker_threads）版的 DanZero 树搜索工作线程（基准脚本专用）。
 *
 * 与浏览器生产 Worker（src/workers/searchWorker.ts）协议一一对应：
 * - init：主线程一次性下发权重 ArrayBuffer → new DanZeroModel(weights)（每线程各自持有副本）；
 * - search：接收世界子块 + observation / rootActions / params，调用 evaluateSearchChunk 跑 minimax；
 * - 回传 chunkResult（sums / counts / exploredNodes / sampledWorlds / timing），由主线程汇总。
 *
 * 之所以单独写 Node 版：浏览器 Web Worker 与 Node worker_threads 的收消息 API 不同
 * （addEventListener vs parentPort.on），但**计算代码是同一份** evaluateSearchChunk。
 * 由 bundleNodeWorker.ts 用 rolldown 打成单文件 ESM 后交给 worker_threads 执行。
 */

import { parentPort } from 'node:worker_threads';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { evaluateSearchChunk } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroSearchOptions,
  DanZeroSearchParameters,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { Combo, Observation } from '../../src/core/ai_v2/types';
import type { HiddenHands } from '../../src/core/ai_v2/belief';

interface WorkerInitMessage {
  readonly type: 'init';
  readonly weights: ArrayBuffer;
}

interface WorkerSearchMessage {
  readonly type: 'search';
  readonly sessionId: number;
  readonly observation: Observation;
  readonly rootActions: readonly (Combo | 'pass')[];
  readonly worlds: readonly HiddenHands[];
  readonly params: DanZeroSearchParameters;
  readonly options: DanZeroSearchOptions;
}

type InboundMessage = WorkerInitMessage | WorkerSearchMessage;

const port = parentPort;
if (port === null) throw new Error('nodeSearchWorker: 必须在 worker_threads 中运行');

let model: DanZeroModel | null = null;

port.on('message', (data: InboundMessage) => {
  if (data.type === 'init') {
    model = new DanZeroModel(data.weights);
    port.postMessage({ type: 'ready', ok: true });
    return;
  }
  const readyModel = model;
  if (readyModel === null) throw new Error('nodeSearchWorker: 权重未初始化即收到 search');
  const chunk = evaluateSearchChunk(
    readyModel,
    data.observation,
    data.worlds,
    data.rootActions,
    data.params,
    data.options,
  );
  port.postMessage({
    type: 'chunkResult',
    sessionId: data.sessionId,
    result: {
      sums: [...chunk.sums],
      counts: [...chunk.counts],
      exploredNodes: chunk.exploredNodes,
      sampledWorlds: chunk.sampledWorlds,
      timing: {
        actionEnumMs: chunk.timing.actionEnumMs,
        encodeMs: chunk.timing.encodeMs,
        nnMs: chunk.timing.nnMs,
      },
      candidateTerminalWorlds: [...chunk.candidateTerminalWorlds],
      terminalLeaves: chunk.terminalLeaves,
      maxPly: chunk.maxPly,
      qStats: chunk.qStats,
      leafQBySide: chunk.leafQBySide,
    },
  });
});
