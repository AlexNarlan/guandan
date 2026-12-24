/// <reference types="node" />
/**
 * nodeRolloutGateWorker：Phase 5.5 rollout 门的 Node（worker_threads）工作线程。
 * 主线程把「若干副的序号 + 门配置」发给 worker；worker 加载一次模型/配置，
 * 调与串行路径同一份 runRolloutGateDeals，回传结构化门样本。
 */

import { parentPort } from 'node:worker_threads';
import { loadDuelAssets } from './duelCore';
import type { DuelAssets } from './duelCore';
import { runRolloutGateDeals } from './rolloutGate';
import type { RolloutGateConfig, RolloutGateSample } from './rolloutGate';

interface GateTaskMessage {
  readonly indices: readonly number[];
  readonly config: RolloutGateConfig;
}

interface GateReplyMessage {
  readonly samples: readonly RolloutGateSample[];
}

const port = parentPort;
if (port === null) throw new Error('nodeRolloutGateWorker: 必须在 worker_threads 中运行');

let assets: DuelAssets | null = null;

port.on('message', (task: GateTaskMessage) => {
  if (assets === null) assets = loadDuelAssets();
  const samples = runRolloutGateDeals(task.indices, task.config, assets);
  const reply: GateReplyMessage = { samples };
  port.postMessage(reply);
});
