/// <reference types="node" />
/**
 * nodeDuelWorker：百局复式对决的 Node（worker_threads）工作线程。
 *
 * - 主线程把「若干副牌的序号 + 对决配置」发给 worker；
 * - worker 内加载一次模型与困难档配置（每个线程各持一份权重副本），
 *   按同一份 duelCore 逻辑跑这些副牌的两局（对调座位），回传结构化单局结果；
 * - 各局相互独立 → 多核并行的结果与串行逐局完全一致（主线程按 dealIndex/roundIndex 排序后聚合）。
 * 计算代码与串行路径共用 duelCore.runDuelDeal，没有任何复制品。
 */

import { parentPort } from 'node:worker_threads';
import { duelDeals, loadDuelAssets, runDuelDeal } from './duelCore';
import type { DuelAssets, DuelConfig, GameOutcome } from './duelCore';

interface DuelTaskMessage {
  readonly indices: readonly number[];
  readonly config: DuelConfig;
}

interface DuelReplyMessage {
  readonly outcomes: readonly GameOutcome[];
}

const port = parentPort;
if (port === null) throw new Error('nodeDuelWorker: 必须在 worker_threads 中运行');

let assets: DuelAssets | null = null;
let deals: ReturnType<typeof duelDeals> | null = null;

port.on('message', (task: DuelTaskMessage) => {
  if (assets === null || deals === null) {
    assets = loadDuelAssets();
    deals = duelDeals(task.config);
  }
  const outcomes: GameOutcome[] = [];
  for (const dealIndex of task.indices) {
    outcomes.push(...runDuelDeal(deals[dealIndex], dealIndex, task.config, assets));
  }
  const reply: DuelReplyMessage = { outcomes };
  port.postMessage(reply);
});
