/// <reference types="node" />
/**
 * nodeMatchWorker：整场（过 A）对战的 Node（worker_threads）工作线程。
 * 每个线程加载一份模型/配置，按 matchCore.runWholeMatch 跑分配到的 (pairIndex, seatMode) 场次，回传结果与（可选）逐局记录。
 */

import { parentPort } from 'node:worker_threads';
import { loadDuelAssets } from './duelCore';
import type { DuelAssets } from './duelCore';
import { runWholeMatch } from './matchCore';
import type { WholeMatchConfig, WholeMatchOutcome } from './matchCore';

interface WholeMatchTask {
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

const port = parentPort;
if (port === null) throw new Error('nodeMatchWorker: 必须在 worker_threads 中运行');

let assets: DuelAssets | null = null;

port.on('message', (task: MatchTaskMessage) => {
  if (assets === null) assets = loadDuelAssets();
  const outcomes: WholeMatchOutcome[] = [];
  for (const item of task.tasks) {
    outcomes.push(runWholeMatch(item.pairIndex, item.seatMode, task.config, assets));
  }
  const reply: MatchReplyMessage = { outcomes };
  port.postMessage(reply);
});
