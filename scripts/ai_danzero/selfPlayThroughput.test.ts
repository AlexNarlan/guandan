/// <reference types="node" />
/**
 * 基座（DanZero 纯 argmax）自对弈吞吐基准（独立 benchmark，不进 npm test）。
 *
 * 目的：把「1M 局/天」从估算变实测，给 PPO actor 排期。
 * 配置：oldVsOld（两侧均 DanZeroAgent 哨兵口径，纯 argmax）、无 probe / 无 referee / 无 record；
 *       WASM 后端（MASTER_DUEL_WASM=1）；多核 runDuelParallel。
 *
 * 输出：墙钟吞吐（单局/秒、单局/天、整场/天）、决策样本/天、单局 CPU 时间（新+旧双方 agent 时间）。
 * 环境变量：SP_DEALS（默认 200，局数=2×deals）、SP_WORKERS（默认 8）、
 *   SP_DECISIONS_PER_ROUND（默认 81.84，来自整场存档 352,737 事件 / 4,310 局）、
 *   SP_ROUNDS_PER_MATCH（默认 10.8，来自整场基准平均每场局数）。
 */
import { describe, expect, it } from 'vitest';
import { DEAL_SEED_BASE } from './duelCore';
import type { DuelConfig } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const DEALS = envNumber('SP_DEALS', 200);
const WORKERS = envNumber('SP_WORKERS', 8);
const DECISIONS_PER_ROUND = envNumber('SP_DECISIONS_PER_ROUND', 81.84);
const ROUNDS_PER_MATCH = envNumber('SP_ROUNDS_PER_MATCH', 10.8);

const CONFIG: DuelConfig = {
  dealCount: DEALS,
  seedBase: DEAL_SEED_BASE,
  newMasterTier: 'balanced',
  newMasterTrigger: 'tactical',
  oldVsOld: { firstUseMinusOneForPassOnly: true, secondUseMinusOneForPassOnly: true },
  collectProbe: false,
  refereeMaxPerGame: 0,
  recordGames: false,
};

describe('基座自对弈吞吐（纯 DanZeroAgent argmax）', () => {
  it(`${DEALS} 副 = ${DEALS * 2} 单局 / ${WORKERS} workers`, async () => {
    const startedAt = Date.now();
    const outcomes = await runDuelParallel(CONFIG, WORKERS);
    const elapsedMs = Date.now() - startedAt;
    expect(outcomes).toHaveLength(DEALS * 2);

    const games = outcomes.length;
    const wallSec = elapsedMs / 1000;
    const gamesPerSec = games / wallSec;
    const gamesPerDay = gamesPerSec * 86400;
    const matchesPerDay = gamesPerDay / ROUNDS_PER_MATCH;
    const decisionsPerDay = gamesPerDay * DECISIONS_PER_ROUND;
    const agentCpuSec =
      outcomes.reduce((acc, o) => acc + o.newTimer.ms + o.oldTimer.ms, 0) / 1000;
    const cpuSecPerGame = agentCpuSec / games;
    const effectiveCores = agentCpuSec / wallSec;

    console.log(
      [
        `\n=== 基座自对弈吞吐：${games} 单局，workers=${WORKERS}，墙钟 ${wallSec.toFixed(1)}s ===`,
        `单局/秒：${gamesPerSec.toFixed(2)}（${(1 / gamesPerSec).toFixed(3)}s/局 墙钟均摊）`,
        `单局/天：${(gamesPerDay / 1e6).toFixed(2)}M（按 8 核满跑线性外推：${((gamesPerDay / WORKERS) * 8 / 1e6).toFixed(2)}M）`,
        `整场/天（÷${ROUNDS_PER_MATCH} 局/场）：${(matchesPerDay / 1e3).toFixed(1)}k`,
        `决策样本/天（×${DECISIONS_PER_ROUND}）：${(decisionsPerDay / 1e6).toFixed(0)}M`,
        `单局 agent CPU：${cpuSecPerGame.toFixed(3)}s（等效占用核数 ≈ ${effectiveCores.toFixed(2)}）`,
      ].join('\n'),
    );
  }, 3_600_000);
});
