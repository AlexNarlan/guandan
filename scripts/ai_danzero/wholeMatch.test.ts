/// <reference types="node" />
/**
 * 整场（打过 A）对战基准 — 新大师（DanZeroSearchAgent balanced/tactical + rollout 层） vs 旧大师（DanZeroAgent）或困难档 Expert。
 *
 * 口径：
 * - 整场：双方级数 2:2 起，发牌 → 进贡/还贡（TributeManager 标准双贡规则：头游还牌→大贡者、二游还牌→小贡者，与 App 一致）→ 打一局 →
 *   按引擎规则升级/过 A → 下一局；直到某队「自己的 A 局 + 搭档非末游」获胜（RoundResult.passedA）→ 该队赢下整场。
 * - 配对：每个 pairIndex 两场（seatMode=0 新大师=南北；seatMode=1 新大师=东西），两场用同一牌流（同 seed 派生），
 *   按 pairIndex 聚类计算 95% CI（抵消发牌差异）。
 * - 权益化：WM_EQUITY=1（默认）→ 新大师 `DanZeroSearchAgent.matchEquityTable = MatchEquityTable`，
 *   rollout 终局收益 = 打完本局后的整场胜率；WM_EQUITY=0 → 旧 ±1/2/3 升级分口径（对照）。
 * - 过程存档：WM_RECORD=1 或 WM_RECORD_PATH=/path/xxx.jsonl.gz → 逐局记录（手牌/进贡/每手出牌/结果）gzip JSONL 落盘。
 *
 * 运行（示例）：
 *   MASTER_DUEL_WASM=1 WM_PAIRS=400 WM_WORKERS=8 \
 *   npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/wholeMatch.test.ts
 * 环境变量：
 *   WM_PAIRS（对数，总场数=2×pairs，默认 100）、WM_WORKERS（默认 8）、
 *   WM_OPPONENT=old|expert（默认 old）、WM_MODE=search|forceQuick（默认 search）、
 *   WM_EQUITY=0|1（默认 1）、WM_ADAPTIVE=0|1（默认 0；rollout 窗口按 swing 缩放算力）、
 *   WM_RECORD=0|1（默认 0）、WM_RECORD_PATH（可选，gzip JSONL 输出路径）、
 *   WM_RESULT_PATH（可选，逐场结果 gzip JSON，便于跨臂配对比较）、
 *   WM_SEED（默认 DEAL_SEED_BASE）、WM_TIER（默认 balanced）、WM_TRIGGER（默认 tactical）、
 *   WM_ROW_BUDGET（默认 64；<0 = 关闭）
 */

import { writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DEAL_SEED_BASE } from './duelCore';
import { runWholeMatchesParallel } from './matchParallel';
import type { RoundRecord, WholeMatchConfig, WholeMatchOutcome } from './matchCore';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

function envString(name: string, fallback: string): string {
  const raw = process.env[name];
  return raw === undefined || raw.trim() === '' ? fallback : raw.trim();
}

const PAIRS = envNumber('WM_PAIRS', 100);
const WORKERS = envNumber('WM_WORKERS', 8);
const OPPONENT = envString('WM_OPPONENT', 'old') === 'expert' ? 'expert' : 'old';
const MODE = envString('WM_MODE', 'search') === 'forceQuick' ? 'forceQuick' : 'search';
const EQUITY = envNumber('WM_EQUITY', 1) !== 0;
const ADAPTIVE = envNumber('WM_ADAPTIVE', 0) !== 0;
const RECORD = envNumber('WM_RECORD', 0) !== 0 || envString('WM_RECORD_PATH', '') !== '';
const RECORD_PATH = envString('WM_RECORD_PATH', '');
const RESULT_PATH = envString('WM_RESULT_PATH', '');
const SEED = envNumber('WM_SEED', DEAL_SEED_BASE);
const TIER = envString('WM_TIER', 'balanced') as 'balanced';
const TRIGGER = envString('WM_TRIGGER', 'tactical') as 'tactical';
const ROW_BUDGET = envNumber('WM_ROW_BUDGET', 64);

const SEARCH_PARAMS: DanZeroSearchParameters = {
  ...searchParametersForTier(TIER),
  ...(ROW_BUDGET < 0 ? { rowBudget: undefined } : { rowBudget: ROW_BUDGET }),
};

const CONFIG: WholeMatchConfig = {
  pairs: PAIRS,
  seedBase: SEED,
  oldType: OPPONENT,
  newMasterMode: MODE,
  newMasterTier: TIER,
  newMasterTrigger: TRIGGER,
  newMasterParams: SEARCH_PARAMS,
  newMasterUseMinusOneForPassOnly: true,
  oldUseMinusOneForPassOnly: true,
  equity: EQUITY,
  adaptiveCompute: ADAPTIVE,
  recordGames: RECORD,
  maxRounds: 200,
};

interface MeanCI {
  readonly mean: number;
  readonly low: number;
  readonly high: number;
}

/** 按 pairIndex 聚类的均值 95% CI（每 pair 两场，取值 0/1 = 该场新大师是否赢下整场） */
function clusterWinCI(outcomes: readonly WholeMatchOutcome[]): MeanCI {
  const clusters = new Map<number, number[]>();
  let total = 0;
  let sum = 0;
  for (const outcome of outcomes) {
    const value = outcome.newWon ? 1 : 0;
    const list = clusters.get(outcome.pairIndex) ?? [];
    list.push(value);
    clusters.set(outcome.pairIndex, list);
    total += 1;
    sum += value;
  }
  const mean = sum / total;
  const clustersCount = clusters.size;
  let sumSq = 0;
  for (const values of clusters.values()) {
    const s = values.reduce((acc, v) => acc + v, 0);
    const diff = s - values.length * mean;
    sumSq += diff * diff;
  }
  const variance = clustersCount > 1 ? (clustersCount / (clustersCount - 1)) * (sumSq / (total * total)) : 0;
  const se = Math.sqrt(variance);
  return { mean, low: mean - 1.96 * se, high: mean + 1.96 * se };
}

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

describe('整场（过 A）对战基准 — 新大师 vs 旧大师/Expert', () => {
  it(`pairs=${PAIRS}（${PAIRS * 2} 场）新大师整场胜率 & 统计`, async () => {
    const startedAt = Date.now();
    const outcomes = await runWholeMatchesParallel(CONFIG, WORKERS);
    const elapsed = Date.now() - startedAt;

    expect(outcomes.length).toBe(PAIRS * 2);
    const matches = outcomes.length;
    const wins = outcomes.filter((o) => o.newWon).length;
    expect(outcomes.every((o) => o.passedA)).toBe(true);
    expect(outcomes.every((o) => o.rounds >= 1 && o.rounds <= 200)).toBe(true);

    const totalRounds = outcomes.reduce((acc, o) => acc + o.rounds, 0);
    const newRoundWins = outcomes.reduce((acc, o) => acc + o.newRoundWins, 0);
    const oldRoundWins = outcomes.reduce((acc, o) => acc + o.oldRoundWins, 0);
    const ci = clusterWinCI(outcomes);
    const seat0 = outcomes.filter((o) => o.seatMode === 0);
    const seat1 = outcomes.filter((o) => o.seatMode === 1);
    const win0 = seat0.filter((o) => o.newWon).length;
    const win1 = seat1.filter((o) => o.newWon).length;
    const avgRounds = totalRounds / matches;

    console.log(
      [
        `\n=== 整场（过 A）对战：pairs=${PAIRS} / ${matches} 场，workers=${WORKERS}，耗时 ${(elapsed / 1000).toFixed(1)}s ===`,
        `新大师臂: mode=${MODE}, tier=${TIER}/${TRIGGER}, equity=${EQUITY}, adaptive=${ADAPTIVE}；对手: ${OPPONENT}；seed=${SEED}`,
        `整场胜率: ${pct(wins / matches)}（${wins}/${matches}） cluster-95%CI [${pct(ci.low)}, ${pct(ci.high)}]`,
        `座位对调: seatMode=0(南北) ${pct(win0 / seat0.length)}（${win0}/${seat0.length}） | seatMode=1(东西) ${pct(win1 / seat1.length)}（${win1}/${seat1.length}）`,
        `回合胜率(参考): ${pct(newRoundWins / totalRounds)}（${newRoundWins}/${totalRounds}），对手 ${oldRoundWins}；平均每场 ${avgRounds.toFixed(1)} 局`,
        `平均单场 CPU 时间: ${(outcomes.reduce((acc, o) => acc + o.wallMs, 0) / matches / 1000).toFixed(1)}s；墙钟每场 ${(elapsed / matches / 1000).toFixed(1)}s`,
      ].join('\n'),
    );

    if (RESULT_PATH !== '') {
      const compact = outcomes.map((o) => ({
        pairIndex: o.pairIndex,
        seatMode: o.seatMode,
        newWon: o.newWon,
        rounds: o.rounds,
        newRoundWins: o.newRoundWins,
        oldRoundWins: o.oldRoundWins,
        wallMs: o.wallMs,
      }));
      const gz = gzipSync(Buffer.from(JSON.stringify(compact), 'utf8'), { level: 6 });
      writeFileSync(RESULT_PATH, gz);
      console.log(`逐场结果: ${compact.length} 场 → ${RESULT_PATH}（gz ${(gz.length / 1e3).toFixed(1)}KB）`);
    }

    if (RECORD) {
      const allRecords: RoundRecord[] = [];
      for (const outcome of outcomes) {
        if (outcome.records) allRecords.push(...outcome.records);
      }
      expect(allRecords.length).toBe(totalRounds);
      if (RECORD_PATH !== '') {
        const lines = allRecords.map((record) => JSON.stringify(record)).join('\n') + '\n';
        const gz = gzipSync(Buffer.from(lines, 'utf8'), { level: 6 });
        writeFileSync(RECORD_PATH, gz);
        console.log(
          `过程记录: ${allRecords.length} 局 → ${RECORD_PATH}（raw ${(lines.length / 1e6).toFixed(1)}MB，gz ${(gz.length / 1e6).toFixed(1)}MB）`,
        );
      }
    }

    // 本基准首轮只校验流程完整性；胜率结论打印供分析
    expect(Number.isFinite(ci.low)).toBe(true);
  }, 4 * 60 * 60 * 1000);
});

