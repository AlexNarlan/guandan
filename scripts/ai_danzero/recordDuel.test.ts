/// <reference types="node" />
/**
 * 单局复式对决「过程存档」基准（独立 benchmark 脚本，不进 npm test）。
 *
 * 跑 RD_DEALS 副 × 2 对调座位（默认 1000 副 = 2000 局），把每一局的初始手牌 + 每手出牌 + 结算
 * 写成 gzip JSONL（每行一局，字段见 `~/Downloads/gdv3-records/README.md`），供离线查失误。
 *
 * 运行：
 *   MASTER_DUEL_WASM=1 RD_DEALS=1000 RD_WORKERS=8 RD_OPPONENT=old \
 *   RD_RECORD_PATH=~/Downloads/gdv3-records/duel-2000-vs-old.jsonl.gz \
 *   npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/recordDuel.test.ts
 *
 * 环境变量：
 *   RD_DEALS（副数，局数=2×deals，默认 1000）、RD_WORKERS（默认 8）、
 *   RD_OPPONENT=old|B|expert（old=旧大师 DanZeroAgent；B=旧大师+H6/H7 forceQuick；expert=困难档启发式；默认 old）、
 *   RD_EQUITY=0|1（默认 0；1=新大师 rollout 终局改用整场权益表）、
 *   RD_RECORD_PATH（输出 gzip JSONL 路径；默认 /tmp/duel-record.jsonl.gz）、
 *   RD_ROW_BUDGET（默认 64；<0 关闭）
 */

import { writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchParameters } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { DEAL_SEED_BASE } from './duelCore';
import type { DuelConfig, DuelGameRecord, GameOutcome } from './duelCore';
import { runDuelParallel } from './duelParallel';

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

const DEALS = envNumber('RD_DEALS', 1000);
const WORKERS = envNumber('RD_WORKERS', 8);
const OPPONENT_RAW = envString('RD_OPPONENT', 'old');
const OPPONENT = OPPONENT_RAW === 'B' || OPPONENT_RAW === 'expert' ? OPPONENT_RAW : 'old';
const EQUITY = envNumber('RD_EQUITY', 0) !== 0;
const ADAPTIVE = envNumber('RD_ADAPTIVE', 0) !== 0;
const RECORD_PATH = envString('RD_RECORD_PATH', '/tmp/duel-record.jsonl.gz');
const ROW_BUDGET = envNumber('RD_ROW_BUDGET', 64);

const PARAMS: DanZeroSearchParameters = {
  ...searchParametersForTier('balanced'),
  ...(ROW_BUDGET < 0 ? { rowBudget: undefined } : { rowBudget: ROW_BUDGET }),
};

const CONFIG: DuelConfig = {
  dealCount: DEALS,
  seedBase: DEAL_SEED_BASE,
  newMasterTier: 'balanced',
  newMasterTrigger: 'tactical',
  newMasterParams: PARAMS,
  newMasterUseMinusOneForPassOnly: true,
  oldMasterUseMinusOneForPassOnly: true,
  oldMasterForceQuick: OPPONENT === 'B',
  oldMasterExpert: OPPONENT === 'expert',
  collectProbe: false,
  refereeMaxPerGame: 0,
  recordGames: true,
  newMasterEquity: EQUITY,
  newMasterAdaptive: ADAPTIVE,
};

describe('单局复式对决 — 过程存档（gzip JSONL）', () => {
  it(`RD_DEALS=${DEALS}（${DEALS * 2} 局）vs ${OPPONENT} → ${RECORD_PATH}`, async () => {
    const startedAt = Date.now();
    const outcomes: GameOutcome[] = await runDuelParallel(CONFIG, WORKERS);
    const elapsed = Date.now() - startedAt;

    expect(outcomes.length).toBe(DEALS * 2);
    const records: DuelGameRecord[] = [];
    let net = 0;
    let wins = 0;
    for (const outcome of outcomes) {
      if (outcome.record) records.push(outcome.record);
      net += outcome.newWon ? outcome.upgrade : -outcome.upgrade;
      if (outcome.newWon) wins += 1;
    }
    expect(records.length).toBe(outcomes.length);

    const lines = records.map((record) => JSON.stringify(record)).join('\n') + '\n';
    const gz = gzipSync(Buffer.from(lines, 'utf8'), { level: 6 });
    writeFileSync(RECORD_PATH, gz);

    const games = outcomes.length;
    const meanNet = net / games;
    const se = Math.sqrt(
      outcomes.reduce((acc, o) => acc + ((o.newWon ? o.upgrade : -o.upgrade) - meanNet) ** 2, 0) /
        (games - 1) /
        games,
    );
    console.log(
      [
        `\n=== 过程存档：${games} 局（${DEALS} 副 × 2），对手=${OPPONENT}，equity=${EQUITY}，耗时 ${(elapsed / 1000).toFixed(1)}s ===`,
        `新大师胜率: ${((wins / games) * 100).toFixed(1)}%（${wins}/${games}），净分 ${meanNet.toFixed(3)} ± ${(1.96 * se).toFixed(3)}`,
        `记录: ${records.length} 局 → ${RECORD_PATH}（raw ${(lines.length / 1e6).toFixed(1)}MB，gz ${(gz.length / 1e6).toFixed(2)}MB）`,
      ].join('\n'),
    );
  }, 4 * 60 * 60 * 1000);
});
