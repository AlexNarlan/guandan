/// <reference types="node" />
/**
 * 百局复式对决：【合体新大师（DanZero + 树搜索）】 VS 【旧大师（纯 10ms DanZero）】
 * （独立基准，不随 npm test 运行）
 *
 * 规模：50 副牌 × 2（同牌对调座位各打一局）= 100 局（可用 MASTER_DUEL_DEALS 覆盖）。
 * - 第一轮：南/北（相对座位 0/2）= 新大师 vs 东/西（1/3）= 旧大师；
 * - 第二轮：南/北 = 旧大师 vs 东/西 = 新大师。
 * - 新大师 = DanZeroSearchAgent（DanZero 神经引导树搜索，默认 balanced / tactical）；
 * - 旧大师 = DanZeroAgent（纯单步 Q 网络 argmax，约 10ms 一手）。
 * 双方进还贡策略完全一致（ai_v2 困难档智能选贡 / 还贡）。
 *
 * 多核：每副（两局）作为独立任务分发给 N 个 worker 线程（默认 8）并行跑，
 * 主线程按 (dealIndex, roundIndex) 合并 → 与串行逐局结果完全一致，只缩短墙钟时间。
 *
 * 可用环境变量（默认即正式基准口径）：
 * - MASTER_DUEL_DEALS：副数（默认 50 → 100 局；冒烟可设 2）
 * - MASTER_DUEL_WORKERS：并行 worker 线程数（默认 8；≤1 = 主线程串行）
 * - MASTER_ENCODER_SENTINEL：新旧大师编码口径（三态）：1 = 哨兵（恰好 1 次 PASS → 全 -1）；
 *   0 = 满血（全 0）；缺省 = 跟随 DanZeroEncoder 全局开关（当前默认 true = 哨兵，D1 之后）。
 *   旧大师用 MASTER_OLD_ENCODER_SENTINEL 控制（同样的三态；缺省跟随全局）。
 * - MASTER_SEARCH_TIER / MASTER_SEARCH_TRIGGER：新大师档位与触发模式（默认 balanced / tactical）
 * - MASTER_DUEL_OLD_VS_OLD：1 = 改为「旧大师（哨兵）vs 旧大师（全 0）」的口径影响评估（D1 前置），
 *   两侧都是纯 argmax（无搜索），南/北=哨兵、东/西=全 0
 * - MASTER_SEARCH_BUDGET_MS / MASTER_SEARCH_NODE_BUDGET / MASTER_SEARCH_SAMPLES / MASTER_SEARCH_DEPTH /
 *   MASTER_SEARCH_TERMINAL_WEIGHT：可选参数覆盖
 *   （提示：budgetMs 按墙钟截断 → 结果有轻微运行间抖动；若要确定性复现，可把 MASTER_SEARCH_BUDGET_MS 设很大、
 *    用 MASTER_SEARCH_NODE_BUDGET 作固定节点预算，例如 BUDGET_MS=1000000000 NODE_BUDGET=12）
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/masterDuelBenchmark.test.ts
 */
import { describe, expect, it } from 'vitest';
import { getUseMinusOneForPassOnly } from '../../src/core/ai_danzero/DanZeroEncoder';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroDepthTier,
  DanZeroSearchParameters,
  DanZeroTriggerMode,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import {
  DEAL_SEED_BASE,
  ROUND_MATCHUPS,
  describeStats,
  formatProbeSummary,
  formatRefereeSummary,
  formatViolations,
  summarizeOutcomes,
} from './duelCore';
import type { DuelConfig } from './duelCore';
import { runDuelParallel } from './duelParallel';

function envNumber(name: string): number | undefined {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return undefined;
  const value = Number(raw);
  return Number.isFinite(value) ? value : undefined;
}

/** 副数（默认 50 副 × 2 = 100 局） */
const DEAL_COUNT = envNumber('MASTER_DUEL_DEALS') ?? 50;
/** 并行 worker 线程数（默认 8；≤1 走主线程串行） */
const WORKERS = envNumber('MASTER_DUEL_WORKERS') ?? 8;
/** 新大师编码口径（三态）：1 = 哨兵；0 = 满血（全 0）；缺省 = 跟随全局开关 */
const NEW_SENTINEL_ENV = envNumber('MASTER_ENCODER_SENTINEL');
const USE_SENTINEL = NEW_SENTINEL_ENV === undefined ? undefined : NEW_SENTINEL_ENV === 1;
/** 旧大师编码口径（三态）：1 = 哨兵；0 = 满血（全 0）；缺省 = 跟随全局开关 */
const OLD_SENTINEL_ENV = envNumber('MASTER_OLD_ENCODER_SENTINEL');
const OLD_USE_SENTINEL =
  OLD_SENTINEL_ENV === undefined ? undefined : OLD_SENTINEL_ENV === 1;
/** 1 = 旧大师（哨兵）vs 旧大师（全 0）的口径影响评估（D1 前置）；两侧都无搜索 */
const OLD_VS_OLD = envNumber('MASTER_DUEL_OLD_VS_OLD') === 1;
/** E2：是否收集搜索探针（默认开；0 = 关） */
const COLLECT_PROBE = envNumber('MASTER_E2_PROBE') !== 0;
/** E2：改判裁判每局最多样本数（缺省 0 = 关闭） */
const REFEREE_MAX = envNumber('MASTER_REFEREE_MAX') ?? 0;
/** E2：改判裁判每隔几副开一次（缺省 1 = 每副） */
const REFEREE_EVERY = envNumber('MASTER_REFEREE_EVERY') ?? 1;
const ARM_LABELS = OLD_VS_OLD
  ? { first: '旧大师·哨兵口径（南/北侧）', second: '旧大师·全0口径（东/西侧）' }
  : { first: '新大师（DanZero+树搜索）', second: '旧大师（纯 DanZero）' };
const NEW_MASTER_TIER = (process.env.MASTER_SEARCH_TIER ?? 'balanced') as DanZeroDepthTier;
const NEW_MASTER_TRIGGER = (process.env.MASTER_SEARCH_TRIGGER ?? 'tactical') as DanZeroTriggerMode;

/** 可选搜索参数覆盖（冒烟 / 可行性实验用；默认不覆盖，使用档位默认值） */
const PARAM_OVERRIDES: Partial<DanZeroSearchParameters> = {};
const budgetOverride = envNumber('MASTER_SEARCH_BUDGET_MS');
const nodeBudgetOverride = envNumber('MASTER_SEARCH_NODE_BUDGET');
const samplesOverride = envNumber('MASTER_SEARCH_SAMPLES');
const depthOverride = envNumber('MASTER_SEARCH_DEPTH');
const terminalWeightOverride = envNumber('MASTER_SEARCH_TERMINAL_WEIGHT');
if (budgetOverride !== undefined) PARAM_OVERRIDES.budgetMs = budgetOverride;
if (nodeBudgetOverride !== undefined) PARAM_OVERRIDES.nodeBudget = nodeBudgetOverride;
if (samplesOverride !== undefined) PARAM_OVERRIDES.samples = samplesOverride;
if (depthOverride !== undefined) PARAM_OVERRIDES.depth = depthOverride;
if (terminalWeightOverride !== undefined) {
  PARAM_OVERRIDES.terminalUpgradeWeight = terminalWeightOverride;
}
const HAS_PARAM_OVERRIDES = Object.keys(PARAM_OVERRIDES).length > 0;
const NEW_MASTER_PARAMS: DanZeroSearchParameters | undefined = HAS_PARAM_OVERRIDES
  ? // 带 env 覆盖时保持 6.5 前确定性口径（关闭行预算与 rollout 层），历史命令/基线可复现
    {
      ...searchParametersForTier(NEW_MASTER_TIER),
      rowBudget: undefined,
      rolloutTotalCards: undefined,
      ...PARAM_OVERRIDES,
    }
  : undefined;

describe('百局复式对决：合体新大师（DanZero+树搜索） VS 旧大师（纯 10ms DanZero）', () => {
  it('输出胜率 / 95% CI / 平均每局净升级分 / 单步耗时 / 违规行为体检', async () => {
    const config: DuelConfig = {
      dealCount: DEAL_COUNT,
      seedBase: DEAL_SEED_BASE,
      newMasterTier: NEW_MASTER_TIER,
      newMasterTrigger: NEW_MASTER_TRIGGER,
      newMasterParams: NEW_MASTER_PARAMS,
      newMasterUseMinusOneForPassOnly: USE_SENTINEL,
      oldMasterUseMinusOneForPassOnly: OLD_USE_SENTINEL,
      oldVsOld: OLD_VS_OLD
        ? { firstUseMinusOneForPassOnly: true, secondUseMinusOneForPassOnly: false }
        : undefined,
      collectProbe: COLLECT_PROBE,
      refereeMaxPerGame: REFEREE_MAX,
      refereeEveryNthDeal: REFEREE_EVERY,
    };
    const globalEncoderText = `跟随全局默认（当前 ${getUseMinusOneForPassOnly() ? '哨兵' : '满血 全 0'}）`;
    const encoderLabel =
      USE_SENTINEL === undefined
        ? globalEncoderText
        : USE_SENTINEL
          ? '哨兵（恰好 1 次 PASS → 全 -1）'
          : '满血（只 PASS 过 → 全 0）';
    const oldEncoderLabel =
      OLD_USE_SENTINEL === undefined
        ? globalEncoderText
        : OLD_USE_SENTINEL
          ? '哨兵（恰好 1 次 PASS → 全 -1）'
          : '满血（只 PASS 过 → 全 0）';
    console.log(
      OLD_VS_OLD
        ? [
            '【启动】旧大师：哨兵口径 VS 全0口径（D1 口径影响评估）',
            `  对局规模：${config.dealCount} 副 × 2 对调座位 = ${config.dealCount * 2} 局`,
            `  并行执行：worker 线程 ${WORKERS} 个（各局独立，结果与串行逐局一致）`,
            '  两侧均为 DanZeroAgent（纯 argmax，无搜索）：南/北=哨兵（恰好 1 次 PASS → 全 -1），东/西=满血（只 PASS 过 → 全 0）',
          ].join('\n')
        : [
            '【启动】百局复式对决',
            `  对局规模：${config.dealCount} 副 × 2 对调座位 = ${config.dealCount * 2} 局`,
            `  并行执行：worker 线程 ${WORKERS} 个（各局独立，结果与串行逐局一致）`,
            `  新大师：tier=${NEW_MASTER_TIER} / trigger=${NEW_MASTER_TRIGGER} / 编码口径=${encoderLabel}${
              HAS_PARAM_OVERRIDES ? ` / 参数覆盖=${JSON.stringify(PARAM_OVERRIDES)}` : ''
            }`,
            `  旧大师：DanZeroAgent（纯 argmax）/ 编码口径=${oldEncoderLabel}`,
          ].join('\n'),
    );

    const startedAt = performance.now();
    const outcomes = await runDuelParallel(config, WORKERS);
    const elapsedSec = ((performance.now() - startedAt) / 1000).toFixed(1);
    const { perRound, total, newViolations, oldViolations, probe, referee } =
      summarizeOutcomes(outcomes);

    console.log(
      [
        OLD_VS_OLD
          ? '================ 旧大师：哨兵口径 VS 全0口径（D1 口径影响评估） ================'
          : '================ 百局复式对决：合体新大师 VS 旧大师 ================',
        OLD_VS_OLD
          ? `配置：两侧 DanZeroAgent（纯 argmax）；南/北=哨兵，东/西=全0；${config.dealCount} 副 × 2 对调座位 = ${total.games} 局；并行 worker=${WORKERS}`
          : `配置：新大师 tier=${NEW_MASTER_TIER} / trigger=${NEW_MASTER_TRIGGER} / 编码口径=${encoderLabel}；${config.dealCount} 副 × 2 对调座位 = ${total.games} 局；并行 worker=${WORKERS}`,
        ...ROUND_MATCHUPS.map((matchup, index) =>
          describeStats(OLD_VS_OLD ? (index === 0 ? '第一轮：南/北=哨兵 vs 东/西=全0' : '第二轮：南/北=全0 vs 东/西=哨兵') : matchup.label, perRound[index], ARM_LABELS),
        ),
        describeStats(`总计（${config.dealCount} 副 × 2 对调座位）`, total, ARM_LABELS),
        formatViolations(total.games, newViolations, oldViolations, ARM_LABELS),
        ...(OLD_VS_OLD ? [] : [formatProbeSummary(probe)]),
        ...(OLD_VS_OLD ? [] : [formatRefereeSummary(referee)]),
        `全场墙钟耗时：${elapsedSec} s（${
          WORKERS > 1 ? `${WORKERS} 个 worker 线程并行；单步耗时在并发下测得，仅作相对比较` : '主线程串行（worker=1）'
        }）`,
      ].join('\n'),
    );

    expect(total.games).toBe(config.dealCount * 2);
    expect(total.newMaster.wins + total.oldMaster.wins).toBe(total.games);
    expect(total.newMaster.decisionCalls).toBeGreaterThan(0);
    expect(total.oldMaster.decisionCalls).toBeGreaterThan(0);
  }, 1_800_000);
});
