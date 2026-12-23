/// <reference types="node" />
/**
 * 哨兵诊断入口（Vitest 包装）：调用 scripts/ai_danzero/diagnoseSentinel.ts 的
 * 触发比例 / 时机统计与单变量 A/B 复测，并打印可读报告。
 *
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts diagnoseSentinel
 */
import { describe, expect, it } from 'vitest';
import { AB_DEAL_COUNT, formatDiagnosisReport, runSentinelDiagnosis } from './diagnoseSentinel';

describe('DanZero「恰好 1 次 PASS → 全 -1 哨兵」触发统计 + 单变量 A/B 复测', () => {
  it('输出触发比例 / 时机分布与前 5 次详情，并对照 A（全 0）与 B（次数相关哨兵）胜率', () => {
    const output = runSentinelDiagnosis();
    console.log(formatDiagnosisReport(output));
    expect(output.diagnostics.games).toBeGreaterThanOrEqual(10);
    expect(output.diagnostics.decisions).toBeGreaterThan(0);
    expect(output.variantA.games).toBe(AB_DEAL_COUNT * 2);
    expect(output.variantB.games).toBe(AB_DEAL_COUNT * 2);
    expect(output.variantA.useMinusOneForPassOnly).toBe(false);
    expect(output.variantB.useMinusOneForPassOnly).toBe(true);
  }, 1_800_000);
});
