import { defineConfig } from 'vitest/config';

/**
 * DanZero 独立 benchmark 配置：只跑 scripts/ai_danzero 下的对抗赛基准（不进常规 npm test，
 * 避免 100 局复式对抗拖慢日常单测）。
 * 用法：npx vitest run --config vitest.ai-danzero-benchmark.config.ts
 */
export default defineConfig({
  test: {
    environment: 'node',
    include: ['scripts/ai_danzero/**/*.test.ts'],
    testTimeout: 1_800_000,
    hookTimeout: 1_800_000,
  },
});
