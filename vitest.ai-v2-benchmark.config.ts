import { defineConfig } from 'vitest/config';

/**
 * AI v2 独立 benchmark 配置：只跑 scripts/ai-v2 下的验收基准（不进常规 npm test，
 * 避免 400 副牌复盘 / 500 局自对弈这类重基准拖慢日常单测）。
 * 用法：npx vitest run --config vitest.ai-v2-benchmark.config.ts
 */
export default defineConfig({
  test: {
    environment: 'node',
    include: ['scripts/ai-v2/**/*.test.ts'],
    testTimeout: 1_800_000,
    hookTimeout: 1_800_000,
  },
});
