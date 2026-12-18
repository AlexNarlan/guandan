import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    // 规则引擎是纯 TypeScript 逻辑，不依赖浏览器 DOM
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
