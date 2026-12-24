/**
 * modelCache 单测：本地缓存读写 + 命中免网络 + 拉取回写 + 损坏清理 + 加载状态控制器。
 * Node 环境下无 IndexedDB，用可注入的内存版 CacheStore 与伪造 fetch 验证纯逻辑。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  createIndexedDBCacheStore,
  DANZERO_WEIGHT_SIZE,
  formatBytes,
  isValidWeightBuffer,
  loadWeightBuffer,
  MODEL_CACHE_KEY,
  ModelCacheController,
  setCacheStoreForTest,
} from './modelCache';
import type { CacheStore } from './modelCache';

function inMemoryStore(values: readonly [string, ArrayBuffer][] = []): {
  store: CacheStore;
  map: Map<string, ArrayBuffer>;
} {
  const map = new Map<string, ArrayBuffer>(values);
  const store: CacheStore = {
    available: true,
    async get(key) {
      const value = map.get(key);
      return value === undefined ? null : value;
    },
    async put(key, data) {
      map.set(key, data.slice(0));
    },
    async clear(key) {
      map.delete(key);
    },
  };
  return { store, map };
}

const GOOD = (): ArrayBuffer => new ArrayBuffer(DANZERO_WEIGHT_SIZE);
const BAD = (): ArrayBuffer => new ArrayBuffer(DANZERO_WEIGHT_SIZE - 1);

function goodResponse(buffer: ArrayBuffer): Response {
  return { ok: true, status: 200, arrayBuffer: async () => buffer } as unknown as Response;
}
const badResponse: Response = { ok: false, status: 404 } as unknown as Response;

function stubFetch(impl: () => Promise<Response>): void {
  vi.stubGlobal('fetch', impl);
}

afterEach(() => {
  vi.unstubAllGlobals();
  setCacheStoreForTest(() => createIndexedDBCacheStore());
  vi.restoreAllMocks();
});

describe('权重体积校验与基础', () => {
  it('isValidWeightBuffer 恰好等于模型字节数才有效', () => {
    expect(isValidWeightBuffer(GOOD())).toBe(true);
    expect(isValidWeightBuffer(BAD())).toBe(false);
    expect(isValidWeightBuffer(new ArrayBuffer(DANZERO_WEIGHT_SIZE + 1))).toBe(false);
  });

  it('formatBytes 人类可读', () => {
    expect(formatBytes(DANZERO_WEIGHT_SIZE)).toContain('MB');
    expect(formatBytes(1024)).toBe('1.0KB');
  });
});

describe('loadWeightBuffer：命中免网络 / 未命中拉取回写 / 损坏清理', () => {
  it('命中有效缓存：不发起网络请求，直接返回缓存', async () => {
    const key = MODEL_CACHE_KEY;
    const { store, map } = inMemoryStore([[key, GOOD()]]);
    const fetchSpy = vi.fn(async () => goodResponse(GOOD()));
    stubFetch(fetchSpy);

    const buffer = await loadWeightBuffer('models/danzero_weights.bin', store);
    expect(buffer.byteLength).toBe(DANZERO_WEIGHT_SIZE);
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(map.has(key)).toBe(true);
  });

  it('未命中：拉取成功后写入缓存', async () => {
    const { store, map } = inMemoryStore();
    const good = GOOD();
    stubFetch(async () => goodResponse(good));

    const buffer = await loadWeightBuffer('models/danzero_weights.bin', store);
    expect(buffer).toBe(good);
    expect(map.has(MODEL_CACHE_KEY)).toBe(true);
  });

  it('缓存损坏：先清理再用好数据拉取替换', async () => {
    const { store, map } = inMemoryStore([[MODEL_CACHE_KEY, BAD()]]);
    const good = GOOD();
    stubFetch(async () => goodResponse(good));

    const buffer = await loadWeightBuffer('models/danzero_weights.bin', store);
    expect(buffer.byteLength).toBe(DANZERO_WEIGHT_SIZE);
    expect(map.get(MODEL_CACHE_KEY)?.byteLength).toBe(DANZERO_WEIGHT_SIZE);
  });

  it('拉取失败：抛出错误', async () => {
    const { store } = inMemoryStore();
    stubFetch(async () => badResponse);
    await expect(loadWeightBuffer('models/danzero_weights.bin', store)).rejects.toThrow(
      /HTTP 404/,
    );
  });

  it('体积校验不通过：抛出错误且不回写坏数据', async () => {
    const { store, map } = inMemoryStore();
    const bad = BAD();
    stubFetch(async () => goodResponse(bad));
    await expect(loadWeightBuffer('models/danzero_weights.bin', store)).rejects.toThrow(
      /字节数异常/,
    );
    expect(map.has(MODEL_CACHE_KEY)).toBe(false);
  });
});

describe('ModelCacheController：加载状态与重试', () => {
  it('缓存命中 → 就绪且来源为 cache', async () => {
    const { store } = inMemoryStore([[MODEL_CACHE_KEY, GOOD()]]);
    stubFetch(async () => goodResponse(GOOD()));
    const controller = new ModelCacheController('models/danzero_weights.bin', store);
    const states: string[] = [];
    controller.subscribe((s) => states.push(s.state));

    const ok = await controller.load();
    expect(ok).toBe(true);
    expect(controller.status.state).toBe('ready');
    expect(controller.status.source).toBe('cache');
    expect(controller.status.sizeBytes).toBe(DANZERO_WEIGHT_SIZE);
    expect(states).toContain('loading');
    expect(states).toContain('ready');
  });

  it('首次拉取失败 → error；重试成功后 ready', async () => {
    const { store } = inMemoryStore();
    let attempts = 0;
    stubFetch(async () => {
      attempts += 1;
      return attempts === 1 ? badResponse : goodResponse(GOOD());
    });
    const controller = new ModelCacheController('models/danzero_weights.bin', store);

    const first = await controller.load();
    expect(first).toBe(false);
    expect(controller.status.state).toBe('error');
    expect(controller.status.error).toMatch(/HTTP 404/);

    const retried = await controller.retry();
    expect(retried).toBe(true);
    expect(controller.status.state).toBe('ready');
    expect(controller.status.source).toBe('network');
  });

  it('幂等：进行中重复 load 返回同一 Promise，不并发双下', async () => {
    const { store } = inMemoryStore();
    let calls = 0;
    stubFetch(async () => {
      calls += 1;
      return goodResponse(GOOD());
    });
    const controller = new ModelCacheController('models/danzero_weights.bin', store);
    const p1 = controller.load();
    const p2 = controller.load();
    await Promise.all([p1, p2]);
    expect(calls).toBe(1);
  });
});
