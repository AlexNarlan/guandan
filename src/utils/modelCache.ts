/**
 * DanZero 权重离线持久缓存（IndexedDB 本地缓存）
 *
 * 目标：根治手机端 / 弱网下「等待装载」的问题——
 * - 网页加载时后台静默拉取 models/danzero_weights.bin；
 * - 成功后写入浏览器 IndexedDB；下次打开（哪怕离线）从本地秒级读入，不再耗费网络流量；
 * - 加载失败提供【重试】入口，就绪前由上层自动回退困难档，绝不无限假死。
 *
 * 设计约束：
 * - 0 依赖，只用标准 Web API（fetch / indexedDB / Blob）；
 * - 环境无关纯逻辑 + 可注入的存储 provider：浏览器用 IndexedDB 实现，
 *   Node 单测可注入内存版假 store，验证「缓存命中 → 免网络」「未命中 → 拉取并回写」。
 * - 权重体积校验：字节数必须等于 DANZERO_WEIGHT_SIZE（5,367,812 字节）。
 *
 * 用法（浏览器）：
 *   const controller = createModelCacheController(DANZERO_WEIGHT_URL);
 *   controller.subscribe((status) => render(status)); // [加载中] / [已就绪 5.4MB] / [失败·重试]
 *   controller.load();           // 立即静默加载（缓存命中不发起网络请求）
 *   controller.retry();          // 手动【重试】
 */

import { DANZERO_TOTAL_BYTES } from '../core/ai_danzero/DanZeroModel';

/** 权重文件字节数（64k 进位显示时约 5.4MB） */
export const DANZERO_WEIGHT_SIZE = DANZERO_TOTAL_BYTES;

/** 默认权重相对站点根路径（Vite 基路径由调用方按 BASE_URL 拼出完整 URL） */
export const DANZERO_MODEL_URL = 'models/danzero_weights.bin';

/** IndexedDB 数据库 / 对象仓库 / 键 */
export const MODEL_CACHE_DB = 'guandan-model-cache';
export const MODEL_CACHE_STORE = 'blobs';
export const MODEL_CACHE_KEY = 'danzero-weights-v1';

/** 简洁的持久化存储抽象（浏览器 = IndexedDB；测试 = 内存假实现） */
export interface CacheStore {
  readonly available: boolean;
  /** 命中返回 ArrayBuffer；未命中或读取失败返回 null */
  get(key: string): Promise<ArrayBuffer | null>;
  put(key: string, data: ArrayBuffer): Promise<void>;
  clear(key: string): Promise<void>;
}

/** IndexedDB 是否在本环境可用（Node 单测 / 旧浏览器返回 false） */
export function isIndexedDBSupported(): boolean {
  if (typeof indexedDB === 'undefined') return false;
  if (typeof indexedDB.open !== 'function') return false;
  return true;
}

function openDatabase(dbName: string, storeName: string, version: number): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(dbName, version);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(storeName)) {
        db.createObjectStore(storeName);
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('modelCache: 打开 IndexedDB 失败'));
  });
}

/** 事务包装：idb 回调风格 → Promise */
function transactionResult<T>(
  transaction: IDBTransaction,
  makeValue: () => T,
  onError: Error,
): Promise<T> {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve(makeValue());
    transaction.onabort = () => reject(transaction.error ?? onError);
    transaction.onerror = () => reject(transaction.error ?? onError);
  });
}

/**
 * 基于 IndexedDB 的 CacheStore。
 * - 数据以 ArrayBuffer 存 Blob 对象（大型二进制最省内存、可结构化克隆）；
 * - 单键单值，版本号固定为 1；不存在/环境不支持时 available=false。
 */
export function createIndexedDBCacheStore(
  dbName = MODEL_CACHE_DB,
  storeName = MODEL_CACHE_STORE,
  version = 1,
): CacheStore {
  if (!isIndexedDBSupported()) {
    return { available: false, get: async () => null, put: async () => {}, clear: async () => {} };
  }
  let opened: Promise<IDBDatabase> | null = null;
  const db = (): Promise<IDBDatabase> => {
    opened ??= openDatabase(dbName, storeName, version);
    return opened;
  };
  return {
    available: true,
    async get(key) {
      const database = await db();
      return new Promise((resolve, reject) => {
        const tx = database.transaction(storeName, 'readonly');
        const request = tx.objectStore(storeName).get(key);
        request.onsuccess = () => {
          const value = request.result;
          if (value === undefined || value === null) {
            resolve(null);
            return;
          }
          if (value instanceof ArrayBuffer) {
            resolve(value);
            return;
          }
          // 浏览器会把 ArrayBuffer 存成 Blob，读取时还原。
          const bytes = (value as unknown as { size?: number }).size;
          const blob =
            typeof Blob !== 'undefined' && value instanceof Blob ? (value as Blob) : null;
          if (blob !== null) {
            void blob.arrayBuffer().then(resolve, reject);
            return;
          }
          resolve(bytes === undefined ? null : new ArrayBuffer(0));
        };
        request.onerror = () => reject(request.error ?? new Error('modelCache: 读缓存失败'));
      });
    },
    async put(key, data) {
      const database = await db();
      const tx = database.transaction(storeName, 'readwrite');
      tx.objectStore(storeName).put(data, key);
      await transactionResult(
        tx,
        () => {},
        new Error('modelCache: 写缓存失败'),
      );
    },
    async clear(key) {
      const database = await db();
      const tx = database.transaction(storeName, 'readwrite');
      tx.objectStore(storeName).delete(key);
      await transactionResult(
        tx,
        () => {},
        new Error('modelCache: 清缓存失败'),
      );
    },
  };
}

/** 注入式存储 source：测试替换为内存版实现 */
export type CacheStoreSource = () => CacheStore;

/** 默认取 IndexedDB 实现（Node 测试环境下为不可用 store） */
const defaultStore: CacheStoreSource = () => createIndexedDBCacheStore();

/** 测试注入点：把缓存读写重定向到假 store（Node 下 IndexedDB 不可用） */
let storeSource: CacheStoreSource = defaultStore;
export function setCacheStoreForTest(source: CacheStoreSource): void {
  storeSource = source;
}
export function getCacheStore(): CacheStore {
  return storeSource();
}

/** 权重字节数有效性校验：必须恰好等于模型期望的字节数（无文件头） */
export function isValidWeightBuffer(buffer: ArrayBuffer): boolean {
  return buffer.byteLength === DANZERO_WEIGHT_SIZE;
}

/** 人类可读体积（≈5.4MB） */
export function formatBytes(bytes: number): string {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)}MB`
    : bytes >= 1024
      ? `${(bytes / 1024).toFixed(1)}KB`
      : `${bytes}B`;
}

/**
 * 加载权重字节：优先缓存命中，未命中再从 URL 拉取并回写缓存。
 * - 命中：不发起任何网络请求，直接返回缓存 ArrayBuffer；
 * - 未命中：fetch → arrayBuffer → 体积校验 → 写入缓存；
 * - 校验不通过或拉取失败 → 抛 Error（上层展示失败态并提供【重试】）。
 */
export async function loadWeightBuffer(
  url: string,
  store: CacheStore = getCacheStore(),
): Promise<ArrayBuffer> {
  const fromCache = await store.get(MODEL_CACHE_KEY);
  if (fromCache !== null && isValidWeightBuffer(fromCache)) {
    return fromCache;
  }
  if (store.available && fromCache !== null && !isValidWeightBuffer(fromCache)) {
    await store.clear(MODEL_CACHE_KEY); // 缓存损坏：清掉，避免反复命中坏数据
  }
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`modelCache: 权重下载失败（HTTP ${response.status}，${url}）`);
  }
  const buffer = await response.arrayBuffer();
  if (!isValidWeightBuffer(buffer)) {
    throw new Error(
      `modelCache: 权重字节数异常（期望 ${DANZERO_WEIGHT_SIZE}，实际 ${buffer.byteLength}）`,
    );
  }
  if (store.available) {
    try {
      await store.put(MODEL_CACHE_KEY, buffer);
    } catch {
      // 写缓存失败不影响本次使用（仅失去离线加速能力）
    }
  }
  return buffer;
}

/**
 * 加载状态（供 UI 展示）：
 * - idle：尚未开始（可视为「未请求」）；
 * - loading：加载中（可带尝试次数）；
 * - ready：已就绪（含缓存命中 / 网络拉取两种来源）；
 * - error：加载失败（可重试，就绪前上层已回退困难档）。
 */
export type ModelLoadState = 'idle' | 'loading' | 'ready' | 'error';

/** 权重就绪来源：缓存命中（离线秒读） / 网络拉取（首次下载） */
export type ModelLoadSource = 'cache' | 'network';

export interface ModelCacheStatus {
  readonly state: ModelLoadState;
  /** ready 时的字节数；其他状态为 0 */
  readonly sizeBytes: number;
  /** 就绪来源（cache=缓存命中免网络；network=本次下载） */
  readonly source: ModelLoadSource | null;
  /** loading 阶段的尝试次数或 error 阶段的失败信息标记 */
  readonly attempt: number;
  /** 失败时的错误信息 */
  readonly error: string | null;
}

const IDLE_STATUS: ModelCacheStatus = {
  state: 'idle',
  sizeBytes: 0,
  source: null,
  attempt: 0,
  error: null,
};

/**
 * 加载控制器：驱动单次「缓存 → 拉取 → 回写」流程，并向订阅者通报状态。
 * 订阅者可在错误时触发 retry()。就绪前上层应保持回退策略，绝不阻塞界面。
 */
export class ModelCacheController {
  private readonly url: string;
  private readonly store: CacheStore;
  private statusValue: ModelCacheStatus = IDLE_STATUS;
  private readonly listeners = new Set<(status: ModelCacheStatus) => void>();
  private running: Promise<boolean> | null = null;

  constructor(url: string, store: CacheStore = getCacheStore()) {
    this.url = url;
    this.store = store;
  }

  /** 当前状态快照 */
  get status(): ModelCacheStatus {
    return this.statusValue;
  }

  /** 是否已就绪 */
  get ready(): boolean {
    return this.statusValue.state === 'ready';
  }

  /** 订阅状态变化；返回取消函数 */
  subscribe(listener: (status: ModelCacheStatus) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** 立即加载（幂等）：进行中直接返回同一 Promise，避免并发重复下载 */
  load(): Promise<boolean> {
    if (this.running !== null) return this.running;
    this.running = this.performLoad(1);
    void this.running.finally(() => {
      this.running = null;
    });
    return this.running;
  }

  /** 手动【重试】：清空失败态后重新加载 */
  retry(): Promise<boolean> {
    if (this.running !== null) return this.running;
    if (this.statusValue.state === 'ready') return Promise.resolve(true);
    return this.load();
  }

  /** 清空状态（可再触发 load 重新开始） */
  reset(): void {
    this.running = null;
    this.setStatus(IDLE_STATUS);
  }

  private async performLoad(attempt: number): Promise<boolean> {
    this.setStatus({ state: 'loading', sizeBytes: 0, source: null, attempt, error: null });
    let cached = false;
    if (this.store.available) {
      try {
        const existing = await this.store.get(MODEL_CACHE_KEY);
        if (existing !== null && isValidWeightBuffer(existing)) cached = true;
      } catch {
        // 缓存读失败按「未命中」处理，继续走网络
      }
    }
    try {
      const buffer = await loadWeightBuffer(this.url, this.store);
      this.setStatus({
        state: 'ready',
        sizeBytes: buffer.byteLength,
        source: cached ? 'cache' : 'network',
        attempt,
        error: null,
      });
      return true;
    } catch (error) {
      this.setStatus({
        state: 'error',
        sizeBytes: 0,
        source: null,
        attempt,
        error: error instanceof Error ? error.message : String(error),
      });
      return false;
    }
  }

  private setStatus(status: ModelCacheStatus): void {
    this.statusValue = status;
    for (const listener of this.listeners) listener(status);
  }
}

/** 便捷工厂：创建绑定到默认权重 URL 的控制器 */
export function createModelCacheController(
  url: string,
  store: CacheStore = getCacheStore(),
): ModelCacheController {
  return new ModelCacheController(url, store);
}
