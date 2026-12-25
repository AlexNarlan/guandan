/**
 * 线上（浏览器）「新大师」资源装载：权重字节 + WASM SIMD 内核（失败自动回退 JS 后端）。
 *
 * 设计要点（线上接入守卫）：
 * - 权重可由调用方注入加载器（App 走 IndexedDB 缓存 loadWeightBuffer）；缺省 fetch；
 * - WASM 内核走 `DanZeroWasmKernel.instantiateAsync`（异步编译，不阻塞主线程）；
 *   任何失败（fetch 失败 / 编译失败 / 无 WebAssembly / 校验不过）都回退纯 JS 模型，绝不抛错中断；
 * - 返回 {@link OnlineMasterAssets}：主线程 model（wasm 或 js）、原始权重字节（供 WorkerPool 下发）
 *   与内核字节（非空时 worker 也可用 wasm 内核）；`backend` 字段供 UI 显示实际生效后端；
 * - 本模块不依赖 DOM/React，便于 Node 单测注入假 fetch/加载器。
 */

import { DanZeroModel } from './DanZeroModel';
import type { DanZeroModelBackend } from './DanZeroModel';
import { DanZeroWasmKernel } from './wasm/kernel';

/** fetch 的最小结构化响应（便于单测注入） */
export interface FetchResponseLike {
  readonly ok: boolean;
  readonly status: number;
  arrayBuffer(): Promise<ArrayBuffer>;
}

export type FetchLike = (url: string) => Promise<FetchResponseLike>;

export interface OnlineMasterAssets {
  /** 主线程推理模型（backend 为 'wasm' 或回退的 'js'） */
  readonly model: DanZeroModel;
  /** 权重原始字节（供 WorkerPool 一次性下发给 worker 复制） */
  readonly weightBuffer: ArrayBuffer;
  /** 主线程实际生效的推理后端 */
  readonly backend: DanZeroModelBackend;
  /** WASM 内核字节（回退 js 时为 null；非空时 WorkerPool 的 worker 也走 wasm 内核） */
  readonly kernelBytes: ArrayBuffer | null;
}

export interface LoadOnlineMasterOptions {
  readonly weightsUrl: string;
  /** WASM 内核 URL；不提供或环境无 WebAssembly 时直接用 JS 后端 */
  readonly kernelUrl?: string;
  /** 自定义权重加载器（例如 IndexedDB 缓存的 loadWeightBuffer）；缺省 fetch(weightsUrl) */
  readonly loadWeights?: (url: string) => Promise<ArrayBuffer>;
  /** 自定义内核加载器（测试可注入；缺省 fetch(kernelUrl)） */
  readonly loadKernel?: (url: string) => Promise<ArrayBuffer>;
  /** 自定义 fetch（测试可注入） */
  readonly fetchImpl?: FetchLike;
}

async function fetchArrayBuffer(url: string, fetchImpl: FetchLike): Promise<ArrayBuffer> {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}（${url}）`);
  }
  return response.arrayBuffer();
}

/** 加载权重 + 尝试挂载 WASM 内核；内核任何失败都回退 JS 后端（不抛错） */
export async function loadOnlineMasterAssets(
  options: LoadOnlineMasterOptions,
): Promise<OnlineMasterAssets> {
  const fetchImpl: FetchLike =
    options.fetchImpl ?? ((url: string) => fetch(url) as unknown as Promise<FetchResponseLike>);
  const weightBuffer = options.loadWeights
    ? await options.loadWeights(options.weightsUrl)
    : await fetchArrayBuffer(options.weightsUrl, fetchImpl);

  if (options.kernelUrl !== undefined && typeof WebAssembly !== 'undefined') {
    try {
      const kernelBytes = options.loadKernel
        ? await options.loadKernel(options.kernelUrl)
        : await fetchArrayBuffer(options.kernelUrl, fetchImpl);
      // 内核实例化可能持有/拷贝字节：传副本给内核，原字节留给 WorkerPool 下发
      const kernel = await DanZeroWasmKernel.instantiateAsync(kernelBytes.slice(0), weightBuffer);
      const model = new DanZeroModel(weightBuffer, { backend: 'wasm', wasmKernel: kernel });
      if (model.backend === 'wasm') {
        return { model, weightBuffer, backend: 'wasm', kernelBytes };
      }
    } catch (error) {
      console.warn('新大师 WASM 内核不可用，回退 JS 后端：', error);
    }
  }
  const model = new DanZeroModel(weightBuffer);
  return { model, weightBuffer, backend: model.backend, kernelBytes: null };
}

/**
 * 线上默认并发核数：逻辑核数 ≥ 4 时用 2 核（留出主线程与浏览器渲染余量），否则 1 核。
 * WorkerPool 会自动把 1 核降级为主线程内联（不 spawn Worker）。
 */
export function pickOnlineCoreCount(hardwareConcurrency?: number): number {
  const cores =
    hardwareConcurrency ??
    (typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : undefined) ??
    4;
  return cores >= 4 ? 2 : 1;
}
