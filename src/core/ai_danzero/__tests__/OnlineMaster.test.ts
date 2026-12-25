/// <reference types="node" />
/**
 * 线上接入单测：新大师资源装载（权重 + WASM 内核 / 失败回退 JS）与线上默认核数。
 * 用真实权重 / 内核文件 + 注入式 fetch / 加载器，不依赖浏览器/DOM。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DANZERO_TOTAL_BYTES } from '../DanZeroModel';
import { loadOnlineMasterAssets, pickOnlineCoreCount } from '../onlineMaster';
import type { FetchLike } from '../onlineMaster';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const WEIGHTS_BYTES = Uint8Array.from(readFileSync(WEIGHTS_PATH));
const KERNEL_BYTES = Uint8Array.from(readFileSync(KERNEL_PATH));

function bytesToArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

function fakeFetch(
  routes: Record<string, () => ArrayBuffer | Promise<ArrayBuffer>>,
): FetchLike {
  return async (url) => {
    const producer = routes[url];
    if (!producer) {
      return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
    }
    return { ok: true, status: 200, arrayBuffer: async () => producer() };
  };
}

describe('onlineMaster — 新大师线上资源装载（WASM 优先 / 失败回退 JS）', () => {
  it('权重 + 内核均可加载 → backend=wasm，返回内核字节，主线程模型可前向', async () => {
    const assets = await loadOnlineMasterAssets({
      weightsUrl: '/weights.bin',
      kernelUrl: '/kernel.wasm',
      loadWeights: async () => bytesToArrayBuffer(WEIGHTS_BYTES),
      fetchImpl: fakeFetch({ '/kernel.wasm': () => bytesToArrayBuffer(KERNEL_BYTES) }),
    });
    expect(assets.backend).toBe('wasm');
    expect(assets.model.backend).toBe('wasm');
    expect(assets.weightBuffer.byteLength).toBe(DANZERO_TOTAL_BYTES);
    expect(assets.kernelBytes).not.toBeNull();
    expect(assets.kernelBytes?.byteLength).toBe(KERNEL_BYTES.byteLength);
    const q = assets.model.predict(new Float32Array(567));
    expect(Number.isFinite(q)).toBe(true);
  });

  it('内核 fetch 失败（HTTP 404）→ 自动回退 JS 后端且 kernelBytes=null', async () => {
    const assets = await loadOnlineMasterAssets({
      weightsUrl: '/weights.bin',
      kernelUrl: '/missing.wasm',
      loadWeights: async () => bytesToArrayBuffer(WEIGHTS_BYTES),
      fetchImpl: fakeFetch({}),
    });
    expect(assets.backend).toBe('js');
    expect(assets.model.backend).toBe('js');
    expect(assets.kernelBytes).toBeNull();
  });

  it('内核字节非法（实例化失败）→ 回退 JS 后端', async () => {
    const assets = await loadOnlineMasterAssets({
      weightsUrl: '/weights.bin',
      kernelUrl: '/kernel.wasm',
      loadWeights: async () => bytesToArrayBuffer(WEIGHTS_BYTES),
      loadKernel: async () => new Uint8Array([0, 1, 2, 3]).buffer,
    });
    expect(assets.backend).toBe('js');
    expect(assets.model.backend).toBe('js');
    expect(assets.kernelBytes).toBeNull();
  });

  it('权重加载失败 → 抛错（由上层回退困难档启发式并允许重试）', async () => {
    await expect(
      loadOnlineMasterAssets({
        weightsUrl: '/weights.bin',
        kernelUrl: '/kernel.wasm',
        loadWeights: async () => {
          throw new Error('network down');
        },
      }),
    ).rejects.toThrow('network down');
  });

  it('不传 kernelUrl → 直接 JS 后端，不发起内核请求', async () => {
    let fetched = 0;
    const assets = await loadOnlineMasterAssets({
      weightsUrl: '/weights.bin',
      loadWeights: async () => bytesToArrayBuffer(WEIGHTS_BYTES),
      fetchImpl: async () => {
        fetched += 1;
        return { ok: false, status: 500, arrayBuffer: async () => new ArrayBuffer(0) };
      },
    });
    expect(assets.backend).toBe('js');
    expect(assets.kernelBytes).toBeNull();
    expect(fetched).toBe(0);
  });

  it('pickOnlineCoreCount：逻辑核 ≥4 用 2 核，否则 1 核', () => {
    expect(pickOnlineCoreCount(1)).toBe(1);
    expect(pickOnlineCoreCount(2)).toBe(1);
    expect(pickOnlineCoreCount(3)).toBe(1);
    expect(pickOnlineCoreCount(4)).toBe(2);
    expect(pickOnlineCoreCount(8)).toBe(2);
  });
});
