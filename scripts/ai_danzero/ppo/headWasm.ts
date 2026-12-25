/// <reference types="node" />
/**
 * PPO 残差策略头 WASM SIMD 内核的加载与调用封装（手写线性内存 ABI）。
 *
 * 设计（与 `src/core/ai_danzero/wasm/kernel.ts` 同一套路）：
 * - 无 wasm-bindgen：只用 `WebAssembly.instantiate` + 导出的线性内存与裸指针函数；
 * - 权重一次性拷入线性内存（约 3.9 MB），`rh_init` 绑定后所有前向直接读写线性内存；
 * - 初始化阶段做完全部 `rh_alloc`（之后内存不再增长 → 缓存的 Float32Array 视图稳定）；
 * - 网络维度固定（623→512→512→512→256→2，tanh/linear）；不匹配的头由 headRuntime 回退 JS。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

export const HEAD_WASM_STATE_DIM = 513;
export const HEAD_WASM_ACTION_DIM = 54;
export const HEAD_WASM_INPUT_DIM = 623;
export const HEAD_WASM_OUTPUT_DIM = 2;
/** 权重 float32 总数（= 976,642；与 head_kernel.rs 的 rh_total_floats 互相守卫） */
export const HEAD_WASM_TOTAL_FLOATS = 976_642;
export const HEAD_WASM_TOTAL_BYTES = HEAD_WASM_TOTAL_FLOATS * 4;

export type HeadBackend = 'auto' | 'wasm' | 'js';
export type HeadWasmKernelSource = BufferSource | WebAssembly.Module;

interface HeadKernelExports {
  readonly memory: WebAssembly.Memory;
  readonly rh_alloc: (bytes: number) => number;
  readonly rh_init: (weightsPtr: number, weightsLen: number, tau: number) => number;
  readonly rh_forward: (
    statePtr: number,
    a1Ptr: number,
    a2Ptr: number,
    q1: number,
    q2: number,
    outPtr: number,
  ) => number;
  readonly rh_total_floats: () => number;
}

/** 默认内核路径：可被显式 path / 环境变量 HEAD_KERNEL_WASM 覆盖（相对路径按当前工作目录解析） */
export function resolveHeadKernelPath(explicit?: string | null): string | null {
  if (explicit === null) return null;
  if (explicit !== undefined && explicit.trim() !== '') return explicit.trim();
  const env = process.env.HEAD_KERNEL_WASM;
  if (env !== undefined && env.trim() !== '') return env.trim();
  return resolve(process.cwd(), 'scripts/ai_danzero/ppo/wasm/head_kernel.wasm');
}

/** 默认后端：环境变量 HEAD_BACKEND=js|wasm|auto，缺省 auto（优先 WASM、失败回退 JS） */
export function defaultHeadBackend(): HeadBackend {
  const raw = (process.env.HEAD_BACKEND ?? '').trim().toLowerCase();
  if (raw === 'js' || raw === 'wasm') return raw;
  return 'auto';
}

export function loadHeadKernelBytes(kernelPath?: string | null): Uint8Array {
  const path = resolveHeadKernelPath(kernelPath);
  if (path === null) throw new Error('ResidualHeadWasmKernel: 未提供内核路径');
  return new Uint8Array(readFileSync(path));
}

export class ResidualHeadWasmKernel {
  private readonly ex: HeadKernelExports;
  private readonly statePtr: number;
  private readonly a1Ptr: number;
  private readonly a2Ptr: number;
  private readonly outPtr: number;
  private readonly stateView: Float32Array;
  private readonly a1View: Float32Array;
  private readonly a2View: Float32Array;
  private readonly outView: Float32Array;

  private constructor(instance: WebAssembly.Instance, weights: Float32Array, tau: number) {
    const exports = instance.exports as unknown as Partial<HeadKernelExports>;
    if (
      exports.memory === undefined ||
      typeof exports.rh_alloc !== 'function' ||
      typeof exports.rh_init !== 'function' ||
      typeof exports.rh_forward !== 'function' ||
      typeof exports.rh_total_floats !== 'function'
    ) {
      throw new Error('ResidualHeadWasmKernel: wasm 导出不完整（缺少 ABI 符号）');
    }
    const ex = exports as HeadKernelExports;
    if (ex.rh_total_floats() !== HEAD_WASM_TOTAL_FLOATS) {
      throw new Error(
        `ResidualHeadWasmKernel: 内核权重布局不一致（rh_total_floats=${ex.rh_total_floats()}，期望 ${HEAD_WASM_TOTAL_FLOATS}）`,
      );
    }
    if (weights.length !== HEAD_WASM_TOTAL_FLOATS) {
      throw new Error(
        `ResidualHeadWasmKernel: 权重长度不一致（${weights.length}，期望 ${HEAD_WASM_TOTAL_FLOATS}）`,
      );
    }
    this.ex = ex;
    const memory = ex.memory;
    const alloc = (bytes: number, label: string): number => {
      const ptr = ex.rh_alloc(bytes);
      if (ptr === 0) throw new Error(`ResidualHeadWasmKernel: rh_alloc(${label}) 失败`);
      return ptr;
    };
    const weightsPtr = alloc(HEAD_WASM_TOTAL_BYTES, 'weights');
    this.statePtr = alloc(HEAD_WASM_STATE_DIM * 4, 'state');
    this.a1Ptr = alloc(HEAD_WASM_ACTION_DIM * 4, 'a1');
    this.a2Ptr = alloc(HEAD_WASM_ACTION_DIM * 4, 'a2');
    this.outPtr = alloc(HEAD_WASM_OUTPUT_DIM * 4, 'out');

    new Float32Array(memory.buffer, weightsPtr, HEAD_WASM_TOTAL_FLOATS).set(weights);
    const rc = ex.rh_init(weightsPtr, HEAD_WASM_TOTAL_FLOATS, tau);
    if (rc !== 0) {
      throw new Error(`ResidualHeadWasmKernel: rh_init 失败（rc=${rc}）`);
    }
    // 初始化分配全部完成后再建视图（之后不再分配 → memory.buffer 不再变化）
    this.stateView = new Float32Array(memory.buffer, this.statePtr, HEAD_WASM_STATE_DIM);
    this.a1View = new Float32Array(memory.buffer, this.a1Ptr, HEAD_WASM_ACTION_DIM);
    this.a2View = new Float32Array(memory.buffer, this.a2Ptr, HEAD_WASM_ACTION_DIM);
    this.outView = new Float32Array(memory.buffer, this.outPtr, HEAD_WASM_OUTPUT_DIM);
  }

  /** 同步实例化（Node 场景）；失败直接抛错，由调用方决定是否回退 JS */
  static instantiate(
    source: HeadWasmKernelSource,
    weights: Float32Array,
    tau: number,
  ): ResidualHeadWasmKernel {
    const module = source instanceof WebAssembly.Module ? source : new WebAssembly.Module(source);
    const instance = new WebAssembly.Instance(module, {});
    return new ResidualHeadWasmKernel(instance, weights, tau);
  }

  /** 尝试实例化；任何失败返回 null */
  static tryInstantiate(
    source: HeadWasmKernelSource,
    weights: Float32Array,
    tau: number,
  ): ResidualHeadWasmKernel | null {
    try {
      return ResidualHeadWasmKernel.instantiate(source, weights, tau);
    } catch {
      return null;
    }
  }

  /** 单条前向：state513 + a1(54) + a2(54) + q1,q2 → logits(2) = Q/τ + f(...) */
  forward(
    state: ArrayLike<number>,
    a1: ArrayLike<number>,
    a2: ArrayLike<number>,
    q1: number,
    q2: number,
  ): [number, number] {
    const sv = this.stateView;
    for (let i = 0; i < HEAD_WASM_STATE_DIM; i += 1) sv[i] = state[i];
    const av1 = this.a1View;
    for (let i = 0; i < HEAD_WASM_ACTION_DIM; i += 1) av1[i] = a1[i];
    const av2 = this.a2View;
    for (let i = 0; i < HEAD_WASM_ACTION_DIM; i += 1) av2[i] = a2[i];
    const rc = this.ex.rh_forward(this.statePtr, this.a1Ptr, this.a2Ptr, q1, q2, this.outPtr);
    if (rc !== 0) throw new Error(`ResidualHeadWasmKernel: rh_forward 失败（rc=${rc}）`);
    return [this.outView[0], this.outView[1]];
  }
}
