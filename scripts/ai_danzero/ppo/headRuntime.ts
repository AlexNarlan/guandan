/// <reference types="node" />
/**
 * 残差 top-2 策略头的 TS 运行时（供 actor 采样/评估；格式见 ppo/head_io.py 的 PPOH 二进制）。
 * logits = Q/τ + f(s, a1, a2, Q)；f 为 trunk(Linear+Tanh ×L) + logit_head(Linear→2)。
 *
 * 前向优先级：WASM SIMD 内核（`headWasm.ts`，固定维度 623→512→512→512→256→2）→ JS f64 回退。
 * 后端选择：构造参数 backend / 环境变量 HEAD_BACKEND（auto 默认）；内核路径 kernelPath /
 * kernelBytes / 环境变量 HEAD_KERNEL_WASM（默认 scripts/ai_danzero/ppo/wasm/head_kernel.wasm）。
 * 内核缺失、损坏或头结构不匹配时自动回退 JS（显式 backend='wasm' 则报错）。
 */
import { readFileSync } from 'node:fs';
import {
  HEAD_WASM_ACTION_DIM,
  HEAD_WASM_INPUT_DIM,
  HEAD_WASM_STATE_DIM,
  HEAD_WASM_TOTAL_FLOATS,
  ResidualHeadWasmKernel,
  defaultHeadBackend,
  loadHeadKernelBytes,
} from './headWasm';
import type { HeadBackend, HeadWasmKernelSource } from './headWasm';

export interface ResidualHeadMeta {
  readonly config: {
    readonly state_dim: number;
    readonly action_dim: number;
    readonly hidden: readonly number[];
    readonly out_hidden: number;
    readonly tau: number;
    readonly k: number;
  };
  readonly layer_shapes: ReadonlyArray<readonly [readonly number[], readonly number[]]>;
  readonly input_dim: number;
}

export interface ResidualHeadRuntimeOptions {
  /** auto（默认：优先 WASM，失败回退 JS）/ wasm（强制，失败抛错）/ js（强制 JS） */
  readonly backend?: HeadBackend;
  /** 内核路径；null = 禁用 WASM；缺省用环境变量 HEAD_KERNEL_WASM 或仓库默认路径 */
  readonly kernelPath?: string | null;
  /** 直接传入内核字节或已编译 Module（优先于 kernelPath） */
  readonly kernelBytes?: HeadWasmKernelSource;
}

interface LinearLayer {
  readonly inDim: number;
  readonly outDim: number;
  readonly weight: Float32Array; // (outDim, inDim) row-major
  readonly bias: Float32Array;
}

/** 内核固定支持的层结构（与 head_kernel.rs 的常量严格一致） */
const KERNEL_LAYER_SHAPES: ReadonlyArray<readonly [number, number]> = [
  [512, 623],
  [512, 512],
  [512, 512],
  [256, 512],
  [2, 256],
];

function kernelCompatible(meta: ResidualHeadMeta, layers: readonly LinearLayer[]): boolean {
  const c = meta.config;
  if (
    c.state_dim !== HEAD_WASM_STATE_DIM ||
    c.action_dim !== HEAD_WASM_ACTION_DIM ||
    c.k !== 2 ||
    c.out_hidden !== 256 ||
    meta.input_dim !== HEAD_WASM_INPUT_DIM
  ) {
    return false;
  }
  if (!Array.isArray(c.hidden) || c.hidden.length !== 3 || c.hidden.some((d) => d !== 512)) {
    return false;
  }
  if (layers.length !== KERNEL_LAYER_SHAPES.length) return false;
  for (let i = 0; i < layers.length; i += 1) {
    const [outDim, inDim] = KERNEL_LAYER_SHAPES[i];
    if (layers[i].outDim !== outDim || layers[i].inDim !== inDim) return false;
  }
  return true;
}

function flattenWeights(layers: readonly LinearLayer[]): Float32Array {
  const total = layers.reduce((sum, layer) => sum + layer.weight.length + layer.bias.length, 0);
  if (total !== HEAD_WASM_TOTAL_FLOATS) {
    throw new Error(
      `ResidualHeadRuntime: 权重总数 ${total} 与 WASM 内核布局 ${HEAD_WASM_TOTAL_FLOATS} 不一致`,
    );
  }
  const flat = new Float32Array(total);
  let offset = 0;
  for (const layer of layers) {
    flat.set(layer.weight, offset);
    offset += layer.weight.length;
    flat.set(layer.bias, offset);
    offset += layer.bias.length;
  }
  return flat;
}

export class ResidualHeadRuntime {
  readonly meta: ResidualHeadMeta;
  readonly tau: number;
  private readonly layers: LinearLayer[];
  private wasm: ResidualHeadWasmKernel | null;
  private wasmBroken = false;

  static fromFile(path: string, options?: ResidualHeadRuntimeOptions): ResidualHeadRuntime {
    return new ResidualHeadRuntime(readFileSync(path), options);
  }

  constructor(bytes: Uint8Array, options: ResidualHeadRuntimeOptions = {}) {
    if (bytes.length < 8 || String.fromCharCode(...bytes.subarray(0, 4)) !== 'PPOH') {
      throw new Error('ResidualHeadRuntime: 非法文件（缺少 PPOH magic）');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const jsonLen = view.getUint32(4, true);
    const metaJson = Buffer.from(bytes.subarray(8, 8 + jsonLen)).toString('utf8');
    this.meta = JSON.parse(metaJson) as ResidualHeadMeta;
    this.tau = this.meta.config.tau;
    let offset = 8 + jsonLen;
    const layers: LinearLayer[] = [];
    for (const [wShape, bShape] of this.meta.layer_shapes) {
      const outDim = wShape[0];
      const inDim = wShape[1];
      const wCount = outDim * inDim;
      const bCount = bShape[0];
      const wBytes = bytes.byteLength;
      void wBytes;
      const weight = new Float32Array(
        bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + wCount * 4),
      );
      offset += wCount * 4;
      const bias = new Float32Array(
        bytes.buffer.slice(bytes.byteOffset + offset, bytes.byteOffset + offset + bCount * 4),
      );
      offset += bCount * 4;
      layers.push({ inDim, outDim, weight, bias });
    }
    if (offset !== bytes.byteLength) {
      throw new Error(`ResidualHeadRuntime: 字节未完全解析（${offset}/${bytes.byteLength}）`);
    }
    this.layers = layers;
    this.wasm = this.initWasm(layers, options);
  }

  /** 当前实际前向后端：'wasm'（SIMD 内核）或 'js'（f64 回退） */
  get backend(): 'wasm' | 'js' {
    return this.wasm !== null && !this.wasmBroken ? 'wasm' : 'js';
  }

  private initWasm(
    layers: readonly LinearLayer[],
    options: ResidualHeadRuntimeOptions,
  ): ResidualHeadWasmKernel | null {
    const backend = options.backend ?? defaultHeadBackend();
    if (backend === 'js') return null;
    const compatible =
      kernelCompatible(this.meta, layers) &&
      Number.isFinite(this.tau) &&
      this.tau !== 0;
    if (!compatible) {
      if (backend === 'wasm') {
        throw new Error('ResidualHeadRuntime: 头结构/τ 与 WASM 内核不兼容（无法强制 wasm 后端）');
      }
      return null;
    }
    try {
      const weights = flattenWeights(layers);
      const source = options.kernelBytes ?? loadHeadKernelBytes(options.kernelPath);
      return ResidualHeadWasmKernel.instantiate(source, weights, this.tau);
    } catch (error) {
      if (backend === 'wasm') throw error;
      return null; // auto：内核缺失/损坏 → 回退 JS
    }
  }

  /** JS f64 回退前向（与历史实现逐值一致） */
  private forwardJs(
    state: ArrayLike<number>,
    a1: ArrayLike<number>,
    a2: ArrayLike<number>,
    q1: number,
    q2: number,
  ): [number, number] {
    const { state_dim: stateDim, action_dim: actionDim } = this.meta.config;
    let input = new Float32Array(this.meta.input_dim);
    for (let i = 0; i < stateDim; i += 1) input[i] = state[i];
    for (let i = 0; i < actionDim; i += 1) input[stateDim + i] = a1[i];
    for (let i = 0; i < actionDim; i += 1) input[stateDim + actionDim + i] = a2[i];
    input[stateDim + actionDim * 2] = q1;
    input[stateDim + actionDim * 2 + 1] = q2;

    let current = input;
    for (let li = 0; li < this.layers.length; li += 1) {
      const layer = this.layers[li];
      const next = new Float32Array(layer.outDim);
      const { weight, bias, inDim, outDim } = layer;
      for (let o = 0; o < outDim; o += 1) {
        let sum = bias[o];
        const row = o * inDim;
        for (let i = 0; i < inDim; i += 1) sum += weight[row + i] * current[i];
        next[o] = li < this.layers.length - 1 ? Math.tanh(sum) : sum;
      }
      current = next;
    }
    return [q1 / this.tau + current[0], q2 / this.tau + current[1]];
  }

  /** 前向：state513 + a1(54) + a2(54) + q1,q2 → logits(2) = Q/τ + f(...)（优先 WASM） */
  forward(
    state: ArrayLike<number>,
    a1: ArrayLike<number>,
    a2: ArrayLike<number>,
    q1: number,
    q2: number,
  ): [number, number] {
    if (this.wasm !== null && !this.wasmBroken) {
      try {
        return this.wasm.forward(state, a1, a2, q1, q2);
      } catch {
        // 内核运行时异常：本次及后续回退 JS，保证训练不中断
        this.wasmBroken = true;
      }
    }
    return this.forwardJs(state, a1, a2, q1, q2);
  }
}

/** 两候选 softmax（数值稳定） */
export function softmax2(logits: readonly [number, number]): [number, number] {
  const max = Math.max(logits[0], logits[1]);
  const e0 = Math.exp(logits[0] - max);
  const e1 = Math.exp(logits[1] - max);
  const sum = e0 + e1;
  return [e0 / sum, e1 / sum];
}

/** 确定性 logprob（自然对数） */
export function logprob2(logits: readonly [number, number], chosen: 0 | 1): number {
  const max = Math.max(logits[0], logits[1]);
  const logSum = Math.log(Math.exp(logits[0] - max) + Math.exp(logits[1] - max)) + max;
  return logits[chosen] - logSum;
}
