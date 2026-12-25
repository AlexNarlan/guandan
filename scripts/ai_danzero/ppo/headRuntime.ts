/// <reference types="node" />
/**
 * 残差 top-2 策略头的 TS 运行时（供 actor 采样/评估；格式见 ppo/head_io.py 的 PPOH 二进制）。
 * logits = Q/τ + f(s, a1, a2, Q)；f 为 trunk(Linear+Tanh ×L) + logit_head(Linear→2)。
 */
import { readFileSync } from 'node:fs';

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

interface LinearLayer {
  readonly inDim: number;
  readonly outDim: number;
  readonly weight: Float32Array; // (outDim, inDim) row-major
  readonly bias: Float32Array;
}

export class ResidualHeadRuntime {
  readonly meta: ResidualHeadMeta;
  readonly tau: number;
  private readonly layers: LinearLayer[];

  static fromFile(path: string): ResidualHeadRuntime {
    return new ResidualHeadRuntime(readFileSync(path));
  }

  constructor(bytes: Uint8Array) {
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
  }

  /** 前向：state513 + a1(54) + a2(54) + q1,q2 → logits(2) = Q/τ + f(...) */
  forward(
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
