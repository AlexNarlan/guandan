/// <reference types="node" />
/**
 * DanZeroModel 黄金样本等价性测试
 *
 * 数据来源：
 * - 权重：public/models/danzero_weights.bin（5,367,812 字节，1,341,953 个 float32，无文件头）
 * - 黄金样本：../danzero_golden_samples.json（Python/NumPy 参考前向的 10 组 float32 向量与 Q 值）
 * - 权重元数据：../danzero_weights_meta.json（层偏移 / 形状，用于守卫 TS 偏移表）
 *
 * 注：仓库的 tsconfig.app.json 只包含 vite/client 类型，这里读取二进制权重需要 Node 的
 * fs/path，因此在文件级显式引入 node 类型（仅影响类型检查，不改变运行环境）。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  DANZERO_ACTION_DIM,
  DANZERO_INPUT_DIM,
  DANZERO_LAYER_SPECS,
  DANZERO_NUM_LAYERS,
  DANZERO_STATE_DIM,
  DANZERO_TOTAL_BYTES,
  DANZERO_TOTAL_FLOATS,
  DanZeroModel,
} from '../DanZeroModel';
import goldenRaw from '../danzero_golden_samples.json?raw';
import metaRaw from '../danzero_weights_meta.json?raw';

interface GoldenSample {
  readonly id: number;
  readonly name: string;
  readonly description: string;
  readonly input: readonly number[];
  readonly q: number;
  readonly q_hex: string;
}

interface GoldenFile {
  readonly model: string;
  readonly weights_file: string;
  readonly weights_sha256: string;
  readonly forward: string;
  readonly samples: readonly GoldenSample[];
}

interface WeightsLayerMeta {
  readonly index: number;
  readonly input_dim: number;
  readonly output_dim: number;
  readonly weight: {
    readonly shape: readonly number[];
    readonly offset_floats: number;
    readonly offset_bytes: number;
    readonly nbytes: number;
  };
  readonly bias: {
    readonly shape: readonly number[];
    readonly offset_floats: number;
    readonly offset_bytes: number;
    readonly nbytes: number;
  };
}

interface WeightsMeta {
  readonly model: string;
  readonly binary_file: string;
  readonly total_floats: number;
  readonly total_bytes: number;
  readonly layers: readonly WeightsLayerMeta[];
}

const GOLDEN = JSON.parse(goldenRaw) as GoldenFile;
const META = JSON.parse(metaRaw) as WeightsMeta;
const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
/** 与 setup 一致：权重文件按字节读入，Node Buffer 直接传给 DanZeroModel */
const WEIGHTS_BYTES = readFileSync(WEIGHTS_PATH);
const MODEL = new DanZeroModel(WEIGHTS_BYTES);

/** 把黄金样本里的 big-endian IEEE-754 hex 还原为 float32 数值 */
function float32FromHex(hex: string): number {
  const view = new DataView(new ArrayBuffer(4));
  view.setUint32(0, Number.parseInt(hex, 16), false);
  return view.getFloat32(0, false);
}

interface GoldenRow {
  readonly id: number;
  readonly name: string;
  readonly ts: number;
  readonly ref: number;
  readonly absErr: number;
}

/** 打印 10 组黄金用例的 TS 实测值 / Python 参考值对比表格 */
function renderGoldenTable(rows: readonly GoldenRow[], maxAbsErr: number): string {
  const header = ['id', 'name', 'TS q', 'Python q', 'abs_err'];
  const lines = rows.map((row) => [
    String(row.id),
    row.name,
    row.ts.toFixed(9),
    row.ref.toFixed(9),
    row.absErr.toExponential(2),
  ]);
  const widths = header.map((title, col) =>
    Math.max(title.length, ...lines.map((cells) => cells[col].length)),
  );
  const formatRow = (cells: readonly string[]): string =>
    cells
      .map((cell, col) => (col < 2 ? cell.padEnd(widths[col]) : cell.padStart(widths[col])))
      .join('  ');
  const separator = widths.map((width) => '-'.repeat(width)).join('  ');
  return [
    'DanZero 黄金样本对比（TypeScript float32 前向 vs Python/NumPy 参考）',
    formatRow(header),
    separator,
    ...lines.map(formatRow),
    separator,
    `max |TS q - Python q| = ${maxAbsErr.toExponential(3)}（验收门槛 1e-4）`,
  ].join('\n');
}

describe('DanZeroModel 权重加载', () => {
  it('权重文件字节数与 danzero_weights_meta.json 一致', () => {
    expect(WEIGHTS_BYTES.byteLength).toBe(DANZERO_TOTAL_BYTES);
    expect(WEIGHTS_BYTES.byteLength).toBe(META.total_bytes);
    expect(META.total_floats).toBe(DANZERO_TOTAL_FLOATS);
    expect(DANZERO_TOTAL_FLOATS * 4).toBe(DANZERO_TOTAL_BYTES);
    expect(META.layers).toHaveLength(DANZERO_NUM_LAYERS);
    expect(GOLDEN.weights_sha256).toBeDefined();
  });

  it('层偏移表与 danzero_weights_meta.json 严格一致', () => {
    expect(DANZERO_LAYER_SPECS).toHaveLength(DANZERO_NUM_LAYERS);
    META.layers.forEach((layer, index) => {
      const spec = DANZERO_LAYER_SPECS[index];
      expect(spec.weightOffsetFloats, `layer${index} weight offset`).toBe(layer.weight.offset_floats);
      expect(spec.biasOffsetFloats, `layer${index} bias offset`).toBe(layer.bias.offset_floats);
      expect(spec.inputDim, `layer${index} input_dim`).toBe(layer.input_dim);
      expect(spec.outputDim, `layer${index} output_dim`).toBe(layer.output_dim);
      // 偏移字节 / 形状与 meta 自洽
      expect(layer.weight.offset_bytes).toBe(layer.weight.offset_floats * 4);
      expect(layer.bias.offset_bytes).toBe(layer.bias.offset_floats * 4);
      expect(layer.weight.nbytes).toBe(layer.input_dim * layer.output_dim * 4);
      expect(layer.bias.nbytes).toBe(layer.output_dim * 4);
    });
  });

  it('支持 Node Buffer / ArrayBuffer / byteOffset 非 4 倍数切片，推理结果逐位一致', () => {
    const fromBuffer = new DanZeroModel(WEIGHTS_BYTES);
    // 纯 ArrayBuffer（独立拷贝）
    const arrayBuffer: ArrayBuffer = new Uint8Array(WEIGHTS_BYTES).buffer;
    const fromArrayBuffer = new DanZeroModel(arrayBuffer);
    // 模拟 Buffer 池化切片：byteOffset = 2（非 4 字节对齐）
    const padded = new Uint8Array(WEIGHTS_BYTES.byteLength + 4);
    padded.set(WEIGHTS_BYTES, 2);
    const unaligned = padded.subarray(2, 2 + WEIGHTS_BYTES.byteLength);
    const fromUnaligned = new DanZeroModel(unaligned);

    const input = Float32Array.from(GOLDEN.samples[1].input);
    const expected = MODEL.predict(input);
    expect(fromBuffer.predict(input)).toBe(expected);
    expect(fromArrayBuffer.predict(input)).toBe(expected);
    expect(fromUnaligned.predict(input)).toBe(expected);
  });

  it('权重字节数不符时抛出明确错误', () => {
    expect(() => new DanZeroModel(new Uint8Array(DANZERO_TOTAL_BYTES - 4))).toThrow(
      /权重字节数必须为 5367812/,
    );
    expect(() => new DanZeroModel(new ArrayBuffer(DANZERO_TOTAL_BYTES + 4))).toThrow(
      /权重字节数必须为 5367812/,
    );
  });
});

describe('DanZeroModel 黄金样本等价性（Python/NumPy 参考值）', () => {
  it('10 组黄金向量的前向 Q 值绝对误差 < 1e-4，并打印对比表', () => {
    expect(GOLDEN.samples).toHaveLength(10);
    const rows: GoldenRow[] = [];
    let maxAbsErr = 0;

    for (const sample of GOLDEN.samples) {
      expect(sample.input, `样本 ${sample.id} 输入维度`).toHaveLength(DANZERO_INPUT_DIM);
      const input = Float32Array.from(sample.input);
      const q = MODEL.predict(input);

      // 参考值两种表示（十进制 q 与 IEEE-754 hex q_hex）先自洽，再参与误差比较
      const refFromQ = Math.fround(sample.q);
      const refFromHex = float32FromHex(sample.q_hex);
      expect(refFromHex, `样本 ${sample.id} q 与 q_hex 应表示同一 float32`).toBe(refFromQ);

      const absErr = Math.abs(q - refFromHex);
      maxAbsErr = Math.max(maxAbsErr, absErr);
      rows.push({ id: sample.id, name: sample.name, ts: q, ref: refFromHex, absErr });
      expect(absErr, `样本 ${sample.id} (${sample.name}) 与参考值绝对误差`).toBeLessThan(1e-4);
    }

    console.log(renderGoldenTable(rows, maxAbsErr));
    // 实测量级 ~1e-7；这里再给一个宽松守卫，防止未来权重/实现改动导致精度悄悄退化
    expect(maxAbsErr).toBeLessThan(1e-5);
  });
});

describe('DanZeroModel 批处理共享状态（首层状态投影只算一次）', () => {
  it('逐组黄金样本：批处理与单次 predict 完全一致（误差 < 1e-6）', () => {
    let maxDiff = 0;
    for (const sample of GOLDEN.samples) {
      const full = Float32Array.from(sample.input);
      const state = full.slice(0, DANZERO_STATE_DIM);
      const action = full.slice(DANZERO_STATE_DIM);
      expect(action).toHaveLength(DANZERO_ACTION_DIM);

      const single = MODEL.predict(full);
      const batched = MODEL.predictBatchWithSharedState(state, [action]);
      expect(batched).toHaveLength(1);

      const diff = Math.abs(batched[0] - single);
      maxDiff = Math.max(maxDiff, diff);
      expect(diff, `样本 ${sample.id} 批处理 vs 单次 predict`).toBeLessThan(1e-6);
      // 批处理路径同样要通过黄金参考值验收
      expect(Math.abs(batched[0] - float32FromHex(sample.q_hex))).toBeLessThan(1e-4);
    }
    console.log(
      `[batch] 10 组黄金样本：predictBatchWithSharedState([action]) vs predict 最大绝对误差 = ${maxDiff.toExponential(2)}`,
    );
  });

  it('同一状态搭配 10 个候选动作：批量结果与逐个单次调用一致（误差 < 1e-6）', () => {
    const stateSource = Float32Array.from(GOLDEN.samples[4].input);
    const state = stateSource.slice(0, DANZERO_STATE_DIM);
    const actions = GOLDEN.samples.map((sample) =>
      Float32Array.from(sample.input).slice(DANZERO_STATE_DIM),
    );
    expect(actions).toHaveLength(10);
    for (const action of actions) expect(action).toHaveLength(DANZERO_ACTION_DIM);

    const batched = MODEL.predictBatchWithSharedState(state, actions);
    expect(batched).toHaveLength(actions.length);

    let maxDiff = 0;
    for (let index = 0; index < actions.length; index += 1) {
      const full = new Float32Array(DANZERO_INPUT_DIM);
      full.set(state, 0);
      full.set(actions[index], DANZERO_STATE_DIM);
      const single = MODEL.predict(full);
      const diff = Math.abs(batched[index] - single);
      maxDiff = Math.max(maxDiff, diff);
      expect(diff, `候选动作 ${index} 批处理 vs 单次 predict`).toBeLessThan(1e-6);
    }
    console.log(
      `[batch] 共享 1 个状态 + 10 个候选动作：批处理 vs 逐个 predict 最大绝对误差 = ${maxDiff.toExponential(2)}`,
    );
  });

  it('重复 / 交错调用不串味（内部复用缓冲无残留状态）', () => {
    const sampleA = Float32Array.from(GOLDEN.samples[1].input);
    const sampleB = Float32Array.from(GOLDEN.samples[8].input);
    const expectedA = MODEL.predict(sampleA);
    const expectedB = MODEL.predict(sampleB);

    // 中间穿插批处理：应不影响后续单次推理
    MODEL.predictBatchWithSharedState(sampleA.slice(0, DANZERO_STATE_DIM), [
      sampleA.slice(DANZERO_STATE_DIM),
      sampleB.slice(DANZERO_STATE_DIM),
    ]);
    expect(MODEL.predict(sampleA)).toBe(expectedA);
    expect(MODEL.predict(sampleB)).toBe(expectedB);
  });

  it('空候选动作返回空数组；维度不合法时抛错', () => {
    const state = new Float32Array(DANZERO_STATE_DIM);
    expect(MODEL.predictBatchWithSharedState(state, [])).toHaveLength(0);
    expect(() => MODEL.predictBatchWithSharedState(new Float32Array(DANZERO_STATE_DIM - 1), [])).toThrow(
      /状态特征维度必须为 513/,
    );
    expect(() =>
      MODEL.predictBatchWithSharedState(state, [new Float32Array(DANZERO_ACTION_DIM - 1)]),
    ).toThrow(/候选动作维度必须为 54/);
    expect(() => MODEL.predict(new Float32Array(DANZERO_INPUT_DIM - 1))).toThrow(
      /输入特征维度必须为 567/,
    );
  });
});
