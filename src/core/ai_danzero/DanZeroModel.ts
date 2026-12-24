/**
 * DanZero 纯二进制 Q 网络前向推理引擎（方案 B：纯 TS + Float32Array）
 *
 * 设计约束：
 * - 纯 TypeScript + 标准 Web API（Float32Array / ArrayBuffer / Math.tanh / fetch），
 *   不引入任何第三方推理库；权重可由 ArrayBuffer 或 Node 环境下的 Buffer（Uint8Array 视图）直接加载；
 * - 权重布局严格对照 danzero_weights_meta.json：float32 小端、无文件头、无 padding、
 *   行主序按 W0,b0,W1,b1,...,W5,b5 交错排列，每个权重矩阵形状为 (out_features, in_features)，
 *   即 y = W @ x + b；
 * - 本模块只负责纯数学前向推理（predict / predictBatchWithSharedState），
 *   不包含任何牌局出牌逻辑，便于后续单独接入决策层。
 *
 * 网络结构（共 6 层全连接，1,341,953 个 float32，5,367,812 字节）：
 *   layer0: 567 -> 512, tanh
 *   layer1: 512 -> 512, tanh
 *   layer2: 512 -> 512, tanh
 *   layer3: 512 -> 512, tanh
 *   layer4: 512 -> 512, tanh
 *   layer5: 512 -> 1,   linear（无激活，输出标量 Q 值）
 *
 * 输入特征布局（见 danzero_weights_meta.json -> input_feature_layout）：
 *   [0, 513)   局面状态特征（手牌 / 已出牌 / 各家剩余张数 / 级牌等 14 段）
 *   [513, 567) 候选动作的 card2array 编码（54 维：4x13 牌型计数 + 大小王，PASS 为全 -1）
 * 由于前 513 维与候选动作无关，批处理时首层的状态投影只需计算一次。
 *
 * 精度说明：内部用 float64 累加（JS number），最终以 Math.fround 归整为 float32 输出；
 * 与 Python/NumPy float32 参考前向的绝对误差在 1e-7 量级（远优于 1e-4 验收门槛）。
 *
 * 推理后端（Phase 6）：
 * - `backend: 'js'`（默认）：本文件里的纯 TS 前向（float64 累加），行为与历史完全一致；
 * - `backend: 'wasm'`：走 `wasm/danzero_kernel.wasm` 的 SIMD 内核（手写线性内存 ABI，无 wasm-bindgen），
 *   需通过 `options.wasmKernel` 提供 `DanZeroWasmKernel` 实例；缺失/无效时**自动回退 js**。
 *   两种后端的 Q 值绝对误差 < 1e-4（实测 ~1e-6）；仅在「JS top1−top2 Q 差 < 1e-4」时允许 argmax 翻序。
 */

import type { DanZeroWasmKernel } from './wasm/kernel';

/** 输入特征总维度：前 513 维局面状态 + 后 54 维候选动作编码 */
export const DANZERO_INPUT_DIM = 567;
/** 与候选动作无关的局面状态特征维度 */
export const DANZERO_STATE_DIM = 513;
/** 候选动作编码维度（4x13 牌型计数矩阵 + 大小王） */
export const DANZERO_ACTION_DIM = 54;
/** 隐藏层宽度 */
export const DANZERO_HIDDEN_DIM = 512;
/** 网络层数：5 层 tanh 隐藏层 + 1 层线性输出层 */
export const DANZERO_NUM_LAYERS = 6;
/** 权重文件内 float32 总数（无文件头） */
export const DANZERO_TOTAL_FLOATS = 1_341_953;
/** 权重文件字节数 = float32 总数 * 4 */
export const DANZERO_TOTAL_BYTES = DANZERO_TOTAL_FLOATS * 4;

/** 单层权重 / 偏置在二进制文件中的偏移与形状描述 */
export interface DanZeroLayerSpec {
  /** 权重矩阵起始 float32 下标 */
  readonly weightOffsetFloats: number;
  /** 偏置向量起始 float32 下标 */
  readonly biasOffsetFloats: number;
  /** 输入维度（in_features） */
  readonly inputDim: number;
  /** 输出维度（out_features） */
  readonly outputDim: number;
}

/**
 * 6 层权重 / 偏置的 float32 偏移表，数值与 danzero_weights_meta.json 的
 * layers[*].weight.offset_floats / layers[*].bias.offset_floats 严格一一对应
 * （单测中有断言守卫，防止二进制与偏移表脱节）。
 */
export const DANZERO_LAYER_SPECS: readonly DanZeroLayerSpec[] = Object.freeze([
  Object.freeze({ weightOffsetFloats: 0, biasOffsetFloats: 290_304, inputDim: 567, outputDim: 512 }),
  Object.freeze({ weightOffsetFloats: 290_816, biasOffsetFloats: 552_960, inputDim: 512, outputDim: 512 }),
  Object.freeze({ weightOffsetFloats: 553_472, biasOffsetFloats: 815_616, inputDim: 512, outputDim: 512 }),
  Object.freeze({ weightOffsetFloats: 816_128, biasOffsetFloats: 1_078_272, inputDim: 512, outputDim: 512 }),
  Object.freeze({ weightOffsetFloats: 1_078_784, biasOffsetFloats: 1_340_928, inputDim: 512, outputDim: 512 }),
  Object.freeze({ weightOffsetFloats: 1_341_440, biasOffsetFloats: 1_341_952, inputDim: 512, outputDim: 1 }),
]);

/** 权重输入：浏览器 ArrayBuffer，或 Node Buffer / TypedArray / DataView 等字节视图 */
export type DanZeroWeightSource = ArrayBuffer | ArrayBufferView;

/** 推理后端：'js'（纯 TS，默认）| 'wasm'（SIMD 内核；不可用时自动回退 js） */
export type DanZeroModelBackend = 'js' | 'wasm';

/** DanZeroModel 构造选项 */
export interface DanZeroModelOptions {
  /** 推理后端（默认 'js'） */
  readonly backend?: DanZeroModelBackend;
  /** wasm 内核实例（backend='wasm' 时使用；缺省或无效则回退 js） */
  readonly wasmKernel?: DanZeroWasmKernel;
}

/** 隐藏层复数缓冲类型（float64 累加以保证精度） */
type HiddenBuffer = Float64Array;

/**
 * 把外部权重字节规整为 4 字节对齐、自有内存的 Float32Array 视图。
 * - 兼容 byteOffset 非 4 倍数的视图（例如 Node Buffer 池化切片）；
 * - 拷贝一次（约 5.37 MB）以隔离调用方后续对原始内存的改写。
 */
function toFloat32Weights(source: DanZeroWeightSource): Float32Array {
  const bytes =
    source instanceof ArrayBuffer
      ? new Uint8Array(source)
      : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  if (bytes.byteLength !== DANZERO_TOTAL_BYTES) {
    throw new Error(
      `DanZeroModel: 权重字节数必须为 ${DANZERO_TOTAL_BYTES}（${DANZERO_TOTAL_FLOATS} 个 float32，无文件头），实际为 ${bytes.byteLength}`,
    );
  }
  const aligned = new Uint8Array(DANZERO_TOTAL_BYTES);
  aligned.set(bytes);
  return new Float32Array(aligned.buffer);
}

/**
 * DanZero Q 网络前向推理器。
 *
 * 用法（浏览器）：
 *   const model = await DanZeroModel.fromUrl('/guandan/models/danzero_weights.bin');
 *   const q = model.predict(features567);
 *   const qs = model.predictBatchWithSharedState(state513, [actionA54, actionB54]);
 *
 * 用法（Node / 测试）：
 *   const model = new DanZeroModel(readFileSync('public/models/danzero_weights.bin'));
 */
export class DanZeroModel {
  private readonly weightMatrices: readonly Float32Array[];
  private readonly biasVectors: readonly Float32Array[];
  /** 批处理共享状态时的首层状态投影缓存：b0 + W0[:, 0:513] @ state513 */
  private readonly stateProjection: HiddenBuffer = new Float64Array(DANZERO_HIDDEN_DIM);
  /** 复用的隐藏层缓冲，避免每次推理都分配 512 维数组（同步调用，不存在并发复用问题） */
  private readonly hiddenA: HiddenBuffer = new Float64Array(DANZERO_HIDDEN_DIM);
  private readonly hiddenB: HiddenBuffer = new Float64Array(DANZERO_HIDDEN_DIM);
  /** wasm SIMD 内核（null = 使用纯 TS 前向） */
  private wasmKernel: DanZeroWasmKernel | null = null;
  /** 当前生效的后端（'wasm' 表示 predict / predictBatch 走 SIMD 内核） */
  private activeBackend: DanZeroModelBackend = 'js';

  constructor(source: DanZeroWeightSource, options: DanZeroModelOptions = {}) {
    const weights = toFloat32Weights(source);
    const weightMatrices: Float32Array[] = [];
    const biasVectors: Float32Array[] = [];
    for (const spec of DANZERO_LAYER_SPECS) {
      const weightFloats = spec.outputDim * spec.inputDim;
      weightMatrices.push(weights.subarray(spec.weightOffsetFloats, spec.weightOffsetFloats + weightFloats));
      biasVectors.push(weights.subarray(spec.biasOffsetFloats, spec.biasOffsetFloats + spec.outputDim));
    }
    this.weightMatrices = weightMatrices;
    this.biasVectors = biasVectors;
    if (options.backend === 'wasm') {
      // 缺省/无效内核 → 自动回退 js（不抛错）
      this.attachWasmKernel(options.wasmKernel ?? null);
    }
  }

  /**
   * 从 URL 加载权重并构建模型（浏览器端 fetch；Node 环境可用 fs 读入后直接 new）。
   * 失败或体积不符时抛错。`options.backend='wasm'` 时配合 `options.wasmKernel` 使用。
   */
  static async fromUrl(url: string, options: DanZeroModelOptions = {}): Promise<DanZeroModel> {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`DanZeroModel.fromUrl: 加载权重失败（HTTP ${response.status}，${url}）`);
    }
    const buffer = await response.arrayBuffer();
    return new DanZeroModel(buffer, options);
  }

  /** 当前生效的推理后端 */
  get backend(): DanZeroModelBackend {
    return this.activeBackend;
  }

  /**
   * 挂载 / 卸载 wasm 内核（Phase 6）。
   * - 传 `DanZeroWasmKernel` 且接口完整 → 切到 'wasm'；
   * - 传 null 或无效对象 → 回退 'js'（不抛错）。
   * @returns 实际生效的后端
   */
  attachWasmKernel(kernel: DanZeroWasmKernel | null): DanZeroModelBackend {
    if (kernel === null || typeof kernel !== 'object') {
      this.wasmKernel = null;
      this.activeBackend = 'js';
      return 'js';
    }
    const usable =
      typeof kernel.predict === 'function' &&
      typeof kernel.predictBatchWithSharedState === 'function';
    if (!usable) {
      this.wasmKernel = null;
      this.activeBackend = 'js';
      return 'js';
    }
    this.wasmKernel = kernel;
    this.activeBackend = 'wasm';
    return 'wasm';
  }

  /**
   * 单次前向推理：6 层 MLP，前 5 层 tanh(W @ x + b)，末层线性加和，返回标量 Q 值（float32 精度）。
   * @param input567 567 维特征向量 = [0,513) 局面状态 + [513,567) 候选动作编码
   */
  predict(input567: Float32Array): number {
    if (input567.length !== DANZERO_INPUT_DIM) {
      throw new Error(
        `DanZeroModel.predict: 输入特征维度必须为 ${DANZERO_INPUT_DIM}，实际为 ${input567.length}`,
      );
    }
    if (this.wasmKernel !== null) return this.wasmKernel.predict(input567);
    this.applyTanhLayer(0, input567, this.hiddenA);
    return this.forwardTail(this.hiddenA);
  }

  /**
   * 批处理前向推理（共享同一局面状态、多个候选动作）。
   *
   * 利用首层线性性质做代数拆分：
   *   z0 = W0 @ [state513; action54] + b0
   *      = (W0[:, 0:513] @ state513 + b0) + W0[:, 513:567] @ action54
   * 其中 513 维状态投影（512x513 次乘加）整批只计算一次，每个候选动作只需补算 54 维贡献
   * （512x54 次乘加），相对逐个调用 predict 可省掉绝大部分首层算力。
   *
   * @param state513  [0,513) 的局面状态特征
   * @param actions54 候选动作列表，每个元素为 54 维 card2array 编码
   * @returns 与 actions54 一一对应的 Q 值（Float32Array，float32 精度）
   */
  predictBatchWithSharedState(
    state513: Float32Array,
    actions54: readonly Float32Array[],
  ): Float32Array {
    if (state513.length !== DANZERO_STATE_DIM) {
      throw new Error(
        `DanZeroModel.predictBatchWithSharedState: 状态特征维度必须为 ${DANZERO_STATE_DIM}，实际为 ${state513.length}`,
      );
    }
    if (this.wasmKernel !== null) {
      // wasm 后端：内核内部做同样的动作维度校验（错误信息一致）与空列表快速返回
      return this.wasmKernel.predictBatchWithSharedState(state513, actions54);
    }
    const w0 = this.weightMatrices[0];
    const b0 = this.biasVectors[0];
    const projection = this.stateProjection;
    // 首层共享部分：projection[row] = b0[row] + W0[row, 0:513] @ state513
    for (let row = 0; row < DANZERO_HIDDEN_DIM; row += 1) {
      const rowBase = row * DANZERO_INPUT_DIM;
      let sum = b0[row];
      for (let col = 0; col < DANZERO_STATE_DIM; col += 1) {
        sum += w0[rowBase + col] * state513[col];
      }
      projection[row] = sum;
    }

    const results = new Float32Array(actions54.length);
    const hidden = this.hiddenA;
    for (let index = 0; index < actions54.length; index += 1) {
      const action = actions54[index];
      if (action.length !== DANZERO_ACTION_DIM) {
        throw new Error(
          `DanZeroModel.predictBatchWithSharedState: 第 ${index} 个候选动作维度必须为 ${DANZERO_ACTION_DIM}，实际为 ${action.length}`,
        );
      }
      // 首层动作部分：k[row] = projection[row] + W0[row, 513:567] @ action54，再过 tanh
      for (let row = 0; row < DANZERO_HIDDEN_DIM; row += 1) {
        const rowBase = row * DANZERO_INPUT_DIM + DANZERO_STATE_DIM;
        let sum = projection[row];
        for (let col = 0; col < DANZERO_ACTION_DIM; col += 1) {
          sum += w0[rowBase + col] * action[col];
        }
        hidden[row] = Math.tanh(sum);
      }
      results[index] = this.forwardTail(hidden);
    }
    return results;
  }

  /** 通用 tanh 全连接层：output = tanh(W @ input + b)，float64 累加 */
  private applyTanhLayer(
    layerIndex: number,
    input: Float32Array | Float64Array,
    output: HiddenBuffer,
  ): void {
    const spec = DANZERO_LAYER_SPECS[layerIndex];
    const w = this.weightMatrices[layerIndex];
    const b = this.biasVectors[layerIndex];
    const inDim = spec.inputDim;
    for (let row = 0; row < spec.outputDim; row += 1) {
      const rowBase = row * inDim;
      let sum = b[row];
      for (let col = 0; col < inDim; col += 1) {
        sum += w[rowBase + col] * input[col];
      }
      output[row] = Math.tanh(sum);
    }
  }

  /**
   * 从首层 tanh 输出（512 维）继续执行 layer1..layer4 的 tanh 全连接
   * 与 layer5 的线性输出，返回 float32 标量 Q 值。
   * 中间结果在 hiddenA / hiddenB 两个缓冲间交替，不产生额外分配。
   */
  private forwardTail(layer0Output: HiddenBuffer): number {
    let current = layer0Output;
    let next = current === this.hiddenA ? this.hiddenB : this.hiddenA;
    for (let layer = 1; layer < DANZERO_NUM_LAYERS - 1; layer += 1) {
      this.applyTanhLayer(layer, current, next);
      const consumed = current;
      current = next;
      next = consumed;
    }
    // layer5: (1, 512) 线性输出层，无激活
    const lastIndex = DANZERO_NUM_LAYERS - 1;
    const w5 = this.weightMatrices[lastIndex];
    const b5 = this.biasVectors[lastIndex];
    let q = b5[0];
    for (let i = 0; i < DANZERO_HIDDEN_DIM; i += 1) {
      q += w5[i] * current[i];
    }
    return Math.fround(q);
  }
}

