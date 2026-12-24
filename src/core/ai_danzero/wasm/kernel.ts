/**
 * DanZeroWasmKernel：`wasm/danzero_kernel.wasm` 的加载与调用封装（手写线性内存 ABI）。
 *
 * 设计：
 * - 无 wasm-bindgen：只用 `WebAssembly.instantiate` + 导出的线性内存与裸指针函数；
 * - 权重一次性拷入线性内存（5.37 MB），`dz_init` 绑定后所有前向都直接读写线性内存；
 * - 初始化阶段做完全部 `dz_alloc`（之后不再分配 → 内存不再增长 → 视图稳定）；
 *   批量缓冲仍保留「超容量时重新分配」的兜底（极端大 batch）；
 * - 数值口径与 Rust 内核一致：SIMD 4 路 f32 累加，与 JS 侧 f64 累加的差异在 1e-6 量级。
 *
 * 该文件不依赖 `DanZeroModel.ts`（避免循环依赖），维度常量由单测与
 * `DanZeroModel.ts` 的导出常量互相守卫。
 */

/** 内核 ABI 约定的维度（必须与 DanZeroModel.ts / kernel.rs 一致，单测守卫） */
export const KERNEL_INPUT_DIM = 567;
export const KERNEL_STATE_DIM = 513;
export const KERNEL_ACTION_DIM = 54;
export const KERNEL_TOTAL_FLOATS = 1_341_953;
export const KERNEL_TOTAL_BYTES = KERNEL_TOTAL_FLOATS * 4;

/** 批量缓冲初始容量（候选动作个数；合法动作一般 ≤ 30） */
const INITIAL_BATCH_CAPACITY = 64;

/** 内核字节来源：Node 下可直接传 Buffer / ArrayBuffer；浏览器可传 fetch 得到的 bytes 或已编译 Module */
export type DanZeroWasmKernelSource = BufferSource | WebAssembly.Module;

/** 权重字节来源（与 DanZeroModel 构造参数一致） */
export type DanZeroWasmWeightSource = ArrayBuffer | ArrayBufferView;

interface KernelExports {
  readonly memory: WebAssembly.Memory;
  readonly dz_alloc: (bytes: number) => number;
  readonly dz_init: (weightsPtr: number, weightsLen: number) => number;
  readonly dz_predict_batch: (
    statePtr: number,
    actionsPtr: number,
    count: number,
    outPtr: number,
  ) => number;
  readonly dz_predict_single: (inputPtr: number, outPtr: number) => number;
  readonly dz_total_floats: () => number;
}

function bytesOf(source: ArrayBuffer | ArrayBufferView): Uint8Array {
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  return new Uint8Array(source.buffer as ArrayBufferLike, source.byteOffset, source.byteLength);
}

function bytesOfWeights(source: DanZeroWasmWeightSource): Uint8Array {
  const bytes = bytesOf(source);
  if (bytes.byteLength !== KERNEL_TOTAL_BYTES) {
    throw new Error(
      `DanZeroWasmKernel: 权重字节数必须为 ${KERNEL_TOTAL_BYTES}（${KERNEL_TOTAL_FLOATS} 个 float32，无文件头），实际为 ${bytes.byteLength}`,
    );
  }
  return bytes;
}

export class DanZeroWasmKernel {
  private readonly memory: WebAssembly.Memory;
  private readonly ex: KernelExports;
  private readonly statePtr: number;
  private readonly inputPtr: number;
  private readonly scalarOutPtr: number;
  private actionsPtr: number;
  private outPtr: number;
  private actionsCapacity: number;

  private constructor(instance: WebAssembly.Instance, weights: DanZeroWasmWeightSource) {
    const exports = instance.exports as unknown as Partial<KernelExports>;
    if (
      exports.memory === undefined ||
      typeof exports.dz_alloc !== 'function' ||
      typeof exports.dz_init !== 'function' ||
      typeof exports.dz_predict_batch !== 'function' ||
      typeof exports.dz_predict_single !== 'function' ||
      typeof exports.dz_total_floats !== 'function'
    ) {
      throw new Error('DanZeroWasmKernel: wasm 导出不完整（缺少 ABI 符号）');
    }
    const ex = exports as KernelExports;
    if (ex.dz_total_floats() !== KERNEL_TOTAL_FLOATS) {
      throw new Error(
        `DanZeroWasmKernel: 内核权重布局不一致（dz_total_floats=${ex.dz_total_floats()}，期望 ${KERNEL_TOTAL_FLOATS}）`,
      );
    }
    this.memory = ex.memory;
    this.ex = ex;

    const weightsBytes = bytesOfWeights(weights);

    // 先完成全部一次性分配（可能触发 memory.grow → 之后再取新视图写权重）
    const weightsPtr = this.alloc(KERNEL_TOTAL_BYTES, 'weights');
    this.statePtr = this.alloc(KERNEL_STATE_DIM * 4, 'state');
    this.inputPtr = this.alloc(KERNEL_INPUT_DIM * 4, 'input');
    this.scalarOutPtr = this.alloc(4, 'scalarOut');
    this.actionsCapacity = INITIAL_BATCH_CAPACITY;
    this.actionsPtr = this.alloc(this.actionsCapacity * KERNEL_ACTION_DIM * 4, 'actions');
    this.outPtr = this.alloc(this.actionsCapacity * 4, 'out');

    // 权重拷入线性内存后绑定（逐字节拷贝，不依赖 views 的 4 字节对齐）
    const weightsCopy = new Uint8Array(weightsBytes.byteLength);
    weightsCopy.set(weightsBytes);
    new Uint8Array(this.memory.buffer, weightsPtr, KERNEL_TOTAL_BYTES).set(weightsCopy);
    const rc = ex.dz_init(weightsPtr, KERNEL_TOTAL_FLOATS);
    if (rc !== 0) {
      throw new Error(`DanZeroWasmKernel: dz_init 失败（rc=${rc}）`);
    }
  }

  /**
   * 同步实例化（Node / 已编译 Module 场景）。
   * 浏览器主线程对较大模块的同步编译可能被限制，建议用 `instantiateAsync`。
   */
  static instantiate(
    kernel: DanZeroWasmKernelSource,
    weights: DanZeroWasmWeightSource,
  ): DanZeroWasmKernel {
    const module = kernel instanceof WebAssembly.Module ? kernel : new WebAssembly.Module(kernel);
    const instance = new WebAssembly.Instance(module, {});
    return new DanZeroWasmKernel(instance, weights);
  }

  /** 尝试实例化；任何失败返回 null（调用方据此回退 js 后端） */
  static tryInstantiate(
    kernel: DanZeroWasmKernelSource,
    weights: DanZeroWasmWeightSource,
  ): DanZeroWasmKernel | null {
    try {
      return DanZeroWasmKernel.instantiate(kernel, weights);
    } catch {
      return null;
    }
  }

  /**
   * 异步实例化（浏览器友好）：`WebAssembly.compile` 不阻塞主线程；
   * kernel / weights 可为 BufferSource、已编译 Module，或 fetch 的 Response（或 Promise<Response>）。
   */
  static async instantiateAsync(
    kernel: DanZeroWasmKernelSource | Response | Promise<Response>,
    weights: DanZeroWasmWeightSource | Response | Promise<Response>,
  ): Promise<DanZeroWasmKernel> {
    const resolvedKernel = await kernel;
    let module: WebAssembly.Module;
    if (resolvedKernel instanceof WebAssembly.Module) {
      module = resolvedKernel;
    } else if (resolvedKernel instanceof ArrayBuffer || ArrayBuffer.isView(resolvedKernel)) {
      module = await WebAssembly.compile(resolvedKernel as BufferSource);
    } else {
      module = await WebAssembly.compile(await (resolvedKernel as Response).arrayBuffer());
    }
    const instance = await WebAssembly.instantiate(module, {});
    const resolvedWeights = await weights;
    const weightSource: DanZeroWasmWeightSource =
      resolvedWeights instanceof Response
        ? await resolvedWeights.arrayBuffer()
        : (resolvedWeights as DanZeroWasmWeightSource);
    return new DanZeroWasmKernel(instance, weightSource);
  }

  /** 当前批量缓冲容量（候选动作个数上限，超出会重新分配） */
  get batchCapacity(): number {
    return this.actionsCapacity;
  }

  /** 单条 567 维特征前向（= 状态 513 + 单动作 54） */
  predict(input567: Float32Array): number {
    if (input567.length !== KERNEL_INPUT_DIM) {
      throw new Error(
        `DanZeroModel.predict: 输入特征维度必须为 ${KERNEL_INPUT_DIM}，实际为 ${input567.length}`,
      );
    }
    this.f32View(this.inputPtr, KERNEL_INPUT_DIM).set(input567);
    const rc = this.ex.dz_predict_single(this.inputPtr, this.scalarOutPtr);
    if (rc !== 0) throw new Error(`DanZeroWasmKernel.predict: dz_predict_single 失败（rc=${rc}）`);
    return this.f32View(this.scalarOutPtr, 1)[0];
  }

  /** 共享状态的批量前向：state(513) × actions(count×54) → Q(count) */
  predictBatchWithSharedState(
    state513: Float32Array,
    actions54: readonly Float32Array[],
  ): Float32Array {
    if (state513.length !== KERNEL_STATE_DIM) {
      throw new Error(
        `DanZeroModel.predictBatchWithSharedState: 状态特征维度必须为 ${KERNEL_STATE_DIM}，实际为 ${state513.length}`,
      );
    }
    const count = actions54.length;
    if (count === 0) return new Float32Array(0);
    this.ensureBatchCapacity(count);
    this.f32View(this.statePtr, KERNEL_STATE_DIM).set(state513);
    const actionsView = this.f32View(this.actionsPtr, count * KERNEL_ACTION_DIM);
    for (let index = 0; index < count; index += 1) {
      const action = actions54[index];
      if (action.length !== KERNEL_ACTION_DIM) {
        throw new Error(
          `DanZeroModel.predictBatchWithSharedState: 第 ${index} 个候选动作维度必须为 ${KERNEL_ACTION_DIM}，实际为 ${action.length}`,
        );
      }
      actionsView.set(action, index * KERNEL_ACTION_DIM);
    }
    const rc = this.ex.dz_predict_batch(this.statePtr, this.actionsPtr, count, this.outPtr);
    if (rc !== 0) {
      throw new Error(`DanZeroWasmKernel.predictBatchWithSharedState: dz_predict_batch 失败（rc=${rc}）`);
    }
    return this.f32View(this.outPtr, count).slice();
  }

  /** 线性内存里的 f32 视图（每次重新取，避免 memory.grow 后旧 buffer 失效） */
  private f32View(ptr: number, length: number): Float32Array {
    return new Float32Array(this.memory.buffer, ptr, length);
  }

  private alloc(bytes: number, label: string): number {
    const ptr = this.ex.dz_alloc(bytes);
    if (!ptr) throw new Error(`DanZeroWasmKernel: dz_alloc(${label}) 失败`);
    return ptr;
  }

  /** 批量缓冲扩容（容量翻倍直到足够；旧缓冲弃用，占用很小） */
  private ensureBatchCapacity(count: number): void {
    if (count <= this.actionsCapacity) return;
    let capacity = this.actionsCapacity;
    while (capacity < count) capacity *= 2;
    this.actionsPtr = this.alloc(capacity * KERNEL_ACTION_DIM * 4, 'actions-grow');
    this.outPtr = this.alloc(capacity * 4, 'out-grow');
    this.actionsCapacity = capacity;
  }
}
