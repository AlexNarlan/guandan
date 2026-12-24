/**
 * DanZero（方案 B：纯二进制 Q 网络）统一出口
 */

export {
  DANZERO_ACTION_DIM,
  DANZERO_HIDDEN_DIM,
  DANZERO_INPUT_DIM,
  DANZERO_LAYER_SPECS,
  DANZERO_NUM_LAYERS,
  DANZERO_STATE_DIM,
  DANZERO_TOTAL_BYTES,
  DANZERO_TOTAL_FLOATS,
  DanZeroModel,
} from './DanZeroModel';
export type {
  DanZeroLayerSpec,
  DanZeroModelBackend,
  DanZeroModelOptions,
  DanZeroWeightSource,
} from './DanZeroModel';

export {
  DanZeroWasmKernel,
  KERNEL_ACTION_DIM,
  KERNEL_INPUT_DIM,
  KERNEL_STATE_DIM,
  KERNEL_TOTAL_BYTES,
  KERNEL_TOTAL_FLOATS,
} from './wasm/kernel';
export type {
  DanZeroWasmKernelSource,
  DanZeroWasmWeightSource,
} from './wasm/kernel';

export {
  DANZERO_BIG_JOKER_SLOT,
  DANZERO_CARD_SLOTS,
  DANZERO_SMALL_JOKER_SLOT,
  DANZERO_STATE_BLOCKS,
  DANZERO_SUIT_INDEX,
  DANZERO_UNIVERSAL_DIM,
  card2array,
  cardSlotOf,
  encodeAction,
  encodeState,
  getUseMinusOneForPassOnly,
  procUniversal,
  proc_universal,
  setPlayedBlocksTraceSink,
  setUseMinusOneForPassOnly,
} from './DanZeroEncoder';

export { isRolloutWindow, totalCardsOf } from './DanZeroSearchEngine';
export type { DanZeroRolloutStats } from './DanZeroSearchEngine';
export type {
  DanZeroEncodeOptions,
  DanZeroFeatureBlock,
  DanZeroLevelContext,
  DanZeroPlayedBlockTrace,
  PlayedBlocksTraceSink,
} from './DanZeroEncoder';

export { DEFAULT_DANZERO_MODEL_URL, DanZeroAgent } from './DanZeroAgent';
export type { DanZeroAgentOptions } from './DanZeroAgent';

export { DanZeroSearchAgent } from './DanZeroSearchAgent';
export type { DanZeroSearchAgentOptions } from './DanZeroSearchAgent';
