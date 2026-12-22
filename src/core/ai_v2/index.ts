/**
 * AI v2 统一出口（M0：类型、适配层、随机 Agent、对局测试驱动）
 */

export type {
  Agent,
  AgentAction,
  Card,
  Combo,
  ComboType,
  Level,
  NormalRank,
  Observation,
  ObservationTeamLevels,
  PlayRecord,
  Rank,
  Seat,
  Suit,
  TeamId,
  TributeExchangeRecord,
  TributeObservation,
} from './types';
export { BOMB_CLASS_TYPES, NEXT_SEAT, PARTNER_SEAT, PREV_SEAT, SEATS, SELF_SEAT } from './types';

export type { AIConfig } from './config';
export { DEFAULT_AI_CONFIG, loadAIConfig, serializeAIConfig } from './config';

export {
  ENGINE_SEAT_ORDER,
  engineSeatMap,
  engineSeatOf,
  isOpponentSeat,
  nextSeatOf,
  partnerSeatOf,
  previousSeatOf,
  relativeSeatMap,
  relativeSeatOf,
} from './seats';

export {
  COMBO_KEY_STRIDE,
  beats,
  bombTierOf,
  comboBaseOf,
  comboBombTier,
  comboClassBase,
  comboFromHand,
  comboKey,
  comboPointOf,
  evaluatedHandOf,
  isBombClass,
  isBombClassType,
  legalActions,
  legalCombos,
  observeTributeChoice,
  observeRound,
  returnCardOptions,
  tributeCardOptions,
} from './adapter';
export type { LegalActions, ObserveOptions } from './adapter';

export { Belief, OTHER_SEATS } from './belief';
export type { BeliefSnapshot, HiddenHands, OtherSeat } from './belief';

export {
  bestDecomposition,
  classifyDecomposition,
  clearDecomposeCache,
  comboWildWaste,
  decompose,
  estimateHands,
  greedyDecompose,
  handScore,
} from './decompose';
export type { Decomposition, HandComposition } from './decompose';

export {
  HeuristicAgent,
  afterPlayProfile,
  allowBomb,
  buildContext,
  canBridgePartnerPlay,
  comboIdKey,
  countBrokenCombos,
  countBrokenCombosWithControl,
  createRuleInput,
  decideAction,
  evaluateFollow,
  filterH2,
  filterH3,
  filterH4,
  filterH5,
  filterH6,
  filterH7,
  filterH8,
  findWholeHandFinish,
  followScore,
  fullHouseWingOf,
  handProfile,
  isProtectedWingFullHouse,
  leadScore,
  minimalBeatingPoint,
  passRisk,
  passScore,
  preselectFollowCandidates,
  remainingDecomposition,
} from './decision';

export { chooseReturnCard, chooseTributeCard, isolationOfCard, returnScore } from './tribute';

export { GameSimulator } from './simulator';
export type { SimulatorSnapshot } from './simulator';
export { evaluateLeaf } from './leafEvaluation';
export type { LeafScoreCache } from './leafEvaluation';
export { buildSearchRoot, searchBest, seedForObservation } from './search';

export {
  DIFFICULTIES,
  DIFFICULTY_CONFIGS,
  DIFFICULTY_LABELS,
  DIFFICULTY_OVERRIDES,
  configForDifficulty,
  pickWithNoise,
  suggestedDelayMs,
} from './difficulty';
export type { Difficulty, ScoredAction } from './difficulty';
export type { SearchBestOptions, SearchRootInfo } from './search';

export type {
  AfterPlayProfile,
  BrokenComboStats,
  Decision,
  FollowScoreDetail,
  FullHouseWing,
  GameContext,
  GameMode,
  HandProfile,
  HeuristicAgentOptions,
  RuleInput,
  TeamRole,
} from './decision';

export { DEFAULT_RANDOM_PASS_PROBABILITY, RandomAgent } from './randomAgent';
export type { RandomAgentOptions } from './randomAgent';

export {
  DEFAULT_MAX_ACTIONS,
  DeadlockError,
  IllegalActionError,
  playDealtRound,
  playRound,
  rankingFromResult,
} from './harness';
export type {
  DealtRoundOptions,
  HarnessOptions,
  HarnessResult,
  Ranking,
  RoundSetup,
} from './harness';
