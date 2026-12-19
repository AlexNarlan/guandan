/**
 * AI 智商引擎统一出口
 */

export type {
  AIDifficulty,
  AIDecision,
  AIPlayerObservation,
  AIStrategy,
  PublicPassRecord,
} from './types';
export { AI_DIFFICULTIES, AI_DIFFICULTY_LABELS } from './types';

export {
  decomposeHand,
  decomposeHandVariants,
  chooseSmartReturnCard,
  chooseSmartPriorityCard,
  patternGroupLabel,
  highValueCardIds,
  HIGH_VALUE_KINDS,
} from './HandDecomposer';
export type { DecomposedGroup, HandDecomposition, DecomposeContext } from './HandDecomposer';

export { decideNoviceAI } from './NoviceAI';
export {
  decideMediumAI,
  collectLeadChoices,
  collectFollowChoices,
  collectLegalCandidates,
  remainingHandCount,
  rankLeadChoices,
} from './MediumAI';
export { decideExpertAI, computeUnknownPool, sampleOpponentHands } from './ExpertAI';
export type { ExpertAIOptions } from './ExpertAI';

export {
  EXPERT_PIMC_CONFIG,
  MEDIUM_PIMC_CONFIG,
  PIMC_HARD_CAP_MS,
  ROLLOUT_MAX_MOVES,
  buildExpertOptions,
  buildMediumOptions,
  buildPimcOptions,
  decideRolloutTimeoutWinner,
  findWholeHandFinish,
  observationSeed,
  pickRolloutLead,
  remainingOfOpponents,
  rolloutPayoff,
  runPimcDecision,
  simulateFromCandidate,
} from './PimcEngine';
export type {
  PimcOption,
  PimcRuntimeOptions,
  PimcSearchConfig,
  PimcTier,
  RolloutOptions,
  RolloutOutcome,
} from './PimcEngine';

export {
  buildAIPlayerObservation,
  decideAI,
  tryApplyDecision,
  GuanDanAI,
} from './controller';
