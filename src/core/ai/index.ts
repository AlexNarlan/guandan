/**
 * AI 智商引擎统一出口（第 4B 阶段）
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
} from './MediumAI';
export { decideExpertAI, computeUnknownPool, sampleOpponentHands } from './ExpertAI';
export type { ExpertAIOptions } from './ExpertAI';

export {
  buildAIPlayerObservation,
  decideAI,
  tryApplyDecision,
  GuanDanAI,
} from './controller';
