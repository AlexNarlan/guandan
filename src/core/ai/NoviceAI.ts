/**
 * 初级 AI（新手陪练）
 *
 * 沿用基础贪心逻辑：领出最小单张 / 对子，跟牌用能压过的最小牌，
 * 缺乏 2v2 配合与留炸意识。严格只接收 AIPlayerObservation。
 */

import { decideBasicBot } from '../BasicBot';
import type { AIDecision, AIPlayerObservation } from './types';

export function decideNoviceAI(observation: AIPlayerObservation): AIDecision {
  return decideBasicBot({
    hand: observation.hand,
    level: observation.level,
    lastPlay: observation.lastPlay,
  });
}
