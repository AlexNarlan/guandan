/**
 * 智能选牌：桌面已有上家牌型且玩家当前未选中任何牌时，玩家只点一张牌，
 * 系统自动凑齐并选中能管上的对应组合（对子 / 三张 / 顺子 / 炸弹…）。
 *
 * 关键避让：
 * 若手里的同点数牌中有几张属于当前拆牌方案的“高价值组合”（同花顺 / 炸弹 / 钢板 /
 * 三连对 / 顺子），优先挑选【自由的牌】凑组合，绝不为了管牌去拆同花顺。
 * 例如手里有 3 张 5，其中 1 张是同花顺里的 ♠5，系统会优先选中另外两张自由的 5。
 */

import { BOMB_TIER } from './types';
import type { Card, EvaluatedHand, Level } from './types';
import { isWildCard } from './CardEvaluator';
import { collectHintPlays } from './HintEngine';
import type { HintPlay } from './HintEngine';
import { decomposeHand, highValueCardIds } from './ai/HandDecomposer';
import type { HandDecomposition } from './ai/HandDecomposer';

export interface SmartSelectInput {
  /** 当前手牌 */
  readonly hand: readonly Card[];
  /** 当前级数 */
  readonly level: Level;
  /** 桌面当前最大牌型（必须已有上家出牌） */
  readonly lastPlay: EvaluatedHand;
  /** 玩家点选的那张牌 */
  readonly clickedCardId: string;
  /** 当前拆牌方案（用于识别高价值组合）；缺省时使用最优拆牌 */
  readonly decomposition?: HandDecomposition | null;
}

export interface SmartSelectResult {
  readonly cards: readonly Card[];
  readonly hand: EvaluatedHand;
}

interface ScoredOption {
  readonly play: HintPlay;
  readonly protectedCount: number;
  readonly containsClicked: boolean;
}

function optionSignature(play: HintPlay): string {
  return play.cards
    .map((card) => card.id)
    .sort()
    .join('|');
}

/**
 * 智能选牌核心：返回应当自动选中的完整组合；无法凑出可管上的组合时返回 null
 * （调用方回退为普通的单张点选）。
 */
export function smartSelectForCard(input: SmartSelectInput): SmartSelectResult | null {
  const { hand, level, lastPlay, clickedCardId } = input;
  const clicked = hand.find((card) => card.id === clickedCardId);
  if (!clicked) return null;

  const plan = input.decomposition ?? decomposeHand(hand, level);
  const protectedIds = highValueCardIds(plan);
  const clickedIsWild = isWildCard(clicked, level);

  // 自由牌排在前面（同点数内），保证凑组合时优先使用不属于高价值组合的牌
  const orderedHand = [...hand].sort((a, b) => {
    const aProtected = protectedIds.has(a.id) ? 1 : 0;
    const bProtected = protectedIds.has(b.id) ? 1 : 0;
    return aProtected - bProtected;
  });

  const candidates = collectHintPlays(orderedHand, level, lastPlay);
  if (candidates.length === 0) return null;

  const involvesClickedRank = (play: HintPlay): boolean =>
    play.cards.some(
      (card) =>
        card.id === clicked.id || (!clickedIsWild && card.rank === clicked.rank),
    );

  const isBombTarget = lastPlay.bombTier > BOMB_TIER.NONE;

  // 优先凑与桌面同牌型、同张数的组合
  let options = candidates.filter((play) => {
    if (!involvesClickedRank(play)) return false;
    if (isBombTarget) return play.hand.bombTier > BOMB_TIER.NONE;
    return (
      play.hand.bombTier === BOMB_TIER.NONE &&
      play.hand.kind === lastPlay.kind &&
      play.hand.length === lastPlay.length
    );
  });

  // 同牌型凑不出时，允许用包含该点数的炸弹压上
  if (options.length === 0 && !isBombTarget) {
    options = candidates.filter(
      (play) => play.hand.bombTier > BOMB_TIER.NONE && involvesClickedRank(play),
    );
  }

  if (options.length === 0) return null;

  const scored: ScoredOption[] = options.map((play) => {
    let protectedCount = 0;
    let containsClicked = false;
    for (const card of play.cards) {
      if (protectedIds.has(card.id)) protectedCount += 1;
      if (card.id === clicked.id) containsClicked = true;
    }
    return { play, protectedCount, containsClicked };
  });

  scored.sort((a, b) => {
    // 1. 尽量不碰高价值组合（避开同花顺里那张 5）
    if (a.protectedCount !== b.protectedCount) return a.protectedCount - b.protectedCount;
    // 2. 尽量包含玩家真正点击的那张牌
    if (a.containsClicked !== b.containsClicked) return a.containsClicked ? -1 : 1;
    // 3. 少用逢人配
    if (a.play.wildsUsed !== b.play.wildsUsed) return a.play.wildsUsed - b.play.wildsUsed;
    // 4. 用尽量小的牌管上
    if (a.play.hand.value !== b.play.hand.value) return a.play.hand.value - b.play.hand.value;
    if (a.play.hand.length !== b.play.hand.length) {
      return a.play.hand.length - b.play.hand.length;
    }
    const aSig = optionSignature(a.play);
    const bSig = optionSignature(b.play);
    if (aSig === bSig) return 0;
    return aSig < bSig ? -1 : 1;
  });

  const best = scored[0].play;
  return { cards: [...best.cards], hand: best.hand };
}
