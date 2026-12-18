import { describe, expect, it } from 'vitest';
import type { Level } from '../types';
import { canBeat, evaluate } from '../CardEvaluator';
import { smartSelectForCard } from '../SmartSelect';
import { decomposeHand } from '../ai/HandDecomposer';
import { cards } from './helpers';

describe('SmartSelect：智能选牌与关键避让', () => {
  const level: Level = '3';

  /** 同花顺 5-9（♠5 属于同花顺）+ 另外两张自由的 5 */
  function setupThreeFives() {
    const sf = cards('S5', 'S6', 'S7', 'S8', 'S9');
    const freeFives = cards('C5', 'D5');
    const hand = [...sf, ...freeFives];
    const decomposition = decomposeHand(hand, level);
    const sfGroup = decomposition.groups.find((group) => group.kind === 'straightFlush')!;
    const sfFive = sfGroup.cards.find((card) => card.rank === '5')!;
    return { sf, freeFives, hand, decomposition, sfFive };
  }

  it('跟对子：手里 3 张 5，点同花顺里那张 5 也自动避开它，改选另外两张自由的 5 组成对子', () => {
    const { sf, freeFives, hand, decomposition, sfFive } = setupThreeFives();
    const lastPlay = evaluate(cards('C4', 'D4'), level)!;

    const result = smartSelectForCard({
      hand,
      level,
      lastPlay,
      clickedCardId: sfFive.id,
      decomposition,
    });
    expect(result).not.toBeNull();
    expect(result!.hand.kind).toBe('pair');
    expect(result!.hand.value).toBe(5);
    expect(result!.cards.map((card) => card.id).sort()).toEqual(
      freeFives.map((card) => card.id).sort(),
    );
    const sfIds = new Set(sf.map((card) => card.id));
    expect(result!.cards.some((card) => sfIds.has(card.id))).toBe(false);
    expect(canBeat(result!.hand, lastPlay)).toBe(true);
  });

  it('跟对子：点击自由的那张 5，同样凑出两张自由 5 的对子并包含所点的牌', () => {
    const { freeFives, hand, decomposition } = setupThreeFives();
    const lastPlay = evaluate(cards('C4', 'D4'), level)!;
    const clicked = freeFives[0];

    const result = smartSelectForCard({
      hand,
      level,
      lastPlay,
      clickedCardId: clicked.id,
      decomposition,
    });
    expect(result).not.toBeNull();
    expect(result!.hand.kind).toBe('pair');
    expect(result!.cards).toHaveLength(2);
    expect(result!.cards.some((card) => card.id === clicked.id)).toBe(true);
    expect(result!.cards.every((card) => freeFives.some((item) => item.id === card.id))).toBe(true);
  });

  it('跟单张：点同花顺里的 5 自动改选自由的 5 单张', () => {
    const { sf, hand, decomposition, sfFive } = setupThreeFives();
    const lastPlay = evaluate(cards('C4'), level)!;

    const result = smartSelectForCard({
      hand,
      level,
      lastPlay,
      clickedCardId: sfFive.id,
      decomposition,
    });
    expect(result).not.toBeNull();
    expect(result!.hand.kind).toBe('single');
    expect(result!.hand.value).toBe(5);
    expect(result!.cards).toHaveLength(1);
    expect(result!.cards[0].id).not.toBe(sfFive.id);
    expect(sf.some((card) => card.id === result!.cards[0].id)).toBe(false);
  });

  it('同牌型凑不出时，自动用包含该点数的炸弹压上', () => {
    const bombHand = cards('S5', 'C5', 'D5', 'H5');
    const lastPlay = evaluate(cards('SA'), level)!;
    const result = smartSelectForCard({
      hand: bombHand,
      level,
      lastPlay,
      clickedCardId: bombHand[0].id,
      decomposition: decomposeHand(bombHand, level),
    });
    expect(result).not.toBeNull();
    expect(result!.hand.bombTier).toBeGreaterThan(0);
    expect(result!.cards).toHaveLength(4);
  });

  it('无任何能管上的组合时返回 null（回退为普通单张点选）', () => {
    const hand = cards('S3', 'C4');
    const lastPlay = evaluate(cards('CA', 'DA'), level)!;
    expect(
      smartSelectForCard({
        hand,
        level,
        lastPlay,
        clickedCardId: hand[0].id,
        decomposition: decomposeHand(hand, level),
      }),
    ).toBeNull();
  });
});
