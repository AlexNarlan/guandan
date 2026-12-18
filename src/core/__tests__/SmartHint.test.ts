import { describe, expect, it } from 'vitest';
import type { Level } from '../types';
import { canBeat, evaluate } from '../CardEvaluator';
import { findSmartHintPlays } from '../SmartHint';
import { decomposeHand } from '../ai/HandDecomposer';
import { cards } from './helpers';

describe('SmartHint：复用拆牌方案的智能提示', () => {
  it('跟单张：有普通单张可用时，绝不为了出单张拆散同花顺', () => {
    const level: Level = '3';
    const sf = cards('S5', 'S6', 'S7', 'S8', 'S9'); // 同花顺 5-9（♠5 属于同花顺）
    const freeFives = cards('C5', 'D5');
    const hand = [...sf, ...freeFives];
    const lastPlay = evaluate(cards('C4'), level)!;

    const hints = findSmartHintPlays(hand, level, lastPlay);
    expect(hints.length).toBeGreaterThan(0);
    expect(hints[0].hand.kind).toBe('single');
    expect(hints[0].hand.value).toBe(5);
    // 首选应为自由 5，而不是同花顺里的 ♠5
    expect(hints[0].cards[0].id).not.toBe(sf[0].id);

    const sfIds = new Set(sf.map((card) => card.id));
    for (const hint of hints.filter((item) => item.hand.kind === 'single')) {
      expect(hint.cards.some((card) => sfIds.has(card.id))).toBe(false);
    }
    for (const hint of hints) {
      expect(canBeat(hint.hand, lastPlay)).toBe(true);
      expect(hint.hardBreak).toBe(false);
    }
  });

  it('跟对子：优先用另外两张自由的 5 组成对子，而不是拆同花顺', () => {
    const level: Level = '3';
    const sf = cards('S5', 'S6', 'S7', 'S8', 'S9');
    const freeFives = cards('C5', 'D5');
    const hand = [...sf, ...freeFives];
    const lastPlay = evaluate(cards('C4', 'D4'), level)!;

    const hints = findSmartHintPlays(hand, level, lastPlay);
    const pairHints = hints.filter((hint) => hint.hand.kind === 'pair');
    expect(pairHints.length).toBeGreaterThan(0);
    const freeIds = new Set(freeFives.map((card) => card.id));
    const sfIds = new Set(sf.map((card) => card.id));
    expect(pairHints[0].cards.every((card) => freeIds.has(card.id))).toBe(true);
    expect(pairHints[0].cards.some((card) => sfIds.has(card.id))).toBe(false);
  });

  it('领出：优先推荐孤立小单，不为了出单张拆炸弹；炸弹排在常规牌型之后', () => {
    const level: Level = '2';
    const hand = cards('S3', 'C4', 'S9', 'C9', 'D9', 'H9', 'SK');
    const hints = findSmartHintPlays(hand, level, null);
    expect(hints.length).toBeGreaterThan(0);
    expect(hints[0].hand.kind).toBe('single');
    expect(hints[0].hand.value).toBe(3);

    const bombIds = new Set(
      decomposeHand(hand, level)
        .groups.filter((group) => group.isBomb)
        .flatMap((group) => group.cards.map((card) => card.id)),
    );
    expect(bombIds.size).toBe(4);
    // 单张推荐中绝不出现拆炸弹的 9
    for (const hint of hints.filter((item) => item.hand.kind === 'single')) {
      expect(hint.cards.some((card) => bombIds.has(card.id))).toBe(false);
    }
    const firstBomb = hints.findIndex((hint) => hint.isBomb);
    expect(firstBomb).toBeGreaterThan(0);
    expect(hints.slice(firstBomb).every((hint) => hint.isBomb)).toBe(true);
  });

  it('无牌可压时返回空数组', () => {
    const hand = cards('S3', 'C4');
    const lastPlay = evaluate(cards('SA', 'CA'), '5')!;
    expect(findSmartHintPlays(hand, '5', lastPlay)).toEqual([]);
  });
});
