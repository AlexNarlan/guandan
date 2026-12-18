import { describe, expect, it } from 'vitest';
import { BOMB_TIER } from '../types';
import type { Level } from '../types';
import { canBeat, canCardsBeat, evaluate, evaluateAll } from '../CardEvaluator';
import { dealCards, mulberry32 } from '../Deck';
import { findHintPlays } from '../HintEngine';
import { cards } from './helpers';

describe('HintEngine：检索能大过桌面的合法出牌', () => {
  const level: Level = '5';

  it('跟单张：返回所有能压过的单张，按点数从小到大排序', () => {
    const hand = cards('SA', 'SK', 'S9', 'S3', 'C4', 'D4', 'H5');
    const lastPlay = evaluate(cards('C9'), level)!;
    const options = findHintPlays(hand, level, lastPlay);
    expect(options.length).toBeGreaterThan(0);
    for (const option of options) {
      expect(option.cards.every((card) => hand.some((item) => item.id === card.id))).toBe(true);
      expect(canBeat(option.hand, lastPlay)).toBe(true);
      expect(option.isBomb).toBe(false);
    }
    const values = options.map((option) => option.hand.value);
    expect([...values].sort((a, b) => a - b)).toEqual(values);
    // 最小可行单张是 K（13），随后是 A（14）与级牌 / 逢人配（15）
    expect(options[0].hand.kind).toBe('single');
    expect(options[0].hand.value).toBe(13);
    expect(values).toEqual([13, 14, 15]);
  });

  it('跟对子：常规对子先于炸弹，炸弹内部按等级从小到大', () => {
    const hand = cards('S3', 'C3', 'S7', 'C7', 'D7', 'H7', 'S10', 'C10', 'SJ', 'DJ', 'H5');
    const lastPlay = evaluate(cards('S8', 'C8'), level)!;
    const options = findHintPlays(hand, level, lastPlay);
    const nonBombs = options.filter((option) => !option.isBomb);
    const bombs = options.filter((option) => option.isBomb);
    expect(nonBombs.map((option) => option.hand.kind)).toEqual(['pair', 'pair']);
    expect(nonBombs[0].hand.value).toBe(10);
    expect(nonBombs[1].hand.value).toBe(11);
    expect(bombs.map((option) => option.hand.bombTier)).toEqual([BOMB_TIER.FOUR, BOMB_TIER.FIVE]);
    const firstBombIndex = options.findIndex((option) => option.isBomb);
    expect(firstBombIndex).toBeGreaterThan(0);
    expect(options.slice(firstBombIndex).every((option) => option.isBomb)).toBe(true);
    for (const option of options) {
      expect(canBeat(option.hand, lastPlay)).toBe(true);
      expect(option.cards.every((card) => hand.some((item) => item.id === card.id))).toBe(true);
    }
  });

  it('无牌可压：返回空数组', () => {
    const hand = cards('S3', 'C4', 'D5', 'S6');
    const lastPlay = evaluate(cards('SA', 'CA'), level)!;
    expect(findHintPlays(hand, level, lastPlay)).toEqual([]);
  });

  it('逢人配补齐：单张 + 逢人配可组成更大的对子', () => {
    const hand = cards('S9', 'H5');
    const lastPlay = evaluate(cards('S8', 'C8'), level)!;
    const options = findHintPlays(hand, level, lastPlay);
    expect(options).toHaveLength(1);
    expect(options[0].hand.kind).toBe('pair');
    expect(options[0].hand.value).toBe(9);
    expect(options[0].wildsUsed).toBe(1);
    expect(options[0].cards).toHaveLength(2);
  });

  it('跟顺子：按序列最大值从小到大给出可选顺子', () => {
    const lv: Level = '9';
    const hand = cards('S3', 'C4', 'D5', 'S6', 'C7', 'S8', 'C8');
    const lastPlay = evaluate(cards('S2', 'C3', 'D4', 'S5', 'C6'), lv)!;
    expect(lastPlay.kind).toBe('straight');
    const options = findHintPlays(hand, lv, lastPlay);
    expect(options.length).toBeGreaterThanOrEqual(2);
    expect(options.every((option) => option.hand.kind === 'straight')).toBe(true);
    expect(options[0].hand.value).toBe(7);
    expect(options[1].hand.value).toBe(8);
    for (const option of options) expect(canBeat(option.hand, lastPlay)).toBe(true);
  });

  it('领出（桌面为空）：所有合法牌型按代价排序，炸弹（含天王炸）垫底', () => {
    const hand = cards('SA', 'SK', 'S9', 'C9', 'D9', 'H9', 'BJ', 'BJ', 'LJ', 'LJ');
    const options = findHintPlays(hand, level, null);
    expect(options.length).toBeGreaterThan(0);
    const firstBomb = options.findIndex((option) => option.isBomb);
    expect(firstBomb).toBeGreaterThan(0);
    expect(options.slice(firstBomb).every((option) => option.isBomb)).toBe(true);
    const last = options[options.length - 1];
    expect(last.hand.kind).toBe('jokerBomb');
    expect(last.hand.bombTier).toBe(BOMB_TIER.JOKER);
    // 非炸弹内部按点数从小到大
    const nonBombValues = options.slice(0, firstBomb).map((option) => option.hand.value);
    expect([...nonBombValues].sort((a, b) => a - b)).toEqual(nonBombValues);
  });

  it('真实发牌（多组种子）：每条提示都合法、不重复且确实能压过桌面', () => {
    const levels: Level[] = ['2', '5', '9', 'K'];
    for (let seed = 1; seed <= 8; seed += 1) {
      const lv = levels[seed % levels.length];
      const deal = dealCards(lv, mulberry32(seed * 521));
      const hand = deal.hands.south;
      const targets = [null, evaluate(cards('S7'), lv)!, evaluate(cards('C7', 'D7'), lv)!];
      for (const lastPlay of targets) {
        const options = findHintPlays(hand, lv, lastPlay);
        for (const option of options) {
          const ids = option.cards.map((card) => card.id);
          expect(new Set(ids).size).toBe(ids.length);
          expect(ids.every((id) => hand.some((card) => card.id === id))).toBe(true);
          expect(evaluateAll(option.cards, lv).length).toBeGreaterThan(0);
          if (lastPlay) expect(canCardsBeat(option.cards, lastPlay, lv)).toBe(true);
        }
        const keys = options.map(
          (option) =>
            `${option.hand.kind}|${option.hand.length}|${option.hand.bombTier}|${option.hand.value}`,
        );
        expect(new Set(keys).size).toBe(keys.length);
      }
    }
  });
});
