import { describe, expect, it } from 'vitest';
import { mulberry32 } from '../../Deck';
import { comboKey } from '../adapter';
import { RandomAgent } from '../randomAgent';
import type { Card, Combo, Observation } from '../types';

const BASE_OBSERVATION: Observation = {
  hand: [],
  handCounts: { 0: 0, 1: 0, 2: 0, 3: 0 },
  playHistory: [],
  lastPlay: null,
  lastPlaySeat: null,
  finishedOrder: [],
  level: '2',
  tribute: null,
};

function fakeCombo(index: number): Combo {
  const card: Card = { id: `fake-${index}`, suit: 'spades', rank: '3' };
  return Object.freeze({
    type: 'single',
    cards: Object.freeze([card]),
    key: comboKey('single', 1, 3),
    size: 1,
    wildUsed: 0,
  });
}

const LEGAL_COMBOS: readonly Combo[] = [0, 1, 2, 3, 4].map((index) => fakeCombo(index));

describe('RandomAgent', () => {
  it('不 pass 时从 legal 里均匀随机选', () => {
    const draws = 5000;
    const agent = new RandomAgent({ rng: mulberry32(123), passProbability: 0 });
    const counts = new Map<Combo, number>();
    for (let i = 0; i < draws; i += 1) {
      const action = agent.chooseAction(BASE_OBSERVATION, LEGAL_COMBOS, true);
      expect(action).not.toBe('pass');
      if (action !== 'pass') counts.set(action, (counts.get(action) ?? 0) + 1);
    }
    expect(counts.size).toBe(LEGAL_COMBOS.length);
    // 均匀分布：每个组合期望 1000 次（标准差约 28），给 ±250 的宽容区间
    for (const combo of LEGAL_COMBOS) {
      const count = counts.get(combo) ?? 0;
      expect(count).toBeGreaterThan(750);
      expect(count).toBeLessThan(1250);
    }
  });

  it('canPass 为真时按概率 pass', () => {
    const draws = 4000;
    const passProbability = 0.4;
    const agent = new RandomAgent({ rng: mulberry32(456), passProbability });
    let passes = 0;
    for (let i = 0; i < draws; i += 1) {
      const action = agent.chooseAction(BASE_OBSERVATION, LEGAL_COMBOS, true);
      if (action === 'pass') passes += 1;
      else expect(LEGAL_COMBOS).toContain(action);
    }
    const ratio = passes / draws;
    expect(ratio).toBeGreaterThan(passProbability - 0.05);
    expect(ratio).toBeLessThan(passProbability + 0.05);
  });

  it('canPass 为假时绝不 pass（即使 passProbability = 1）', () => {
    const agent = new RandomAgent({ rng: mulberry32(789), passProbability: 1 });
    for (let i = 0; i < 500; i += 1) {
      const action = agent.chooseAction(BASE_OBSERVATION, LEGAL_COMBOS, false);
      expect(action).not.toBe('pass');
      if (action !== 'pass') expect(LEGAL_COMBOS).toContain(action);
    }
  });

  it('legal 为空：能 pass 时返回 pass，不能 pass 时抛错', () => {
    const agent = new RandomAgent({ rng: mulberry32(1) });
    expect(agent.chooseAction(BASE_OBSERVATION, [], true)).toBe('pass');
    expect(() => agent.chooseAction(BASE_OBSERVATION, [], false)).toThrowError();
  });

  it('固定随机种子下决策序列完全可复现', () => {
    const run = () => {
      const agent = new RandomAgent({ rng: mulberry32(2024), passProbability: 0.3 });
      const sequence: string[] = [];
      for (let i = 0; i < 300; i += 1) {
        const action = agent.chooseAction(BASE_OBSERVATION, LEGAL_COMBOS, i % 2 === 0);
        sequence.push(action === 'pass' ? 'pass' : (action.cards[0].id as string));
      }
      return sequence;
    };
    expect(run()).toEqual(run());
  });

  it('chooseTribute / chooseReturn 从合法集合中选且可复现', () => {
    const options: readonly Card[] = [
      { id: 'option-0', suit: 'spades', rank: '3' },
      { id: 'option-1', suit: 'spades', rank: '3' },
      { id: 'option-2', suit: 'spades', rank: '3' },
    ];
    const agent = new RandomAgent({ rng: mulberry32(99) });
    const picks: string[] = [];
    for (let i = 0; i < 300; i += 1) {
      const tribute = agent.chooseTribute(BASE_OBSERVATION, options);
      const returned = agent.chooseReturn(BASE_OBSERVATION, options);
      expect(options).toContain(tribute);
      expect(options).toContain(returned);
      picks.push(`${tribute.id}/${returned.id}`);
    }
    // 三个选项都应被选到
    for (const option of options) {
      expect(picks.some((pick) => pick.startsWith(`${option.id}/`))).toBe(true);
    }
    // 同种子可复现
    const repeat = new RandomAgent({ rng: mulberry32(99) });
    const firstTwo = picks.slice(0, 2);
    const replayed = firstTwo.map(() => {
      const tribute = repeat.chooseTribute(BASE_OBSERVATION, options);
      const returned = repeat.chooseReturn(BASE_OBSERVATION, options);
      return `${tribute.id}/${returned.id}`;
    });
    expect(replayed).toEqual(firstTwo);
    // 空集合抛错
    expect(() => agent.chooseTribute(BASE_OBSERVATION, [])).toThrowError();
    expect(() => agent.chooseReturn(BASE_OBSERVATION, [])).toThrowError();
  });
});
