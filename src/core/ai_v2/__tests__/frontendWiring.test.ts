import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { dealCards, mulberry32 } from '../../Deck';
import type { Seat as EngineSeat } from '../../Deck';
import { GameRound } from '../../GameRound';
import {
  legalActions,
  observeRound,
  observeTributeChoice,
  returnCardOptions,
} from '../adapter';
import { loadAIConfig } from '../config';
import type { AIConfig } from '../config';
import { HeuristicAgent } from '../decision';
import { configForDifficulty, DIFFICULTIES } from '../difficulty';
import tunedRaw from '../tunedParams.json?raw';

const TUNED_BASE = loadAIConfig(tunedRaw) as AIConfig;

/** 与 App.tsx 相同的接入方式：调优 JSON + 难度档覆盖 */
function frontendConfigFor(difficulty: (typeof DIFFICULTIES)[number]): AIConfig {
  return configForDifficulty(difficulty, TUNED_BASE) as AIConfig;
}

describe('前端接入 ai_v2（App.tsx 同款接线）', () => {
  it('observeTributeChoice：只读、字段白名单齐全，手牌张数按观察者视角旋转，不泄露其他家手牌', () => {
    const hand = cards('S3', 'C4', 'D5', 'H6');
    const obs = observeTributeChoice(hand, '2', 'south');
    expect(Object.isFrozen(obs)).toBe(true);
    expect(obs.hand.map((card) => card.id)).toEqual(hand.map((card) => card.id));
    // viewer=south 的 0 号位（自己）为手牌张数，其余视角张数默认发牌满手 27
    expect(obs.handCounts[0]).toBe(4);
    expect(obs.handCounts[1]).toBe(27);
    expect(obs.handCounts[2]).toBe(27);
    expect(obs.handCounts[3]).toBe(27);
    expect(obs.playHistory).toEqual([]);
    expect(obs.lastPlay).toBeNull();
    expect(obs.tribute).toBeNull();
    // 传入公开张数（如进贡后：收贡方 28 张、进贡方 26 张）时按观察者视角旋转
    const rotated = observeTributeChoice(hand, '2', 'north', {
      north: 28,
      east: 26,
      south: 27,
      west: 25,
    });
    expect(rotated.handCounts[0]).toBe(4); // 观察者自身张数以 hand.length 为准
    expect(rotated.handCounts[1]).toBe(26); // 观察者下家 = east
    expect(rotated.handCounts[2]).toBe(27); // 对家 = south
    expect(rotated.handCounts[3]).toBe(25); // 上家 = west
    // 类型/结构层面只有白名单字段，不含 hands 等隐藏信息
    expect(Object.keys(obs).sort()).toEqual([
      'finishedOrder',
      'hand',
      'handCounts',
      'lastPlay',
      'lastPlaySeat',
      'level',
      'playHistory',
      'teamLevels',
      'tribute',
    ]);
  });

  it('进还贡 AI 还牌策略：三档难度下 chooseReturn 均返回合法还贡牌（且只读 Observation 决策）', () => {
    const level = '2' as const;
    const hand = cards('S3', 'C4', 'D5', 'H6', 'S7', 'C8');
    const options = returnCardOptions(hand, level);
    expect(options.length).toBeGreaterThan(0);
    for (const difficulty of DIFFICULTIES) {
      const observation = observeTributeChoice(hand, level, 'north');
      const agent = new HeuristicAgent({
        config: frontendConfigFor(difficulty),
        name: `ai_v2-${difficulty}-return`,
      });
      const picked = agent.chooseReturn(observation, options);
      expect(options.some((card) => card.id === picked.id)).toBe(true);
    }
    // 简单档（teamCooperation=false）按 M3 退化行为返回首个合法候选
    const easyAgent = new HeuristicAgent({ config: frontendConfigFor('easy') });
    expect(easyAgent.chooseReturn(observeTributeChoice(hand, level, 'north'), options).id).toBe(
      options[0].id,
    );
  });

  it('三档难度 AI 出牌链路：adapter Observation → HeuristicAgent → 引擎校验 → GameRound 推进', () => {
    const level = '2' as const;
    for (const difficulty of DIFFICULTIES) {
      const deal = dealCards(level, mulberry32(2027));
      const round = new GameRound({
        level,
        roundNumber: 1,
        hands: deal.hands,
        firstLead: deal.markedCardOwner,
      });
      const agents = new Map<EngineSeat, HeuristicAgent>();
      let steps = 0;
      while (!round.isFinished && steps < 12) {
        const seat = round.currentTurn;
        let agent = agents.get(seat);
        if (!agent) {
          agent = new HeuristicAgent({
            config: frontendConfigFor(difficulty),
            name: `ai_v2-${difficulty}-${seat}`,
          });
          agents.set(seat, agent);
        }
        const observation = observeRound(round, seat);
        const legal = legalActions(observation);
        const action = agent.chooseAction(observation, legal.combos, legal.canPass);
        if (action === 'pass') {
          expect(legal.canPass).toBe(true);
          round.pass(seat);
        } else {
          const validation = round.validatePlay(seat, action.cards);
          expect(validation.ok).toBe(true);
          round.play(seat, action.cards);
        }
        steps += 1;
      }
      expect(steps).toBeGreaterThan(0);
      expect(round.events.length).toBeGreaterThan(0);
    }
  });
});
