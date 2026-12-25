/// <reference types="node" />
/**
 * DanZeroAgent 单测：接口接线、H0/H1 短路、批处理 argmax、异步加载接管、
 * 进还贡复用 ai_v2、以及一整局对局冒烟。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { dealCards, mulberry32 } from '../../Deck';
import { GameRound } from '../../GameRound';
import {
  comboFromHand,
  legalActions,
  observeRound,
  observeTributeChoice,
  returnCardOptions,
  tributeCardOptions,
} from '../../ai_v2/adapter';
import { loadAIConfig } from '../../ai_v2/config';
import type { AIConfig } from '../../ai_v2/config';
import { HeuristicAgent } from '../../ai_v2/decision';
import {
  AI_TIER_LABELS,
  AI_TIER_OPTIONS,
  configForDifficulty,
  heuristicDifficultyOf,
} from '../../ai_v2/difficulty';
import { playRound } from '../../ai_v2/harness';
import type { Agent, AgentAction, Card, Combo, Observation } from '../../ai_v2/types';
import tunedRaw from '../../ai_v2/tunedParams.json?raw';
import { DanZeroAgent } from '../DanZeroAgent';
import { encodeAction, encodeState } from '../DanZeroEncoder';
import { DanZeroModel } from '../DanZeroModel';

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const MODEL = new DanZeroModel(readFileSync(WEIGHTS_PATH));
const TUNED_BASE = loadAIConfig(tunedRaw) as AIConfig;
const HARD_CONFIG = configForDifficulty('hard', TUNED_BASE) as AIConfig;

afterEach(() => {
  vi.restoreAllMocks();
});

function comboOf(specs: readonly string[], level: Observation['level']): Combo {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试牌组不是合法牌型：${specs.join(' ')}`);
  return comboFromHand(hand, level);
}

function observationOf(
  hand: readonly Card[],
  level: Observation['level'],
  lastPlay: Combo | null = null,
  lastPlaySeat: Observation['lastPlaySeat'] = null,
): Observation {
  return Object.freeze({
    hand: Object.freeze([...hand]),
    handCounts: Object.freeze({ 0: hand.length, 1: 27, 2: 27, 3: 27 }),
    playHistory: Object.freeze([]),
    lastPlay,
    lastPlaySeat,
    finishedOrder: Object.freeze([]),
    level,
    tribute: null,
  });
}

function keyOf(action: AgentAction): string {
  return action === 'pass'
    ? 'pass'
    : `${action.type}:${action.key}:${action.cards.map((card) => card.id).sort().join(',')}`;
}

describe('DanZeroAgent 决策接口', () => {
  it('legal 为空：允许 pass 则 pass，否则抛错', () => {
    const agent = new DanZeroAgent({ model: MODEL });
    const obs = observationOf(cards('S5'), '7');
    expect(agent.chooseAction(obs, [], true)).toBe('pass');
    expect(() => agent.chooseAction(obs, [], false)).toThrow(/legal 为空且不允许 pass/);
  });

  it('H0：唯一合法动作且不允许 pass → 直接返回，无需模型', () => {
    const agent = new DanZeroAgent(); // 未注入模型
    expect(agent.modelReady).toBe(false);
    const single = comboOf(['S5'], '7');
    const obs = observationOf(cards('S5'), '7');
    expect(agent.chooseAction(obs, [single], false)).toBe(single);
  });

  it('H1：可一手出完全部手牌 → 直接返回该动作（不触发前向推理）', () => {
    const spy = vi.spyOn(MODEL, 'predictBatchWithSharedState');
    const agent = new DanZeroAgent({ model: MODEL });
    const obs = observationOf(cards('S5', 'C5'), '7');
    const single = comboOf(['S5'], '7');
    const pair = comboOf(['S5', 'C5'], '7');
    expect(agent.chooseAction(obs, [single, pair], true)).toBe(pair);
    expect(spy).not.toHaveBeenCalled();
  });

  it('argmax：仅调用一次 predictBatchWithSharedState，选出 Q 最高的候选（PASS 候选全 0 编码）', () => {
    const spy = vi.spyOn(MODEL, 'predictBatchWithSharedState');
    const agent = new DanZeroAgent({ model: MODEL });
    const hand = cards('S4', 'S6', 'S9');
    const lastPlay = comboOf(['H3'], '7');
    const obs = observationOf(hand, '7', lastPlay, 3);
    const legal = legalActions(obs);
    expect(legal.canPass).toBe(true);
    expect(legal.combos.length).toBeGreaterThanOrEqual(2);

    const candidateCount = legal.combos.length + 1; // 合法出牌 + PASS
    const scores = new Float32Array(candidateCount);
    scores[0] = 0.1;
    scores[1] = 0.9;
    spy.mockReturnValueOnce(scores);

    const action = agent.chooseAction(obs, legal.combos, legal.canPass);
    expect(action).toBe(legal.combos[1]);
    expect(spy).toHaveBeenCalledTimes(1);

    const [stateArg, actionArgs] = spy.mock.calls[0];
    expect(stateArg).toHaveLength(513);
    expect(Array.from(stateArg)).toEqual(Array.from(encodeState(obs)));
    expect(actionArgs).toHaveLength(candidateCount);
    for (const vector of actionArgs) expect(vector).toHaveLength(54);
    expect(Array.from(actionArgs[0])).toEqual(Array.from(encodeAction(legal.combos[0])));
    const passVector = actionArgs[actionArgs.length - 1];
    expect(Array.from(passVector).every((value) => value === 0)).toBe(true);
  });

  it('argmax：同分保持合法出牌优先（不选 PASS）；PASS 分最高时返回 pass', () => {
    const agent = new DanZeroAgent({ model: MODEL });
    const hand = cards('S4', 'S6', 'S9');
    const lastPlay = comboOf(['H3'], '7');
    const obs = observationOf(hand, '7', lastPlay, 3);
    const legal = legalActions(obs);
    const count = legal.combos.length + 1;

    const spy = vi.spyOn(MODEL, 'predictBatchWithSharedState');
    spy.mockReturnValueOnce(new Float32Array(count).fill(0.5));
    expect(agent.chooseAction(obs, legal.combos, legal.canPass)).toBe(legal.combos[0]);

    const passBest = new Float32Array(count).fill(0.1);
    passBest[count - 1] = 0.8;
    spy.mockReturnValueOnce(passBest);
    expect(agent.chooseAction(obs, legal.combos, legal.canPass)).toBe('pass');
  });

  it('异步加载：模型未就绪时回退启发式，加载完成后自动接管', async () => {
    let resolveModel: ((model: DanZeroModel) => void) | undefined;
    const loader = () =>
      new Promise<DanZeroModel>((resolve) => {
        resolveModel = resolve;
      });
    const agent = new DanZeroAgent({ modelLoader: loader, config: HARD_CONFIG });
    expect(agent.modelReady).toBe(false);

    const hand = cards('S4', 'S6', 'S9', 'SJ', 'C7', 'D7', 'H8');
    const lastPlay = comboOf(['H3'], '7');
    // 各家张数与手牌自洽且非残局（避免 hard 档触发残局采样搜索）
    const obs: Observation = Object.freeze({
      hand: Object.freeze(hand),
      handCounts: Object.freeze({ 0: 7, 1: 8, 2: 8, 3: 8 }),
      playHistory: Object.freeze([]),
      lastPlay,
      lastPlaySeat: 3,
      finishedOrder: Object.freeze([]),
      level: '7',
      tribute: null,
    });
    const legal = legalActions(obs);

    // 未就绪：与同配置 HeuristicAgent 行为一致（确定性，无随机源）
    const expectedFallback = new HeuristicAgent({ config: HARD_CONFIG }).chooseAction(
      obs,
      legal.combos,
      legal.canPass,
    );
    const beforeReady = agent.chooseAction(obs, legal.combos, legal.canPass);
    expect(keyOf(beforeReady)).toBe(keyOf(expectedFallback));

    // 模型到位 → 自动接管
    resolveModel?.(MODEL);
    await agent.load(loader);
    expect(agent.modelReady).toBe(true);

    const spy = vi.spyOn(MODEL, 'predictBatchWithSharedState');
    const afterReady = agent.chooseAction(obs, legal.combos, legal.canPass);
    expect(spy).toHaveBeenCalledTimes(1);
    expect(
      afterReady === 'pass' || legal.combos.some((combo) => combo.key === afterReady.key),
    ).toBe(true);
  });

  it('异步加载失败：保持回退策略且不产生未处理拒绝，之后可重试', async () => {
    let attempts = 0;
    const loader = (): Promise<DanZeroModel> => {
      attempts += 1;
      return attempts === 1 ? Promise.reject(new Error('network down')) : Promise.resolve(MODEL);
    };
    const agent = new DanZeroAgent({ modelLoader: loader, config: HARD_CONFIG });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(agent.modelReady).toBe(false);

    const loaded = await agent.load(loader);
    expect(loaded).toBe(MODEL);
    expect(agent.modelReady).toBe(true);
    expect(attempts).toBe(2);
  });

  it('chooseReturn / chooseTribute：复用 ai_v2 智能选贡还贡（与同配置 HeuristicAgent 一致）', () => {
    const agent = new DanZeroAgent({ model: MODEL, config: HARD_CONFIG });

    const hand = cards('S3', 'C4', 'D5', 'H6', 'S7', 'H7');
    const returnOptions = returnCardOptions(hand, '7');
    expect(returnOptions.length).toBeGreaterThan(0);
    const returnObs = observeTributeChoice(hand, '7', 'north');
    const expectedReturn = new HeuristicAgent({ config: HARD_CONFIG }).chooseReturn(
      returnObs,
      returnOptions,
    );
    expect(agent.chooseReturn(returnObs, returnOptions).id).toBe(expectedReturn.id);

    const tributeHand = cards('BJ', 'BJ', 'S3');
    const tributeOptions = tributeCardOptions(tributeHand, '7');
    expect(tributeOptions.length).toBeGreaterThan(0);
    const tributeObs = observeTributeChoice(tributeHand, '7', 'north');
    const expectedTribute = new HeuristicAgent({ config: HARD_CONFIG }).chooseTribute(
      tributeObs,
      tributeOptions,
    );
    expect(agent.chooseTribute(tributeObs, tributeOptions).id).toBe(expectedTribute.id);
  });

  it('编码口径回归：打 A（南北打 A / 东西打 2）西领出 223344 → 北 PASS → 东家决策随「只 PASS 哨兵」口径变化', () => {
    const west = cards('S2', 'C2', 'S3', 'C3', 'S4', 'C4', 'H9', 'H10');
    const north = cards('S5', 'S6', 'C7', 'D8');
    const east = cards('H3', 'H4', 'H5', 'H6', 'H7', 'S9');
    const south = cards('D5', 'D6', 'C8', 'C9');
    const round = new GameRound({
      level: 'A',
      roundNumber: 1,
      hands: { north, south, east, west },
      firstLead: 'west',
      teamLevels: { northSouth: 'A', eastWest: '2' },
    });
    round.play('west', west.slice(0, 6)); // 西（东家队友）领出连对 223344
    round.pass('north'); // 北 PASS，轮到东家

    const observation = observeRound(round, 'east');
    expect(observation.teamLevels).toEqual({
      northSouth: 'A',
      eastWest: '2',
      selfTeam: 'eastWest',
    });

    const legal = legalActions(observation);
    expect(legal.canPass).toBe(true);
    expect(legal.combos).toHaveLength(1);
    expect(legal.combos[0].type).toBe('straightFlush');
    expect(legal.combos[0].cards.map((card) => card.id).sort()).toEqual(
      east.slice(0, 5).map((card) => card.id).sort(),
    );

    const actionVectors = [encodeAction(legal.combos[0]), encodeAction('pass')];

    // 默认口径（哨兵 = 与权重训练一致）：Q(PASS) > Q(♥34567 同花顺) → 东家不炸队友
    const defaultQs = MODEL.predictBatchWithSharedState(encodeState(observation), actionVectors);
    expect(defaultQs[1]).toBeGreaterThan(defaultQs[0]);
    const defaultAgent = new DanZeroAgent({ model: MODEL });
    expect(defaultAgent.chooseAction(observation, legal.combos, legal.canPass)).toBe('pass');

    // 全 0 实验口径（useMinusOneForPassOnly: false）：Q(同花顺) > Q(PASS) → 纯单步会以同花顺压队友
    //（Phase 0.5 实测：全 0 在旧大师自对弈中强 8.8pp，但按 D1 仍以训练口径哨兵为默认）
    const full0Qs = MODEL.predictBatchWithSharedState(
      encodeState(observation, undefined, { useMinusOneForPassOnly: false }),
      actionVectors,
    );
    expect(full0Qs[0]).toBeGreaterThan(full0Qs[1]);
    const full0Agent = new DanZeroAgent({ model: MODEL, useMinusOneForPassOnly: false });
    expect(full0Agent.chooseAction(observation, legal.combos, legal.canPass)).not.toBe('pass');
  });

  it('整局冒烟：4 个 DanZeroAgent 完整打完一局（决策全部合法、正常结算升级）', () => {
    const level = '7' as const;
    const deal = dealCards(level, mulberry32(20261221));
    const makeAgent = (): Agent => new DanZeroAgent({ model: MODEL, config: HARD_CONFIG });
    const agents = { 0: makeAgent(), 1: makeAgent(), 2: makeAgent(), 3: makeAgent() };
    const outcome = playRound(
      {
        level,
        roundNumber: 1,
        hands: deal.hands,
        firstLead: deal.markedCardOwner,
      },
      agents,
    );
    expect(outcome.actions).toBeGreaterThan(0);
    expect(outcome.ranking.order.length).toBeGreaterThanOrEqual(2);
    expect([1, 2, 3]).toContain(outcome.ranking.upgrade);
  });

  it('UI 档位：选项顺序 / 文案 / 启发式回退档位映射正确（含新大师树搜索档）', () => {
    expect(AI_TIER_OPTIONS).toEqual(['easy', 'normal', 'hard', 'danzero', 'danzeroSearch']);
    expect(AI_TIER_LABELS.danzero).toBe('大师 · DanZero (神经网络)');
    expect(AI_TIER_LABELS.danzeroSearch).toBe('新大师 · DanZero (树搜索)');
    expect(AI_TIER_LABELS.easy).toBe('简单');
    expect(AI_TIER_LABELS.normal).toBe('普通');
    expect(AI_TIER_LABELS.hard).toBe('困难');
    expect(heuristicDifficultyOf('danzero')).toBe('hard');
    expect(heuristicDifficultyOf('danzeroSearch')).toBe('hard');
    expect(heuristicDifficultyOf('normal')).toBe('normal');
  });
});

