import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { createDeck, mulberry32 } from '../../Deck';
import { evaluate } from '../../CardEvaluator';
import difficultySource from '../difficulty.ts?raw';
import tunedRaw from '../tunedParams.json?raw';
import { comboFromHand, isBombClass, legalActions } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG, loadAIConfig, serializeAIConfig } from '../config';
import type { AIConfig } from '../config';
import { decideAction, HeuristicAgent } from '../decision';
import {
  DIFFICULTIES,
  DIFFICULTY_CONFIGS,
  DIFFICULTY_LABELS,
  DIFFICULTY_OVERRIDES,
  configForDifficulty,
  pickWithNoise,
  suggestedDelayMs,
} from '../difficulty';
import type { AgentAction, Combo, Level, Observation, Seat } from '../types';

function comboOf(specs: string[], level: Level = '2'): Combo {
  return comboFromHand(evaluate(cards(...specs), level)!, level);
}

function simpleObs(p: {
  hand: ReturnType<typeof cards>;
  counts: Record<Seat, number>;
  level?: Level;
  played?: { seat: Seat; specs: string[] }[];
}): Observation {
  const level = p.level ?? '2';
  return {
    hand: p.hand,
    handCounts: p.counts,
    playHistory: (p.played ?? []).map((rec) => ({
      seat: rec.seat,
      combo: comboOf(rec.specs, level),
      remaining: p.counts[rec.seat],
      leading: false,
    })),
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: [],
    level,
    tribute: null,
  };
}

function scenarioBelief(obs: Observation): Belief {
  return new Belief(DEFAULT_AI_CONFIG).update(obs);
}

describe('M6 难度档配置表', () => {
  it('三档难度按第 7 节表格落到 AIConfig', () => {
    expect(DIFFICULTIES).toEqual(['easy', 'normal', 'hard']);
    expect(DIFFICULTY_LABELS).toEqual({ easy: '简单', normal: '普通', hard: '困难' });
    const easy = DIFFICULTY_CONFIGS.easy;
    expect(easy.counting).toBe(false);
    expect(easy.teamCooperation).toBe(false);
    expect(easy.useSearch).toBe(false);
    expect(easy.searchSamples).toBe(20);
    expect(easy.mistakeRate).toBeCloseTo(0.15, 9);
    expect(easy.randomBombProb).toBeCloseTo(0.2, 9);

    const normal = DIFFICULTY_CONFIGS.normal;
    expect(normal.counting).toBe(true);
    expect(normal.teamCooperation).toBe(true);
    expect(normal.useSearch).toBe(false);
    expect(normal.searchSamples).toBe(50);
    expect(normal.mistakeRate).toBeCloseTo(0.05, 9);
    expect(normal.randomBombProb).toBe(0);

    const hard = DIFFICULTY_CONFIGS.hard;
    expect(hard.counting).toBe(true);
    expect(hard.teamCooperation).toBe(true);
    expect(hard.useSearch).toBe(true);
    expect(hard.searchSamples).toBe(100);
    expect(hard.mistakeRate).toBe(0);
    expect(hard.randomBombProb).toBe(0);

    for (const d of DIFFICULTIES) {
      const cfg = DIFFICULTY_CONFIGS[d];
      expect(cfg.thinkingDelayMinMs).toBeGreaterThanOrEqual(500);
      expect(cfg.thinkingDelayMaxMs).toBeLessThanOrEqual(1500);
      expect(cfg.thinkingDelayMinMs).toBeLessThanOrEqual(cfg.thinkingDelayMaxMs);
    }
  });

  it('configForDifficulty 在自定义 base（调参后配置）上覆盖难度字段', () => {
    const base: AIConfig = { ...DEFAULT_AI_CONFIG, wS: 1.234, lambda: 0.999 };
    const easy = configForDifficulty('easy', base);
    expect(easy.wS).toBe(1.234);
    expect(easy.lambda).toBe(0.999);
    expect(easy.mistakeRate).toBeCloseTo(DIFFICULTY_OVERRIDES.easy.mistakeRate!, 9);
    expect(easy.counting).toBe(false);
  });
});

describe('M6 pickWithNoise（前 3 候选按失误率随机）', () => {
  const actions: AgentAction[] = [
    'pass',
    comboOf(['S3']),
    comboOf(['S5']),
    comboOf(['S7']),
    comboOf(['S9']),
  ];
  const scored = [
    { action: actions[2], score: 1.0 }, // 第 2 名（输入顺序打乱）
    { action: actions[4], score: -5.0 }, // 第 5 名
    { action: actions[0], score: 3.0 }, // 第 1 名（pass）
    { action: actions[3], score: -1.0 }, // 第 4 名
    { action: actions[1], score: 0.5 }, // 第 3 名
  ];

  it('mistakeRate ≤ 0 时总是返回分数最高者，且不消耗 rng', () => {
    const rng = mulberry32(1);
    const rngCopy = mulberry32(1);
    expect(pickWithNoise(scored, 0, rng)).toBe('pass');
    expect(rng()).toBe(rngCopy());
  });

  it('失误时在前 3 个候选（含最优）里随机选，绝不出前 3', () => {
    const top3 = new Set([actions[0], actions[2], actions[1]]);
    const bottom2 = new Set([actions[3], actions[4]]);
    const seen = new Set<AgentAction>();
    for (let seed = 1; seed <= 60; seed += 1) {
      const rng = mulberry32(seed);
      const picked = pickWithNoise(scored, 1, rng);
      expect(top3.has(picked)).toBe(true);
      expect(bottom2.has(picked)).toBe(false);
      seen.add(picked);
    }
    expect(seen.size).toBeGreaterThanOrEqual(2);
  });

  it('经验失误率接近 mistakeRate，且固定种子可复现', () => {
    const rng = mulberry32(20260601);
    let mistakes = 0;
    const total = 2000;
    for (let i = 0; i < total; i += 1) {
      // 'pass' 是最优候选；失误时从 3 个候选里均匀选，2/3 概率选到非最优
      if (pickWithNoise(scored, 0.15, rng) !== 'pass') mistakes += 1;
    }
    const rate = mistakes / total;
    expect(rate).toBeGreaterThan(0.07);
    expect(rate).toBeLessThan(0.13);

    const seqA: AgentAction[] = [];
    const seqB: AgentAction[] = [];
    const rngA = mulberry32(77);
    const rngB = mulberry32(77);
    for (let i = 0; i < 30; i += 1) {
      seqA.push(pickWithNoise(scored, 0.3, rngA));
      seqB.push(pickWithNoise(scored, 0.3, rngB));
    }
    expect(seqA).toEqual(seqB);
  });

  it('单候选 / 空候选边界', () => {
    expect(() => pickWithNoise([], 0.5, mulberry32(1))).toThrow();
    const only = [{ action: actions[0], score: 0 }];
    expect(pickWithNoise(only, 1, mulberry32(1))).toBe('pass');
  });
});

describe('M6 决策噪声接入（mistakeRate / randomBombProb）', () => {
  const level: Level = '2';
  const obsLead = simpleObs({
    hand: cards('S3', 'S5', 'S7', 'S9'),
    counts: { 0: 4, 1: 4, 2: 4, 3: 4 },
    level,
  });

  it('mistakeRate=0 时与默认行为完全一致（不触发噪声路径）', () => {
    const belief = scenarioBelief(obsLead);
    const legal = legalActions(obsLead);
    const base = decideAction(obsLead, legal.combos, legal.canPass, belief, DEFAULT_AI_CONFIG);
    const withRng = decideAction(
      obsLead,
      legal.combos,
      legal.canPass,
      belief,
      { ...DEFAULT_AI_CONFIG, mistakeRate: 0, randomBombProb: 0 },
      mulberry32(9),
    );
    expect(withRng.action).toBe(base.action);
    expect(withRng.reason).toBe(base.reason);
  });

  it('mistakeRate=1：结果始终在合法集合内、reason 标记 noise，且存在偏离启发式最优的情形', () => {
    const legal = legalActions(obsLead);
    const base = decideAction(
      obsLead,
      legal.combos,
      legal.canPass,
      scenarioBelief(obsLead),
      DEFAULT_AI_CONFIG,
    );
    const baseIds = (base.action as Combo).cards
      .map((c) => c.id)
      .sort()
      .join();
    let differed = 0;
    for (let seed = 1; seed <= 20; seed += 1) {
      const noisy = decideAction(
        obsLead,
        legal.combos,
        legal.canPass,
        scenarioBelief(obsLead),
        { ...DEFAULT_AI_CONFIG, mistakeRate: 1 },
        mulberry32(seed),
      );
      expect(noisy.reason).toMatch(/^noise:/);
      const ids = (noisy.action as Combo).cards
        .map((c) => c.id)
        .sort()
        .join();
      expect(
        legal.combos.some((combo) => combo.cards.map((c) => c.id).sort().join() === ids),
      ).toBe(true);
      if (ids !== baseIds) differed += 1;
    }
    expect(differed).toBeGreaterThan(0);
  });

  it('randomBombProb=1：有合法炸弹时随机打出炸弹', () => {
    const bombObs = simpleObs({
      hand: cards('SA', 'CA', 'DA', 'HA', 'S3'),
      counts: { 0: 5, 1: 4, 2: 4, 3: 4 },
    });
    const legal = legalActions(bombObs);
    const noisy = decideAction(
      bombObs,
      legal.combos,
      legal.canPass,
      scenarioBelief(bombObs),
      { ...DEFAULT_AI_CONFIG, randomBombProb: 1 },
      mulberry32(3),
    );
    expect(noisy.reason).toMatch(/^noise: 随机炸弹/);
    expect(isBombClass(noisy.action as Combo)).toBe(true);
  });

  it('HeuristicAgent 使用配置中的 rngSeed：同种子同决策', () => {
    const cfg: AIConfig = { ...DEFAULT_AI_CONFIG, mistakeRate: 1, rngSeed: 42 };
    const legal = legalActions(obsLead);
    const a = new HeuristicAgent({ config: cfg, belief: scenarioBelief(obsLead) });
    const b = new HeuristicAgent({ config: cfg, belief: scenarioBelief(obsLead) });
    const d1 = a.decide(obsLead, legal.combos, legal.canPass);
    const d2 = b.decide(obsLead, legal.combos, legal.canPass);
    expect(d1.action).toBe(d2.action);
    expect(d1.reason).toBe(d2.reason);
    expect(d1.reason).toMatch(/^noise:/);
  });
});

describe('M6 不记牌（counting=false）与思考延迟', () => {
  it('counting=false 时 unseen = 牌库 − 当前手牌（不随出牌历史缩小）', () => {
    const deck = createDeck();
    const hand = [deck[0], deck[1]];
    const playedA = deck[2];
    const playedB = deck[3];
    const obs: Observation = {
      hand,
      handCounts: { 0: 2, 1: 5, 2: 5, 3: 5 },
      playHistory: [
        { seat: 1, combo: comboFromHand(evaluate([playedA], '2')!, '2'), remaining: 5, leading: false },
        { seat: 2, combo: comboFromHand(evaluate([playedB], '2')!, '2'), remaining: 5, leading: false },
      ],
      lastPlay: null,
      lastPlaySeat: null,
      finishedOrder: [],
      level: '2',
      tribute: null,
    };
    const countingBelief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const noCountingBelief = new Belief({ ...DEFAULT_AI_CONFIG, counting: false }).update(obs);
    expect(noCountingBelief.unseenSize).toBe(108 - 2);
    expect(countingBelief.unseenSize).toBe(108 - 2 - 2);
    expect(noCountingBelief.knownOf(1).length).toBe(0);
  });

  it('suggestedDelayMs：返回难度区间内的整数毫秒，固定种子可复现，且不阻塞（无定时器）', () => {
    for (const difficulty of DIFFICULTIES) {
      const cfg = DIFFICULTY_CONFIGS[difficulty];
      const r1 = mulberry32(123);
      const r2 = mulberry32(123);
      for (let i = 0; i < 20; i += 1) {
        const d1 = suggestedDelayMs(difficulty, r1);
        const d2 = suggestedDelayMs(difficulty, r2);
        expect(d1).toBe(d2);
        expect(Number.isInteger(d1)).toBe(true);
        expect(d1).toBeGreaterThanOrEqual(cfg.thinkingDelayMinMs);
        expect(d1).toBeLessThanOrEqual(cfg.thinkingDelayMaxMs);
        expect(d1).toBeGreaterThanOrEqual(500);
        expect(d1).toBeLessThanOrEqual(1500);
      }
    }
    expect(/setTimeout|setInterval|Atomics\.wait/.test(difficultySource)).toBe(false);
  });
});

describe('M6 AIConfig JSON 加载', () => {
  it('loadAIConfig：subset 覆盖 + 默认值合并 + 原配置不变', () => {
    const loaded = loadAIConfig('{"wS": 1.25, "useSearch": true, "mistakeRate": 0.02}');
    expect(loaded.wS).toBe(1.25);
    expect(loaded.useSearch).toBe(true);
    expect(loaded.mistakeRate).toBe(0.02);
    expect(loaded.lambda).toBe(DEFAULT_AI_CONFIG.lambda);
    expect(DEFAULT_AI_CONFIG.wS).toBe(1.0);

    const fullJson = serializeAIConfig(DEFAULT_AI_CONFIG);
    const roundTrip = loadAIConfig(fullJson);
    expect(roundTrip).toEqual(DEFAULT_AI_CONFIG);
  });

  it('loadAIConfig：未知字段 / 类型不符 / 非法 JSON 抛错', () => {
    expect(() => loadAIConfig('{"notAParam": 1}')).toThrow(/未知参数/);
    expect(() => loadAIConfig('{"wS": "big"}')).toThrow(/类型/);
    expect(() => loadAIConfig('{"counting": 1}')).toThrow(/类型/);
    expect(() => loadAIConfig('{oops')).toThrow(/JSON 解析失败/);
    expect(() => loadAIConfig('[]')).toThrow();
  });

  it('仓库内的 tunedParams.json 可被 AIConfig 加载且所有键合法', () => {
    const tuned = loadAIConfig(tunedRaw);
    expect(tuned).toBeTruthy();
    expect(typeof tuned.wS).toBe('number');
    expect(typeof tuned.teamCooperation).toBe('boolean');
    expect(tuned.useSearch).toBe(DEFAULT_AI_CONFIG.useSearch);
  });
});
