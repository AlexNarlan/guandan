import { describe, expect, it } from 'vitest';
import { BOMB_TIER } from '../types';
import type { Card, EvaluatedHand, Level } from '../types';
import { evaluate } from '../CardEvaluator';
import { mulberry32, partnerOf } from '../Deck';
import type { Seat } from '../Deck';
import {
  EXPERT_PIMC_CONFIG,
  MEDIUM_PIMC_CONFIG,
  PIMC_HARD_CAP_MS,
  ROLLOUT_MAX_MOVES,
  buildExpertOptions,
  buildMediumOptions,
  computeUnknownPool,
  decideExpertAI,
  decideMediumAI,
  decideRolloutTimeoutWinner,
  observationSeed,
  pickRolloutLead,
  remainingOfOpponents,
  sampleOpponentHands,
  simulateFromCandidate,
} from '../ai';
import type { AIPlayerObservation } from '../ai';
import { cards } from './helpers';

function lastPlayOf(specs: string[], level: Level): EvaluatedHand {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试数据非法：${specs.join(' ')}`);
  return hand;
}

function makeObservation(params: {
  hand: readonly Card[];
  level?: Level;
  self?: Seat;
  lastPlay?: EvaluatedHand | null;
  lastMoveBy?: Seat | null;
  handCounts?: Partial<Record<Seat, number>>;
  consecutivePasses?: number;
}): AIPlayerObservation {
  const level = params.level ?? '2';
  const self = params.self ?? 'south';
  return {
    level,
    self,
    partner: partnerOf(self),
    hand: params.hand,
    handCounts: {
      north: 10,
      east: 10,
      south: params.hand.length,
      west: 10,
      ...(params.handCounts ?? {}),
    },
    playedCards: [],
    passHistory: [],
    lastPlay: params.lastPlay ?? null,
    lastMoveBy: params.lastMoveBy ?? null,
    consecutivePasses: params.consecutivePasses ?? 0,
  };
}

describe('PIMC 算力梯度配置', () => {
  it('中级浅层：16 组世界 / 40ms / 均匀采样（关闭 Pass 负向推理）/ 最多 3 候选', () => {
    expect(MEDIUM_PIMC_CONFIG.samples).toBe(16);
    expect(MEDIUM_PIMC_CONFIG.timeBudgetMs).toBe(40);
    expect(MEDIUM_PIMC_CONFIG.usePassInference).toBe(false);
    expect(MEDIUM_PIMC_CONFIG.maxCandidates).toBe(3);
  });

  it('高级深层：60 组世界 / 160ms 预算 / 硬上限 250ms / 开启 Pass 负向推理 / 最多 6 候选', () => {
    expect(EXPERT_PIMC_CONFIG.samples).toBe(60);
    expect(EXPERT_PIMC_CONFIG.timeBudgetMs).toBe(160);
    expect(EXPERT_PIMC_CONFIG.hardCapMs).toBe(PIMC_HARD_CAP_MS);
    expect(PIMC_HARD_CAP_MS).toBe(250);
    expect(EXPERT_PIMC_CONFIG.usePassInference).toBe(true);
    expect(EXPERT_PIMC_CONFIG.maxCandidates).toBe(6);
    expect(ROLLOUT_MAX_MOVES).toBe(240);
  });

  it('高级候选池覆盖多维度且不超过 6 个；中级候选池不超过 3 个', () => {
    const hand = cards(
      'S3', 'SK', 'S5', 'C5', 'S6', 'C6', 'S7', 'C7', 'S8', 'C8', 'SJ', 'CJ', 'DJ', 'HJ',
    );
    const observation = makeObservation({ hand, level: '2' });
    const expertOptions = buildExpertOptions(observation);
    const mediumOptions = buildMediumOptions(observation);
    expect(expertOptions.length).toBeGreaterThanOrEqual(3);
    expect(expertOptions.length).toBeLessThanOrEqual(6);
    expect(mediumOptions.length).toBeGreaterThanOrEqual(1);
    expect(mediumOptions.length).toBeLessThanOrEqual(3);
    const expertBomb = expertOptions.find(
      (option) => option.candidate && option.candidate.bombTier > BOMB_TIER.NONE,
    );
    expect(expertBomb).toBeDefined();
    expect(expertOptions.some((option) => option.candidate?.kind === 'single')).toBe(true);
    // 炸弹候选排在非炸弹结构候选之后，避免开局无意义直接甩炸弹
    const bombIndex = expertOptions.findIndex((option) => option.isBomb);
    expect(bombIndex).toBeGreaterThan(0);
  });

  it('同一观测的中级 / 高级决策均可复现，且高级单步耗时受 250ms 硬上限保护', () => {
    const observation = makeObservation({
      hand: cards('S3', 'S4', 'S5', 'S6', 'SK', 'SA', 'C9', 'D9'),
      level: '2',
      lastPlay: lastPlayOf(['S7'], '2'),
      lastMoveBy: 'east',
      handCounts: { north: 12, east: 5, south: 8, west: 12 },
    });
    const mediumA = decideMediumAI(observation);
    const mediumB = decideMediumAI(observation);
    expect(mediumA).toEqual(mediumB);
    const start = performance.now();
    const expert = decideExpertAI(observation, { rng: mulberry32(observationSeed(observation)) });
    const elapsed = performance.now() - start;
    expect(elapsed).toBeLessThan(PIMC_HARD_CAP_MS);
    expect(expert.type === 'play' || expert.type === 'pass').toBe(true);
  });
});

describe('PIMC 历史缺陷修复', () => {
  it('remainingOfOpponents 只统计两名真实对手，绝不把对家算进去', () => {
    const hands = {
      north: cards('S3', 'S4', 'S5'),
      south: cards('S6', 'S7'),
      east: cards('S8', 'S9'),
      west: cards('S10', 'SJ', 'SQ', 'SK'),
    };
    expect(remainingOfOpponents(hands, 'south')).toBe(6); // 东 2 + 西 4，不含北家
    expect(remainingOfOpponents(hands, 'north')).toBe(6); // 东 2 + 西 4，不含南家
  });

  it('240 步超时兜底：己方剩牌多于敌方判敌方获胜；否则判己方获胜', () => {
    expect(decideRolloutTimeoutWinner(10, 3, 'northSouth')).toBe('eastWest');
    expect(decideRolloutTimeoutWinner(3, 10, 'northSouth')).toBe('northSouth');
    expect(decideRolloutTimeoutWinner(5, 5, 'northSouth')).toBe('northSouth');
    expect(decideRolloutTimeoutWinner(9, 2, 'eastWest')).toBe('northSouth');

    const observation = makeObservation({
      hand: cards('S3', 'S4', 'S5'),
      level: '2',
      lastPlay: null,
      lastMoveBy: null,
      handCounts: { north: 5, east: 1, south: 3, west: 1 },
    });
    const option = buildMediumOptions(observation)[0];
    const sample = {
      north: cards('C6', 'C7', 'C8', 'C9', 'C10'),
      east: cards('D6'),
      south: [],
      west: cards('H6'),
    };
    // 强制 0 步超时：己方（南 2 + 北 5 = 7）多于敌方（东 1 + 西 1 = 2）→ 判敌方获胜
    const outcome = simulateFromCandidate(observation, sample, option.candidate, '2', {
      maxMoves: 0,
    });
    expect(outcome).not.toBeNull();
    expect(outcome!.winnerTeam).toBe('eastWest');
    expect(outcome!.selfRemaining).toBe(2);
    expect(outcome!.oppRemaining).toBe(2);

    const favorable = makeObservation({
      hand: cards('S3', 'S4', 'S5'),
      level: '2',
      lastPlay: null,
      lastMoveBy: null,
      handCounts: { north: 1, east: 3, south: 3, west: 3 },
    });
    const favorableOption = buildMediumOptions(favorable)[0];
    const favorableSample = {
      north: cards('C6'),
      east: cards('D6', 'D7', 'D8'),
      south: [],
      west: cards('H6', 'H7', 'H8'),
    };
    const winOutcome = simulateFromCandidate(
      favorable,
      favorableSample,
      favorableOption.candidate,
      '2',
      { maxMoves: 0 },
    );
    expect(winOutcome!.winnerTeam).toBe('northSouth');
  });

  it('推演严格继承真实 consecutivePasses：连续 2 次 Pass 后再 Pass 立即结束本墩', () => {
    const observation = makeObservation({
      hand: cards('S3', 'S4'),
      level: '2',
      self: 'south',
      lastPlay: lastPlayOf(['SA'], '2'),
      lastMoveBy: 'west',
      handCounts: { north: 4, east: 4, south: 2, west: 4 },
      consecutivePasses: 2,
    });
    const sample = {
      north: cards('C6', 'C7', 'C8', 'C9'),
      east: cards('D6', 'D7', 'D8', 'D9'),
      south: [],
      west: cards('H6', 'H7', 'H8', 'H9'),
    };
    const lines: string[] = [];
    simulateFromCandidate(observation, sample, null, '2', {
      maxMoves: 1,
      onStep: (line) => lines.push(line),
    });
    expect(lines[0]).toContain('west LEAD');
  });

  it('推演领出遵循 HandDecomposer 结构：不拆三张成对子、不把逢人配当普通单张 15', () => {
    const tripleLead = pickRolloutLead(cards('S3', 'C3', 'D3', 'S9'), '2');
    expect(tripleLead.hand.kind).toBe('triple');
    expect(tripleLead.cards).toHaveLength(3);
    expect(tripleLead.cards.every((card) => card.rank === '3')).toBe(true);

    const wildLead = pickRolloutLead(cards('H5', 'S3', 'S4'), '5');
    expect(wildLead.hand.kind).toBe('single');
    expect(wildLead.cards[0].rank).toBe('3');

    // 顺子结构优先，不会被拆成单张领出
    const straightLead = pickRolloutLead(cards('S3', 'C4', 'D5', 'S6', 'C7', 'S9'), '2');
    expect(straightLead.hand.kind).toBe('straight');
    expect(straightLead.cards).toHaveLength(5);
  });

  it('推演领出避免开局直接甩高阶炸弹：有普通结构牌时优先普通结构牌', () => {
    const lead = pickRolloutLead(cards('S3', 'C3', 'D3', 'H3', 'S7', 'S9'), '2');
    expect(lead.hand.kind).toBe('single');
    expect(lead.cards[0].rank).toBe('7');
    expect(lead.hand.bombTier).toBe(BOMB_TIER.NONE);

    const straightWithBomb = pickRolloutLead(
      cards('S3', 'C3', 'D3', 'H3', 'S4', 'C5', 'D6', 'S7', 'C8'),
      '2',
    );
    expect(straightWithBomb.hand.kind).toBe('straight');
  });

  it('高级 AI 遇对手报单 / 少牌时仍运行深层 PIMC（候选池含顶牌与 Pass）', () => {
    const observation = makeObservation({
      hand: cards('SK', 'SA', 'S3', 'S4'),
      level: '5',
      lastPlay: lastPlayOf(['S10'], '5'),
      lastMoveBy: 'east',
      handCounts: { north: 12, east: 2, south: 4, west: 12 },
    });
    const options = buildExpertOptions(observation);
    const keys = options.map((option) =>
      option.candidate ? `${option.candidate.kind}:${option.candidate.value}` : 'pass',
    );
    expect(keys).toContain('single:14');
    expect(keys).toContain('single:13');
    expect(keys).toContain('pass');
    expect(options.length).toBeLessThanOrEqual(6);
    const decision = decideExpertAI(observation, { rng: mulberry32(555) });
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '5')!;
      if (hand.kind === 'single') expect(hand.value).toBeGreaterThanOrEqual(13);
      else expect(hand.bombTier).toBeGreaterThan(BOMB_TIER.NONE);
    } else {
      expect(observation.lastPlay).not.toBeNull();
    }
  });

  it('Pass 负向推理仅用于高级档：同一观测下高阶采样显著降低高牌占比', () => {
    const level: Level = '5';
    const base = makeObservation({
      hand: cards('S3'),
      level,
      self: 'south',
      handCounts: { north: 0, east: 1, south: 1, west: 0 },
    });
    const passObs: AIPlayerObservation = {
      ...base,
      passHistory: [{ player: 'east', faced: lastPlayOf(['SA'], level), facedBy: 'south' }],
    };
    const pool = computeUnknownPool(base);
    const isHigh = (card: Card): boolean =>
      card.rank === '5' || card.rank === 'smallJoker' || card.rank === 'bigJoker';
    let uniformHigh = 0;
    let inferredHigh = 0;
    const rngUniform = mulberry32(9001);
    const rngInferred = mulberry32(9002);
    for (let index = 0; index < 300; index += 1) {
      const uniformSample = sampleOpponentHands(base, pool, rngUniform, false)!;
      if (isHigh(uniformSample.east[0])) uniformHigh += 1;
      const inferredSample = sampleOpponentHands(passObs, pool, rngInferred, true)!;
      if (isHigh(inferredSample.east[0])) inferredHigh += 1;
    }
    expect(inferredHigh).toBeLessThan(uniformHigh);
  });
});


