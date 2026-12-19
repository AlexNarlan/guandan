import { describe, expect, it } from 'vitest';
import { BOMB_TIER } from '../types';
import type { Card, EvaluatedHand, Level } from '../types';
import { evaluate } from '../CardEvaluator';
import { GameRound } from '../GameRound';
import { SEATS, dealCards, mulberry32, partnerOf } from '../Deck';
import type { Seat } from '../Deck';
import { BasicBot } from '../BasicBot';
import {
  bombCandidates,
  fullHouseCandidates,
  profileHand,
  straightCandidates,
} from '../ai/candidates';
import {
  chooseSmartPriorityCard,
  chooseSmartReturnCard,
  decomposeHand,
} from '../ai/HandDecomposer';
import {
  GuanDanAI,
  buildAIPlayerObservation,
  buildExpertOptions,
  buildMediumOptions,
  computeUnknownPool,
  decideExpertAI,
  decideMediumAI,
  decideNoviceAI,
  sampleOpponentHands,
} from '../ai';
import type { AIDifficulty, AIPlayerObservation, PublicPassRecord } from '../ai';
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
  playedCards?: readonly Card[];
  passHistory?: readonly PublicPassRecord[];
  consecutivePasses?: number;
}): AIPlayerObservation {
  const level = params.level ?? '2';
  const self = params.self ?? 'south';
  const handCounts: Record<Seat, number> = {
    north: 10,
    east: 10,
    south: params.hand.length,
    west: 10,
    ...(params.handCounts ?? {}),
  };
  return {
    level,
    self,
    partner: partnerOf(self),
    hand: params.hand,
    handCounts,
    playedCards: params.playedCards ?? [],
    passHistory: params.passHistory ?? [],
    lastPlay: params.lastPlay ?? null,
    lastMoveBy: params.lastMoveBy ?? null,
    consecutivePasses: params.consecutivePasses ?? 0,
  };
}

describe('候选生成：普通牌型不输出最强解释为炸弹 / 同花顺的牌组', () => {
  it('♠10♠J♠Q♠K♥2 只出现在同花顺炸弹候选，普通顺子候选为空', () => {
    const hand = cards('S10', 'SJ', 'SQ', 'SK', 'H2');
    const profile = profileHand(hand, '2');
    expect(straightCandidates(profile)).toEqual([]);
    const bombs = bombCandidates(profile);
    expect(
      bombs.some((bomb) => bomb.kind === 'straightFlush' && bomb.value === 14),
    ).toBe(true);
    for (const candidate of bombs) {
      expect(evaluate(candidate.cards, '2')!.bombTier).toBeGreaterThan(BOMB_TIER.NONE);
    }
  });

  it('三张 + 两张逢人配不生成三带二候选，只保留 5 张炸弹候选', () => {
    const profile = profileHand(cards('S3', 'C3', 'D3', 'H5', 'H5'), '5');
    const fullHouses = fullHouseCandidates(profile);
    expect(
      fullHouses.every((candidate) => evaluate(candidate.cards, '5')?.kind === 'fullHouse'),
    ).toBe(true);
    const bombs = bombCandidates(profile);
    expect(
      bombs.some(
        (bomb) =>
          bomb.kind === 'bomb' && bomb.value === 3 && bomb.bombTier === BOMB_TIER.FIVE,
      ),
    ).toBe(true);
  });
});

describe('防作弊：AIPlayerObservation 严格只读且不含其他玩家手牌', () => {
  it('观测字段仅包含允许的公开信息，且被冻结不可修改', () => {
    const level: Level = '5';
    const deal = dealCards(level, mulberry32(20261218));
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const bot = new BasicBot();
    for (let i = 0; i < 6 && !round.isFinished; i += 1) bot.takeTurn(round);

    const observation = buildAIPlayerObservation(round, 'north');
    expect(Object.keys(observation).sort()).toEqual(
      [
        'consecutivePasses',
        'hand',
        'handCounts',
        'lastMoveBy',
        'lastPlay',
        'level',
        'partner',
        'passHistory',
        'playedCards',
        'self',
      ].sort(),
    );
    expect(Object.isFrozen(observation)).toBe(true);
    expect(Object.isFrozen(observation.hand)).toBe(true);
    expect(Object.isFrozen(observation.handCounts)).toBe(true);
    expect(Object.isFrozen(observation.playedCards)).toBe(true);
    expect(Object.isFrozen(observation.passHistory)).toBe(true);
    expect(observation.self).toBe('north');
    expect(observation.partner).toBe('south');
    expect(observation.consecutivePasses).toBe(round.consecutivePasses);
    expect(observation.hand).toHaveLength(round.handSizeOf('north'));
    expect(observation.handCounts.north).toBe(round.handSizeOf('north'));
    expect(observation.playedCards.length).toBeGreaterThan(0);
    // 自己的手牌与已出明牌不重叠
    const playedIds = new Set(observation.playedCards.map((card) => card.id));
    expect(observation.hand.every((card) => !playedIds.has(card.id))).toBe(true);

    // 类型层面物理锁死：观测接口没有其他玩家手牌 / 全局牌局字段
    // @ts-expect-error AIPlayerObservation 不包含其他玩家手牌字段
    const leakedHands = observation.hands;
    expect(leakedHands).toBeUndefined();
    // @ts-expect-error AIPlayerObservation 不包含 GameRound 字段
    const leakedRound = observation.round;
    expect(leakedRound).toBeUndefined();
  });

  it('decide / 策略调用不会修改牌局状态，且只依赖观测', () => {
    const deal = dealCards('7', mulberry32(31415));
    const round = new GameRound({
      level: '7',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const agent = new GuanDanAI(round.currentTurn, 'medium');
    const beforeTurn = round.currentTurn;
    const beforeEvents = round.events.length;
    const decision = agent.decide(round);
    expect(round.currentTurn).toBe(beforeTurn);
    expect(round.events.length).toBe(beforeEvents);
    expect(decision.type === 'play' || decision.type === 'pass').toBe(true);
    // 三个难度策略都是单参数纯观测函数
    expect(decideNoviceAI.length).toBe(1);
    expect(decideMediumAI.length).toBe(1);
    expect(decideExpertAI.length).toBeLessThanOrEqual(2);
  });
});

describe('HandDecomposer 最优拆牌器', () => {
  it('优先识别同花顺、炸弹、连对，使总手数最少', () => {
    const hand = cards(
      'S3', 'C3', 'S4', 'C4', 'S5', 'C5',
      'S7', 'S8', 'S9', 'S10', 'SJ',
      'SA', 'SA', 'CA', 'CA',
    );
    const decomposition = decomposeHand(hand, '2');
    expect(decomposition.handCount).toBe(3);
    const kinds = decomposition.groups.map((group) => group.kind);
    expect(kinds).toContain('straightFlush');
    expect(kinds).toContain('bomb');
    expect(kinds).toContain('consecutivePairs');
    expect(decomposition.bombValue).toBeGreaterThanOrEqual(
      BOMB_TIER.STRAIGHT_FLUSH * 100 + BOMB_TIER.FOUR * 100,
    );
  });

  it('识别钢板与三带二，并尽量减少手数', () => {
    const plate = decomposeHand(cards('S8', 'C8', 'D8', 'S9', 'C9', 'D9'), '2');
    expect(plate.handCount).toBe(1);
    expect(plate.groups[0].kind).toBe('steelPlate');

    const fullHouse = decomposeHand(cards('S8', 'C8', 'D8', 'S4', 'C4', 'SK'), '2');
    expect(fullHouse.handCount).toBe(2);
    expect(fullHouse.groups.some((group) => group.kind === 'fullHouse')).toBe(true);
  });

  it('避免把红心逢人配浪费在低点数小对子 / 小单张上', () => {
    const decomposition = decomposeHand(cards('S3', 'H5'), '5');
    expect(decomposition.wildsWasted).toBe(0);
    expect(decomposition.handCount).toBe(2);
    expect(
      decomposition.groups.some((group) => group.cards.some((card) => card.suit === 'hearts')),
    ).toBe(true);
  });

  it('逢人配用于补齐顺子 / 升级炸弹，保留炸弹价值', () => {
    // 非同花的 4 5 6 7 + 逢人配 3：补齐为 3-7 顺子（补成 3-7 同花顺的场景见 HandDecomposerVariants 专项测试）
    const straight = decomposeHand(cards('S4', 'C5', 'D6', 'S7', 'H3'), '3');
    expect(straight.handCount).toBe(1);
    expect(straight.groups[0].kind).toBe('straight');
    expect(straight.groups[0].wildsUsed).toBe(1);

    const bomb = decomposeHand(cards('S9', 'C9', 'D9', 'H5'), '5');
    expect(bomb.handCount).toBe(1);
    expect(bomb.groups[0].isBomb).toBe(true);
    expect(bomb.groups[0].bombTier).toBe(BOMB_TIER.FOUR);
    expect(bomb.bombValue).toBeGreaterThan(0);
  });
});


describe('中级 AI：2v2 队友配合与留炸意识', () => {
  it('不压队友：桌面最大牌属于对家时 Pass 让路', () => {
    const observation = makeObservation({
      hand: cards('S9', 'SK', 'SA'),
      lastPlay: lastPlayOf(['S7'], '2'),
      lastMoveBy: 'north',
      handCounts: { north: 8, east: 12, south: 3, west: 12 },
    });
    expect(decideMediumAI(observation)).toEqual({ type: 'pass' });
  });

  it('不压队友的例外：自己只剩极少数牌且能一手走完时直接走完', () => {
    const observation = makeObservation({
      hand: cards('SA'),
      lastPlay: lastPlayOf(['S7'], '2'),
      lastMoveBy: 'north',
      handCounts: { north: 8, east: 12, south: 1, west: 12 },
    });
    const decision = decideMediumAI(observation);
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      expect(decision.cards).toHaveLength(1);
      expect(decision.cards[0].rank).toBe('A');
    }
  });

  it('对手（下家）剩余 ≤5 张时完整运行浅层 PIMC：顶牌与 Pass 同池竞争，不再硬编码顶牌规则', () => {
    const observation = makeObservation({
      hand: cards('SK', 'SA', 'S3', 'S4'),
      level: '5',
      lastPlay: lastPlayOf(['S10'], '5'),
      lastMoveBy: 'east',
      handCounts: { north: 12, east: 2, south: 4, west: 12 },
    });
    const options = buildMediumOptions(observation);
    const keys = options.map((option) =>
      option.candidate ? `${option.candidate.kind}:${option.candidate.value}` : 'pass',
    );
    expect(keys).toContain('single:14');
    expect(keys).toContain('single:13');
    expect(keys).toContain('pass');
    expect(options.length).toBeLessThanOrEqual(3);
    const decision = decideMediumAI(observation);
    if (decision.type === 'play') {
      expect(decision.cards).toHaveLength(1);
      const hand = evaluate(decision.cards, '5')!;
      expect(hand.kind).toBe('single');
      expect(hand.value).toBeGreaterThanOrEqual(13);
    } else {
      expect(observation.lastPlay).not.toBeNull();
    }
  });

  it('留炸：对手牌多且自己未到冲刺时，不为了跟牌拆炸弹 / 动炸弹', () => {
    const observation = makeObservation({
      hand: cards('S3', 'C3', 'D3', 'H3', 'S7', 'S9'),
      lastPlay: lastPlayOf(['SA', 'CA'], '2'),
      lastMoveBy: 'east',
      handCounts: { north: 12, east: 16, south: 6, west: 16 },
    });
    expect(decideMediumAI(observation)).toEqual({ type: 'pass' });
  });

  it('对手快跑（≤6 张）时炸弹进入浅层 PIMC 候选池，由胜率推演决定是否卡死', () => {
    const observation = makeObservation({
      hand: cards('S3', 'C3', 'D3', 'H3', 'S7', 'S9'),
      lastPlay: lastPlayOf(['SA', 'CA'], '2'),
      lastMoveBy: 'east',
      handCounts: { north: 12, east: 4, south: 6, west: 16 },
    });
    const options = buildMediumOptions(observation);
    expect(
      options.some(
        (option) => option.candidate !== null && option.candidate.bombTier === BOMB_TIER.FOUR,
      ),
    ).toBe(true);
    expect(options.some((option) => option.decision.type === 'pass')).toBe(true);
    const decision = decideMediumAI(observation);
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.bombTier).toBe(BOMB_TIER.FOUR);
      expect(hand.value).toBe(3);
    } else {
      expect(observation.lastPlay).not.toBeNull();
    }
  });

  it('自己两手内可走完冲刺时：炸弹进入浅层 PIMC 候选池，由胜率推演权衡冲刺与留炸', () => {
    const observation = makeObservation({
      hand: cards('S3', 'C3', 'D3', 'H3', 'S7'),
      lastPlay: lastPlayOf(['SA', 'CA'], '2'),
      lastMoveBy: 'east',
      handCounts: { north: 12, east: 16, south: 5, west: 16 },
    });
    const options = buildMediumOptions(observation);
    expect(
      options.some(
        (option) => option.candidate !== null && option.candidate.bombTier === BOMB_TIER.FOUR,
      ),
    ).toBe(true);
    expect(options.some((option) => option.decision.type === 'pass')).toBe(true);
    const decision = decideMediumAI(observation);
    if (decision.type === 'play') {
      expect(evaluate(decision.cards, '2')!.bombTier).toBe(BOMB_TIER.FOUR);
    } else {
      expect(observation.lastPlay).not.toBeNull();
    }
  });

  it('领出时优先清理低价值孤立小单 / 小对，保留控制牌与炸弹', () => {
    const observation = makeObservation({
      hand: cards('S3', 'S7', 'C7', 'SK', 'SA'),
      lastPlay: null,
      lastMoveBy: null,
      handCounts: { north: 10, east: 10, south: 5, west: 10 },
    });
    const decision = decideMediumAI(observation);
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      // 浅层 PIMC 会在低价值小单 3 与小对 7 之间按推演胜率选择，但不会先甩 K / A 控制牌
      const ranks = decision.cards.map((card) => card.rank);
      expect(ranks.length).toBeGreaterThanOrEqual(1);
      expect(ranks.length).toBeLessThanOrEqual(2);
      expect(ranks.every((rank) => rank === '3' || rank === '7')).toBe(true);
      expect(evaluate(decision.cards, '2')!.bombTier).toBe(BOMB_TIER.NONE);
    }
  });

  it('整手牌可以一次走完时领出直接出完', () => {
    const observation = makeObservation({
      hand: cards('S3', 'C3', 'D3', 'H3'),
      lastPlay: null,
      lastMoveBy: null,
      handCounts: { north: 10, east: 10, south: 4, west: 10 },
    });
    const decision = decideMediumAI(observation);
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      expect(decision.cards).toHaveLength(4);
      expect(evaluate(decision.cards, '2')!.bombTier).toBe(BOMB_TIER.FOUR);
    }
  });
});

describe('智能还贡：不破坏炸弹 / 顺子 / 连对，优先还最孤立废牌', () => {
  it('不拆炸弹：从散牌中选出孤立的小牌还贡', () => {
    const hand = cards('S3', 'S5', 'S9', 'S7', 'C7', 'D7', 'H7', 'SK');
    const chosen = chooseSmartReturnCard(hand, '2');
    expect(chosen).not.toBeNull();
    expect(chosen!.rank).not.toBe('7');
    expect(chosen!.rank).toBe('3');
  });

  it('不拆顺子：优先还掉顺子以外的孤立 ≤10 废牌', () => {
    const hand = cards('S3', 'S4', 'S5', 'S6', 'S7', 'S9', 'SK');
    const chosen = chooseSmartReturnCard(hand, '2');
    expect(chosen).not.toBeNull();
    expect(chosen!.rank).toBe('9');
  });

  it('保留顺子中枢牌：优先还掉不在顺子骨架中枢上的孤立废牌', () => {
    // 3-4-5-6 是顺子骨架（4、5 位于中枢），8-9 相对孤立：还 9 对整手结构破坏最小
    const hand = cards('S3', 'C4', 'D5', 'S6', 'C8', 'D9');
    const chosen = chooseSmartReturnCard(hand, '2');
    expect(chosen).not.toBeNull();
    expect(chosen!.rank).toBe('9');
    // 还掉 9 后 3-4-5-6 连续骨架完整保留，手数不增加
    const before = decomposeHand(hand, '2');
    const after = decomposeHand(
      hand.filter((card) => card.id !== chosen!.id),
      '2',
    );
    expect(after.handCount).toBeLessThanOrEqual(before.handCount);
  });

  it('保护级牌：优先还普通牌，避免把非红桃级牌主牌白送对手；全是级牌时仍能正常还出', () => {
    // 打 5：♠5 / ♣5 是非红桃级牌（有效值 15），合法还贡池里还有 ♠3 / ♠9 时应还普通牌
    const hand = cards('S5', 'C5', 'S3', 'S9', 'H5');
    const chosen = chooseSmartReturnCard(hand, '5');
    expect(chosen).not.toBeNull();
    expect(chosen!.rank).not.toBe('5');

    // 合法还贡池（非逢人配 ≤10）全部是级牌时，正常还出其中一张级牌
    const onlyLevel = cards('S5', 'C5', 'H5');
    const forced = chooseSmartReturnCard(onlyLevel, '5');
    expect(forced).not.toBeNull();
    expect(forced!.rank).toBe('5');
  });
});

describe('双贡优先挑牌：把候选牌试加入手牌，按整手估值挑最能补全牌型的还牌', () => {
  it('优先挑选能补全顺子的还牌：♥7 凑成 3-4-5-6-7 顺子，♣8 不成牌型', () => {
    const hand = cards('S3', 'C4', 'D5', 'S6', 'C9', 'DK');
    const options = cards('H7', 'C8');
    const chosen = chooseSmartPriorityCard(options, '2', hand);
    expect(chosen.rank).toBe('7');

    const before = decomposeHand(hand, '2').handCount;
    const withSeven = decomposeHand([...hand, options[0]], '2');
    const withEight = decomposeHand([...hand, options[1]], '2');
    expect(withSeven.handCount).toBeLessThan(before);
    expect(withSeven.handCount).toBeLessThan(withEight.handCount);
  });

  it('优先挑选能补全炸弹的还牌：♥8 补成 4 张 8 炸弹', () => {
    const hand = cards('S8', 'C8', 'D8', 'S3', 'C4', 'SK');
    const options = cards('H8', 'D9');
    const chosen = chooseSmartPriorityCard(options, '2', hand);
    expect(chosen.rank).toBe('8');
    const withEight = decomposeHand([...hand, options[0]], '2');
    const withNine = decomposeHand([...hand, options[1]], '2');
    expect(withEight.bombValue).toBeGreaterThan(withNine.bombValue);
    expect(withEight.handCount).toBeLessThanOrEqual(withNine.handCount);
  });
});


describe('高级 AI：记牌器倒推 + 轻量蒙特卡洛 PIMC', () => {
  it('未知牌池 = 完整牌库 − 自己手牌 − 场上已出明牌', () => {
    const level: Level = '5';
    const deal = dealCards(level, mulberry32(424242));
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const bot = new BasicBot();
    for (let index = 0; index < 10 && !round.isFinished; index += 1) bot.takeTurn(round);

    const observation = buildAIPlayerObservation(round, 'east');
    const pool = computeUnknownPool(observation);
    const othersTotal = SEATS.filter((seat) => seat !== 'east').reduce(
      (sum, seat) => sum + round.handSizeOf(seat),
      0,
    );
    expect(pool.length).toBe(othersTotal);
    const seenIds = new Set(
      [...observation.hand, ...observation.playedCards].map((card) => card.id),
    );
    expect(pool.every((card) => !seenIds.has(card.id))).toBe(true);
    expect(observation.playedCards.length).toBeGreaterThan(0);
  });

  it('采样生成的假想手牌严格符合各家剩余张数，且不包含自己', () => {
    const level: Level = '9';
    const deal = dealCards(level, mulberry32(7777));
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const bot = new BasicBot();
    for (let index = 0; index < 15 && !round.isFinished; index += 1) bot.takeTurn(round);
    const observation = buildAIPlayerObservation(round, 'south');
    const pool = computeUnknownPool(observation);
    const sample = sampleOpponentHands(observation, pool, mulberry32(99));
    expect(sample).not.toBeNull();
    for (const seat of SEATS) {
      if (seat === observation.self) {
        expect(sample![seat]).toHaveLength(0);
      } else {
        expect(sample![seat]).toHaveLength(observation.handCounts[seat]);
      }
    }
  });

  it('Pass 负向推理：面对单张 A 主动 Pass 的对手，采样时显著降低高牌权重', () => {
    const level: Level = '5';
    const isHighSingle = (card: Card): boolean =>
      card.rank === '5' || card.rank === 'smallJoker' || card.rank === 'bigJoker';
    const base = makeObservation({
      hand: cards('S3'),
      level,
      self: 'south',
      handCounts: { north: 0, east: 1, south: 1, west: 0 },
    });
    const withPass = makeObservation({
      hand: cards('S3'),
      level,
      self: 'south',
      handCounts: { north: 0, east: 1, south: 1, west: 0 },
      passHistory: [
        { player: 'east', faced: lastPlayOf(['SA'], level), facedBy: 'south' },
      ],
    });
    const pool = computeUnknownPool(base);
    const trials = 600;
    let uniformHigh = 0;
    let inferredHigh = 0;
    const rngUniform = mulberry32(202601);
    const rngInferred = mulberry32(202602);
    for (let index = 0; index < trials; index += 1) {
      const uniformSample = sampleOpponentHands(base, pool, rngUniform, false)!;
      if (isHighSingle(uniformSample.east[0])) uniformHigh += 1;
      const inferredSample = sampleOpponentHands(withPass, pool, rngInferred, true)!;
      if (isHighSingle(inferredSample.east[0])) inferredHigh += 1;
    }
    const uniformRate = uniformHigh / trials;
    const inferredRate = inferredHigh / trials;
    console.log(
      `【Pass 负向推理采样】高牌占比：均匀采样 ${(uniformRate * 100).toFixed(1)}% → ` +
        `负向推理 ${(inferredRate * 100).toFixed(1)}%`,
    );
    expect(uniformRate).toBeGreaterThan(0.07);
    expect(inferredRate).toBeLessThan(uniformRate * 0.5);
    expect(inferredRate).toBeLessThan(0.06);
  });

  it('高级 AI 同样不压队友（对家出牌时 Pass）', () => {
    const observation = makeObservation({
      hand: cards('S9', 'SK', 'SA'),
      lastPlay: lastPlayOf(['S7'], '2'),
      lastMoveBy: 'north',
      handCounts: { north: 8, east: 12, south: 3, west: 12 },
    });
    expect(decideExpertAI(observation, { rng: mulberry32(1) })).toEqual({ type: 'pass' });
  });

  it('高级 AI 遇对手报单 / 少牌时仍运行深层 PIMC（不再退回中级短路）', () => {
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

  it('残局 PIMC 推演决策合法且单步耗时受 250ms 硬上限保护', () => {
    const level: Level = '9';
    const deal = dealCards(level, mulberry32(20260214));
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    const bot = new BasicBot();
    let guard = 0;
    while (!round.isFinished && guard < 300) {
      const minActive = Math.min(
        ...SEATS.filter((seat) => round.handSizeOf(seat) > 0).map((seat) => round.handSizeOf(seat)),
      );
      if (minActive <= 12) break;
      bot.takeTurn(round);
      guard += 1;
    }
    expect(round.isFinished).toBe(false);
    const seat = round.currentTurn;
    const observation = buildAIPlayerObservation(round, seat);
    const start = performance.now();
    const decision = decideExpertAI(observation, {
      timeBudgetMs: 120,
      rng: mulberry32(9981),
    });
    const elapsed = performance.now() - start;
    console.log(
      `【高级 AI 残局单步 · 默认 60 采样世界】耗时 ${elapsed.toFixed(1)}ms（预算 120ms / 硬上限 250ms）`,
    );
    expect(elapsed).toBeLessThan(250);

    if (decision.type === 'play') {
      const validation = round.validatePlay(
        seat,
        decision.cards,
        decision.kind ? { kind: decision.kind } : undefined,
      );
      expect(validation.ok).toBe(true);
    } else {
      expect(observation.lastPlay).not.toBeNull();
    }
    expect(round.currentTurn).toBe(seat);
  });
});


interface MatchResult {
  readonly strongWon: boolean;
  readonly moves: number;
  readonly maxStepMs: number;
}

function playMatch(
  seed: number,
  level: Level,
  strongDifficulty: AIDifficulty,
  weakDifficulty: AIDifficulty,
): MatchResult {
  const deal = dealCards(level, mulberry32(seed));
  const round = new GameRound({
    level,
    roundNumber: 1,
    hands: deal.hands,
    firstLead: deal.markedCardOwner,
  });
  // 南北队（北、南）为高阶 AI；东西队（东、西）为初级 AI
  const agents: Record<Seat, GuanDanAI> = {
    north: new GuanDanAI('north', strongDifficulty, { rng: mulberry32(seed * 13 + 7) }),
    south: new GuanDanAI('south', strongDifficulty, { rng: mulberry32(seed * 19 + 13) }),
    east: new GuanDanAI('east', weakDifficulty, { rng: mulberry32(seed * 17 + 11) }),
    west: new GuanDanAI('west', weakDifficulty, { rng: mulberry32(seed * 23 + 17) }),
  };

  let moves = 0;
  let maxStepMs = 0;
  while (!round.isFinished) {
    moves += 1;
    if (moves > 3000) throw new Error(`仿真超时：种子 ${seed} 超过 3000 次行动仍未终局`);
    const seat = round.currentTurn;
    const start = performance.now();
    agents[seat].takeTurn(round); // 非法出牌会被 GameRound 直接抛出
    const stepMs = performance.now() - start;
    if (stepMs > maxStepMs) maxStepMs = stepMs;
  }

  // 牌张守恒校验：每人 出牌数 + 剩余手牌 = 27
  const playedBySeat: Record<Seat, number> = { north: 0, east: 0, south: 0, west: 0 };
  for (const event of round.events) {
    if (event.type === 'play') playedBySeat[event.player] += event.cards.length;
  }
  for (const seat of SEATS) {
    if (playedBySeat[seat] + round.handSizeOf(seat) !== 27) {
      throw new Error(`牌张不守恒：${seat} 出 ${playedBySeat[seat]} 剩 ${round.handSizeOf(seat)}`);
    }
  }
  return { strongWon: round.result!.winningTeam === 'northSouth', moves, maxStepMs };
}

describe('AI 对抗仿真锦标赛（30 局自动对战）', () => {
  it(
    '中级 AI 队 vs 初级 AI 队：胜率明显高于 60%，无超时或非法出牌',
    () => {
      const levels: Level[] = ['2', '5', '9', 'K'];
      let wins = 0;
      let totalMoves = 0;
      let maxStepMs = 0;
      const start = performance.now();
      for (let index = 0; index < 30; index += 1) {
        const level = levels[index % levels.length];
        const result = playMatch(1000 + index * 37, level, 'medium', 'novice');
        if (result.strongWon) wins += 1;
        totalMoves += result.moves;
        if (result.maxStepMs > maxStepMs) maxStepMs = result.maxStepMs;
      }
      const elapsed = performance.now() - start;
      const rate = (wins / 30) * 100;
      console.log(
        `【锦标赛 · 中级 vs 初级】30 局：中级队胜 ${wins} 局，胜率 ${rate.toFixed(1)}%；` +
          `平均行动 ${(totalMoves / 30).toFixed(1)} 次；单步最长 ${maxStepMs.toFixed(1)}ms；总耗时 ${elapsed.toFixed(0)}ms`,
      );
      expect(wins / 30).toBeGreaterThan(0.6);
      expect(maxStepMs).toBeLessThan(1000);
    },
    60000,
  );


  it(
    '高级 AI 队 vs 初级 AI 队：胜率明显高于 60%，无超时或非法出牌',
    () => {
      const levels: Level[] = ['2', '5', '9', 'K'];
      let wins = 0;
      let totalMoves = 0;
      let maxStepMs = 0;
      const start = performance.now();
      for (let index = 0; index < 30; index += 1) {
        const level = levels[index % levels.length];
        const result = playMatch(1000 + index * 37, level, 'expert', 'novice');
        if (result.strongWon) wins += 1;
        totalMoves += result.moves;
        if (result.maxStepMs > maxStepMs) maxStepMs = result.maxStepMs;
      }
      const elapsed = performance.now() - start;
      const rate = (wins / 30) * 100;
      console.log(
        `【锦标赛 · 高级 vs 初级】30 局：高级队胜 ${wins} 局，胜率 ${rate.toFixed(1)}%；` +
          `平均行动 ${(totalMoves / 30).toFixed(1)} 次；单步最长 ${maxStepMs.toFixed(1)}ms；总耗时 ${elapsed.toFixed(0)}ms`,
      );
      expect(wins / 30).toBeGreaterThan(0.6);
      expect(maxStepMs).toBeLessThan(400);
    },
    60000,
  );
});


interface MirrorDealResult {
  readonly expertWins: number;
  readonly mediumWins: number;
  readonly moves: number;
  readonly maxStepMs: number;
}

/**
 * 复式镜像对抗：同一副洗好的牌打两遍
 * - 第一遍：高级 AI（南北） vs 中级 AI（东西）
 * - 第二遍：中级 AI（南北） vs 高级 AI（东西）
 * 两遍使用同一份发牌与明牌领出人，彻底剔除牌运差距。
 */
function playMirrorDeal(seed: number, level: Level): MirrorDealResult {
  const deal = dealCards(level, mulberry32(seed));

  const playOnce = (expertOnNorthSouth: boolean): { expertWon: boolean; moves: number; maxStepMs: number } => {
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    // 两遍镜像赛给专家席位完全相同的 RNG 序列，保证随机采样公平
    const expertOptionsA = { rng: mulberry32(seed * 37 + 1) };
    const expertOptionsB = { rng: mulberry32(seed * 41 + 3) };
    const agents: Record<Seat, GuanDanAI> = {
      north: new GuanDanAI(
        'north',
        expertOnNorthSouth ? 'expert' : 'medium',
        expertOnNorthSouth ? expertOptionsA : undefined,
      ),
      south: new GuanDanAI(
        'south',
        expertOnNorthSouth ? 'expert' : 'medium',
        expertOnNorthSouth ? expertOptionsB : undefined,
      ),
      east: new GuanDanAI(
        'east',
        expertOnNorthSouth ? 'medium' : 'expert',
        expertOnNorthSouth ? undefined : expertOptionsA,
      ),
      west: new GuanDanAI(
        'west',
        expertOnNorthSouth ? 'medium' : 'expert',
        expertOnNorthSouth ? undefined : expertOptionsB,
      ),
    };

    let moves = 0;
    let maxStepMs = 0;
    while (!round.isFinished) {
      moves += 1;
      if (moves > 3000) throw new Error(`镜像赛超时：种子 ${seed} 超过 3000 次行动`);
      const seat = round.currentTurn;
      const start = performance.now();
      agents[seat].takeTurn(round);
      const stepMs = performance.now() - start;
      if (stepMs > maxStepMs) maxStepMs = stepMs;
    }
    const winningTeam = round.result!.winningTeam;
    const expertTeam = expertOnNorthSouth ? 'northSouth' : 'eastWest';
    return { expertWon: winningTeam === expertTeam, moves, maxStepMs };
  };

  const gameA = playOnce(true);
  const gameB = playOnce(false);
  return {
    expertWins: (gameA.expertWon ? 1 : 0) + (gameB.expertWon ? 1 : 0),
    mediumWins: (gameA.expertWon ? 0 : 1) + (gameB.expertWon ? 0 : 1),
    moves: gameA.moves + gameB.moves,
    maxStepMs: Math.max(gameA.maxStepMs, gameB.maxStepMs),
  };
}

describe('复式镜像对抗赛（50 副牌 × 2 = 100 局）', () => {
  it(
    '高级 AI 队 vs 中级 AI 队：同牌双打剔除牌运，统计净胜局数与胜率',
    () => {
      const levels: Level[] = ['2', '5', '9', 'K'];
      let expertWins = 0;
      let mediumWins = 0;
      let totalMoves = 0;
      let maxStepMs = 0;
      const start = performance.now();
      for (let index = 0; index < 50; index += 1) {
        const level = levels[index % levels.length];
        const result = playMirrorDeal(2000 + index * 53, level);
        expertWins += result.expertWins;
        mediumWins += result.mediumWins;
        totalMoves += result.moves;
        if (result.maxStepMs > maxStepMs) maxStepMs = result.maxStepMs;
      }
      const elapsed = performance.now() - start;
      const rate = (expertWins / 100) * 100;
      console.log(
        `【复式镜像赛 · 50 副牌 × 2 局 = 100 局】高级队胜 ${expertWins} 局，中级队胜 ${mediumWins} 局；` +
          `净胜 ${expertWins - mediumWins} 局，高级胜率 ${rate.toFixed(1)}%；` +
          `平均每局行动 ${(totalMoves / 100).toFixed(1)} 次；单步最长 ${maxStepMs.toFixed(1)}ms；总耗时 ${elapsed.toFixed(0)}ms`,
      );
      expect(expertWins + mediumWins).toBe(100);
      expect(expertWins).toBeGreaterThan(mediumWins);
      expect(maxStepMs).toBeLessThan(350);
    },
    240000,
  );
});

