import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { canBeat, evaluate, evaluateAll } from '../../CardEvaluator';
import { GameRound } from '../../GameRound';
import type { Seat as EngineSeat } from '../../Deck';
import {
  beats,
  comboBaseOf,
  comboBombTier,
  comboClassBase,
  comboFromHand,
  comboKey,
  comboPointOf,
  isBombClass,
  legalActions,
  observeRound,
  returnCardOptions,
  tributeCardOptions,
} from '../adapter';
import {
  engineSeatMap,
  engineSeatOf,
  nextSeatOf,
  partnerSeatOf,
  relativeSeatMap,
  relativeSeatOf,
} from '../seats';
import type { Combo, ComboType, Level, Observation } from '../types';

const ENGINE_SEATS: readonly EngineSeat[] = ['north', 'east', 'south', 'west'];

/** 用引擎判定一组牌并转成 Combo（非法则抛错） */
function comboOf(specs: string[], level: Level): Combo {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试牌组不合法：${specs.join(' ')}`);
  return comboFromHand(hand, level);
}

function observationOf(partial: Partial<Observation>): Observation {
  return {
    hand: [],
    handCounts: { 0: 0, 1: 0, 2: 0, 3: 0 },
    playHistory: [],
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: [],
    level: '2',
    tribute: null,
    ...partial,
  };
}

describe('相对座位映射', () => {
  it('relativeSeatOf 与 engineSeatOf 互为逆映射；相对 2 号位恒为对家', () => {
    for (const base of ENGINE_SEATS) {
      for (const rel of [0, 1, 2, 3] as const) {
        const abs = engineSeatOf(rel, base);
        expect(relativeSeatOf(abs, base)).toBe(rel);
      }
      // 对家（相对 2 号位）在引擎里与 base 同队：north-south / east-west
      const partner = engineSeatOf(2, base);
      const sameTeam =
        (base === 'north' && partner === 'south') ||
        (base === 'south' && partner === 'north') ||
        (base === 'east' && partner === 'west') ||
        (base === 'west' && partner === 'east');
      expect(sameTeam).toBe(true);
    }
  });

  it('相对座位顺序辅助函数保持 0→1→2→3 循环', () => {
    expect(nextSeatOf(0)).toBe(1);
    expect(nextSeatOf(3)).toBe(0);
    expect(partnerSeatOf(0)).toBe(2);
    expect(partnerSeatOf(1)).toBe(3);
  });

  it('relativeSeatMap / engineSeatMap 与单点映射一致', () => {
    for (const base of ENGINE_SEATS) {
      const rel = relativeSeatMap(base);
      const abs = engineSeatMap(base);
      for (const seat of ENGINE_SEATS) expect(engineSeatOf(rel[seat], base)).toBe(seat);
      for (const r of [0, 1, 2, 3] as const) expect(rel[abs[r]]).toBe(r);
    }
  });
});

describe('Combo 组合键编码', () => {
  it('炸弹类类别基数按 4炸<5炸<同花顺<6炸<7炸<8炸<天王炸 严格递增', () => {
    const order: Array<[ComboType, number]> = [
      ['bomb', 4],
      ['bomb', 5],
      ['straightFlush', 5],
      ['bomb', 6],
      ['bomb', 7],
      ['bomb', 8],
      ['jokerBomb', 4],
    ];
    const bases = order.map(([type, size]) => comboClassBase(type, size));
    for (let i = 1; i < bases.length; i += 1) {
      expect(bases[i]).toBeGreaterThan(bases[i - 1]);
    }
    // 任意炸弹类基数都大于任意非炸弹基数
    expect(bases[0]).toBeGreaterThan(comboClassBase('steelPlate', 6));
  });

  it('非炸弹类别基数顺序：单张<对子<三条<三带二<顺子<木板<钢板', () => {
    const order: Array<[ComboType, number]> = [
      ['single', 1],
      ['pair', 2],
      ['triple', 3],
      ['fullHouse', 5],
      ['straight', 5],
      ['consecutivePairs', 6],
      ['steelPlate', 6],
    ];
    const bases = order.map(([type, size]) => comboClassBase(type, size));
    for (let i = 1; i < bases.length; i += 1) {
      expect(bases[i]).toBeGreaterThan(bases[i - 1]);
    }
  });

  it('comboFromHand 输出正确的牌型 / 张数 / 逢人配用量 / 组合键', () => {
    const level: Level = '5';
    // 三个 7 + 红桃 5（逢人配）→ 4 张炸弹
    const evaluated = evaluate(cards('S7', 'C7', 'D7', 'H5'), level);
    expect(evaluated?.kind).toBe('bomb');
    const combo = comboFromHand(evaluated!, level);
    expect(combo.type).toBe('bomb');
    expect(combo.size).toBe(4);
    expect(combo.wildUsed).toBe(1);
    expect(combo.key).toBe(comboKey('bomb', 4, 7));
    expect(comboBaseOf(combo)).toBe(comboClassBase('bomb', 4));
    expect(comboPointOf(combo)).toBe(7);
    expect(isBombClass(combo)).toBe(true);

    // 普通单张：wildUsed = 0，点数即有效点数
    const single = comboOf(['S9'], level);
    expect(single.type).toBe('single');
    expect(single.size).toBe(1);
    expect(single.wildUsed).toBe(0);
    expect(comboPointOf(single)).toBe(9);
    expect(isBombClass(single)).toBe(false);
    expect(comboBombTier(single)).toBe(0);
  });
});

describe('beats（完全委托引擎 compareHands）', () => {
  const level: Level = '2';

  it('同类牌型按点数比较；级牌高于 A；不同牌型不可比', () => {
    const single9 = comboOf(['S9'], level);
    const single8 = comboOf(['S8'], level);
    expect(beats(single9, single8)).toBe(true);
    expect(beats(single8, single9)).toBe(false);

    const pair9 = comboOf(['S9', 'C9'], level);
    expect(beats(pair9, single8)).toBe(false);
    expect(beats(single8, pair9)).toBe(false);

    const levelSingle = comboOf(['S2'], level); // 打 2 时 2 是级牌（有效点数 15）
    const aceSingle = comboOf(['SA'], level);
    expect(beats(levelSingle, aceSingle)).toBe(true);
    expect(beats(aceSingle, levelSingle)).toBe(false);

    const pairTwos = comboOf(['S2', 'C2'], level);
    const pairAces = comboOf(['SA', 'CA'], level);
    expect(beats(pairTwos, pairAces)).toBe(true);
  });

  it('炸弹序：4炸<5炸<同花顺<6炸<7炸<8炸<天王炸，炸弹压任意非炸弹', () => {
    const straight = comboOf(['S3', 'C4', 'D5', 'S6', 'C7'], level);
    const bomb4 = comboOf(['S9', 'C9', 'D9', 'H9'], level);
    const bomb5 = comboOf(['S8', 'C8', 'D8', 'H8', 'S8'], level); // 两张黑桃 8（两副牌）
    const straightFlush = comboOf(['S3', 'S4', 'S5', 'S6', 'S7'], level);
    const bomb6 = comboOf(['S7', 'C7', 'D7', 'H7', 'S7', 'C7'], level);
    const bomb7 = comboOf(['S6', 'C6', 'D6', 'H6', 'S6', 'C6', 'D6'], level);
    const bomb8 = comboOf(['S4', 'C4', 'D4', 'H4', 'S4', 'C4', 'D4', 'H4'], level);
    const jokerBomb = comboOf(['LJ', 'LJ', 'BJ', 'BJ'], level);

    expect(straight.type).toBe('straight');
    expect(straightFlush.type).toBe('straightFlush');
    expect(jokerBomb.type).toBe('jokerBomb');

    expect(beats(bomb4, straight)).toBe(true);
    expect(beats(straight, bomb4)).toBe(false);
    expect(beats(bomb5, bomb4)).toBe(true);
    expect(beats(bomb4, bomb5)).toBe(false);
    expect(beats(straightFlush, bomb5)).toBe(true);
    expect(beats(bomb5, straightFlush)).toBe(false);
    expect(beats(bomb6, straightFlush)).toBe(true);
    expect(beats(straightFlush, bomb6)).toBe(false);
    expect(beats(bomb7, bomb6)).toBe(true);
    expect(beats(bomb8, bomb7)).toBe(true);
    expect(beats(jokerBomb, bomb8)).toBe(true);
    expect(beats(bomb8, jokerBomb)).toBe(false);

    // 同档炸弹比点数
    const bomb9 = comboOf(['S9', 'C9', 'D9', 'H9'], level);
    const bomb10 = comboOf(['S10', 'C10', 'D10', 'H10'], level);
    expect(beats(bomb10, bomb9)).toBe(true);
    expect(beats(bomb9, bomb10)).toBe(false);
  });

  it('与引擎 canBeat 在同一组样本上完全一致', () => {
    const samples: Combo[] = [
      comboOf(['S3'], level),
      comboOf(['S2'], level),
      comboOf(['SA'], level),
      comboOf(['S9', 'C9'], level),
      comboOf(['S3', 'C4', 'D5', 'S6', 'C7'], level),
      comboOf(['S3', 'S4', 'S5', 'S6', 'S7'], level),
      comboOf(['S9', 'C9', 'D9', 'H9'], level),
      comboOf(['S8', 'C8', 'D8', 'H8', 'S8'], level),
      comboOf(['LJ', 'LJ', 'BJ', 'BJ'], level),
    ];
    for (const a of samples) {
      for (const b of samples) {
        const handA = evaluate(a.cards, level);
        const handB = evaluate(b.cards, level);
        expect(handA).not.toBeNull();
        expect(handB).not.toBeNull();
        expect(beats(a, b)).toBe(canBeat(handA!, handB!));
      }
    }
  });
});

describe('legalActions（引擎 HintEngine 映射）', () => {
  const level: Level = '2';

  it('领出：canPass 为 false，枚举全部可领出牌型且全部来自手牌', () => {
    const hand = cards('S3', 'S4', 'S5', 'S6', 'C7', 'S9', 'C9');
    const observation = observationOf({ hand, level });
    const legal = legalActions(observation);
    expect(legal.canPass).toBe(false);
    expect(legal.combos.length).toBeGreaterThan(0);

    const types = new Set(legal.combos.map((combo) => combo.type));
    expect(types.has('single')).toBe(true);
    expect(types.has('pair')).toBe(true);
    expect(types.has('straight')).toBe(true);

    const handIds = new Set(hand.map((card) => card.id));
    for (const combo of legal.combos) {
      expect(evaluateAll(combo.cards, level).length).toBeGreaterThan(0);
      for (const card of combo.cards) expect(handIds.has(card.id)).toBe(true);
    }
  });

  it('跟牌：只给能压过桌面的组合，炸弹也在候选内', () => {
    const table = comboOf(['S5'], level);
    const hand = cards('S3', 'S9', 'C9', 'D9', 'H9');
    const observation = observationOf({ hand, level, lastPlay: table, lastPlaySeat: 3 });
    const legal = legalActions(observation);

    expect(legal.canPass).toBe(true);
    expect(legal.combos.length).toBeGreaterThan(0);
    for (const combo of legal.combos) expect(beats(combo, table)).toBe(true);
    expect(legal.combos.some((combo) => combo.type === 'bomb')).toBe(true);
    expect(legal.combos.every((combo) => combo.type !== 'pair')).toBe(true);
  });

  it('压不过且无炸弹：legal 为空但 canPass 为 true', () => {
    const table = comboOf(['SK'], level);
    const observation = observationOf({
      hand: cards('S3', 'S4'),
      level,
      lastPlay: table,
      lastPlaySeat: 1,
    });
    const legal = legalActions(observation);
    expect(legal.combos).toHaveLength(0);
    expect(legal.canPass).toBe(true);
  });

  it('逢人配可用于补齐牌型（领出时生成含配组合）', () => {
    const wildLevel: Level = '5';
    const observation = observationOf({ hand: cards('S3', 'H5'), level: wildLevel });
    const legal = legalActions(observation);
    const pairCombo = legal.combos.find((combo) => combo.type === 'pair');
    expect(pairCombo).toBeDefined();
    expect(pairCombo!.wildUsed).toBe(1);
    expect(pairCombo!.size).toBe(2);
  });

  it('legal 中的每个组合都能通过规则引擎校验（领出与跟牌）', () => {
    const setupHands = {
      north: cards('S3', 'S4', 'S5', 'S6', 'S7', 'S9'),
      east: cards('S9', 'C9'),
      south: cards('C3', 'D4'),
      west: cards('H6', 'S2'),
    };
    const round = new GameRound({
      level,
      roundNumber: 1,
      hands: setupHands,
      firstLead: 'north',
    });

    const leadObs = observeRound(round, 'north');
    const leadLegal = legalActions(leadObs);
    expect(leadLegal.combos.length).toBeGreaterThan(0);
    // S3-S7 全是黑桃，按引擎“禁止炸弹降级”规则只能作为同花顺
    expect(leadLegal.combos.some((combo) => combo.type === 'straightFlush')).toBe(true);
    for (const combo of leadLegal.combos) {
      expect(round.validatePlay('north', combo.cards).ok).toBe(true);
    }

    // north 领出单张 3，轮到 east 跟牌
    const leadSingle = leadLegal.combos.find(
      (combo) => combo.type === 'single' && comboPointOf(combo) === 3,
    );
    expect(leadSingle).toBeDefined();
    round.play('north', leadSingle!.cards);

    const followObs = observeRound(round, 'east');
    const followLegal = legalActions(followObs);
    expect(followLegal.canPass).toBe(true);
    expect(followLegal.combos.length).toBeGreaterThan(0);
    for (const combo of followLegal.combos) {
      expect(round.validatePlay('east', combo.cards).ok).toBe(true);
      expect(beats(combo, followObs.lastPlay!)).toBe(true);
    }
  });
});

describe('进还贡合法集合（TributeManager 映射）', () => {
  const level: Level = '2';

  it('进贡候选为除逢人配外点数最大的牌，同点数多张全部列出', () => {
    const hand = cards('S5', 'C5', 'H2', 'SA', 'DA');
    const options = tributeCardOptions(hand, level);
    const expectedIds = hand
      .filter((card) => card.rank === 'A')
      .map((card) => card.id)
      .sort();
    expect(options.map((card) => card.id).sort()).toEqual(expectedIds);

    const single = tributeCardOptions(cards('S3', 'H2', 'C9'), level);
    expect(single).toHaveLength(1);
    expect(single[0].rank).toBe('9');
  });

  it('还贡候选为点数不大于 10 且非级牌（含逢人配）的牌', () => {
    const hand = cards('S3', 'S10', 'SJ', 'H2', 'S2', 'LJ');
    const wildCard = hand.find((card) => card.suit === 'hearts')!;
    const options = returnCardOptions(hand, level);
    // 打 2：S2 是级牌（各花色均不可还），只剩 3 与 10
    expect(options.map((card) => card.rank).sort()).toEqual(['10', '3']);
    expect(options.some((card) => card.id === wildCard.id)).toBe(false);
    expect(options.some((card) => card.rank === 'J' || card.rank === 'smallJoker')).toBe(false);
  });

  it('手中没有不大于 10 的非级牌时回退到除逢人配外全部牌可选（与 rlcard 兜底一致）', () => {
    const options = returnCardOptions(cards('SJ', 'SQ', 'SK'), level);
    expect(options.map((card) => card.rank)).toEqual(['J', 'Q', 'K']);
  });
});
