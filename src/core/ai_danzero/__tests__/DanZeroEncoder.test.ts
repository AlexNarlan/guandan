import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { GameRound } from '../../GameRound';
import { NORMAL_RANKS } from '../../types';
import type { Card, Level, Suit } from '../../types';
import { comboFromHand, observeRound } from '../../ai_v2/adapter';
import type {
  Combo,
  Observation,
  ObservationTeamLevels,
  PlayRecord,
  Seat,
} from '../../ai_v2/types';
import {
  DANZERO_STATE_BLOCKS,
  card2array,
  cardSlotOf,
  encodeAction,
  encodeState,
  getUseMinusOneForPassOnly,
  proc_universal,
  procUniversal,
  setPlayedBlocksTraceSink,
  setUseMinusOneForPassOnly,
} from '../DanZeroEncoder';
import type { DanZeroPlayedBlockTrace } from '../DanZeroEncoder';
import { DANZERO_ACTION_DIM, DANZERO_STATE_DIM } from '../DanZeroModel';
import goldenRaw from '../danzero_golden_samples.json?raw';
import metaRaw from '../danzero_weights_meta.json?raw';

interface GoldenSample {
  readonly id: number;
  readonly name: string;
  readonly input: readonly number[];
}

const GOLDEN = JSON.parse(goldenRaw) as { samples: readonly GoldenSample[] };
const META = JSON.parse(metaRaw) as {
  readonly input_feature_layout: readonly { name: string; offset: number; length: number }[];
};

const SLOT_SUITS: readonly Suit[] = ['hearts', 'spades', 'clubs', 'diamonds'];
const SLOT_COUNT = 54;

function sampleOf(name: string): GoldenSample {
  const found = GOLDEN.samples.find((sample) => sample.name === name);
  if (!found) throw new Error(`golden sample not found: ${name}`);
  return found;
}

/** 由 54 维手牌块还原 Card 列表（槽位升序；用于与黄金样本交叉校验） */
function cardsFromHandBlock(vector: ArrayLike<number>): Card[] {
  const result: Card[] = [];
  for (let slot = 0; slot < SLOT_COUNT; slot += 1) {
    const count = Math.round(vector[slot]);
    for (let k = 0; k < count; k += 1) {
      if (slot === 52) {
        result.push({ id: `decode-${slot}-${k}`, suit: null, rank: 'smallJoker' });
      } else if (slot === 53) {
        result.push({ id: `decode-${slot}-${k}`, suit: null, rank: 'bigJoker' });
      } else {
        result.push({
          id: `decode-${slot}-${k}`,
          suit: SLOT_SUITS[slot % 4],
          rank: NORMAL_RANKS[Math.floor(slot / 4)],
        });
      }
    }
  }
  return result;
}

function blockOf(state: ArrayLike<number>, offset: number, length: number): number[] {
  return Array.from({ length }, (_, index) => state[offset + index]);
}

function sumBlock(state: ArrayLike<number>, offset: number, length: number): number {
  let total = 0;
  for (let i = 0; i < length; i += 1) total += state[offset + i];
  return total;
}

function comboOf(specs: readonly string[], level: Level): Combo {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试牌组不是合法牌型：${specs.join(' ')}`);
  return comboFromHand(hand, level);
}

function observationOf(options: {
  readonly hand: readonly Card[];
  readonly handCounts?: Partial<Record<Seat, number>>;
  readonly playHistory?: readonly PlayRecord[];
  readonly finishedOrder?: readonly Seat[];
  readonly level?: Level;
  readonly teamLevels?: ObservationTeamLevels | null;
}): Observation {
  return Object.freeze({
    hand: Object.freeze([...options.hand]),
    handCounts: Object.freeze({
      0: options.hand.length,
      1: 27,
      2: 27,
      3: 27,
      ...options.handCounts,
    }),
    playHistory: Object.freeze([...(options.playHistory ?? [])]),
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: Object.freeze([...(options.finishedOrder ?? [])]),
    level: options.level ?? '2',
    teamLevels: options.teamLevels ?? null,
    tribute: null,
  });
}

function playRecord(
  seat: Seat,
  combo: Combo | null,
  remaining: number,
  leading = false,
): PlayRecord {
  return Object.freeze({ seat, combo, remaining, leading });
}

describe('DanZeroEncoder 牌槽位与 card2array', () => {
  it('槽位口径：rank * 4 + suit（H=0, S=1, C=2, D=3），小王 52 / 大王 53', () => {
    expect(cardSlotOf(cards('H2')[0])).toBe(0);
    expect(cardSlotOf(cards('S2')[0])).toBe(1);
    expect(cardSlotOf(cards('C2')[0])).toBe(2);
    expect(cardSlotOf(cards('D2')[0])).toBe(3);
    expect(cardSlotOf(cards('H7')[0])).toBe(5 * 4 + 0);
    expect(cardSlotOf(cards('S7')[0])).toBe(5 * 4 + 1);
    expect(cardSlotOf(cards('DA')[0])).toBe(12 * 4 + 3);
    expect(cardSlotOf(cards('LJ')[0])).toBe(52);
    expect(cardSlotOf(cards('BJ')[0])).toBe(53);
  });

  it('空牌返回全 0；[-1] 哨兵返回全 -1；重复牌累计多重计数', () => {
    const empty = card2array([]);
    expect(empty).toHaveLength(54);
    expect(Array.from(empty).every((value) => value === 0)).toBe(true);

    const sentinel = card2array([-1]);
    expect(sentinel).toHaveLength(54);
    expect(Array.from(sentinel).every((value) => value === -1)).toBe(true);

    const multi = card2array(cards('H7', 'H7', 'S7', 'BJ'));
    expect(multi[20]).toBe(2); // H7 × 2
    expect(multi[21]).toBe(1); // S7
    expect(multi[53]).toBe(1); // 大王
    expect(sumBlock(multi, 0, 54)).toBe(4);
  });

  it('与黄金样本 level_card_wildcard_heavy 的手牌块逐位一致（锚定 H,S,C,D 花色顺序）', () => {
    const sample = sampleOf('level_card_wildcard_heavy');
    const handBlock = sample.input.slice(0, 54);
    const decoded = cardsFromHandBlock(handBlock);
    expect(decoded).toHaveLength(25);
    expect(Array.from(card2array(decoded))).toEqual(handBlock);
    // 手牌里 H7/S7/C7/D7 各两张：槽位 20/21/22/23 均为 2
    for (const slot of [20, 21, 22, 23]) {
      expect(handBlock[slot]).toBe(2);
    }
  });
});

describe('DanZeroEncoder procUniversal（红桃逢人配 12 维特征）', () => {
  it('无通配牌返回全 0（与原始别名 proc_universal 指向同一函数）', () => {
    expect(proc_universal).toBe(procUniversal);
    const result = procUniversal(card2array(cards('S5', 'C6', 'D9')), '7');
    expect(result).toHaveLength(12);
    expect(Array.from(result).every((value) => value === 0)).toBe(true);
  });

  it('含通配牌 + 同花色窗口缺 1 张 → 同花顺补位潜力（res[1]=1）', () => {
    // 打 7：H7 为通配牌；红桃 5,6,8,9 + 逢人配可补 7 → 5..9 同花顺
    const hand = card2array(cards('H7', 'H5', 'H6', 'H8', 'H9'));
    const result = procUniversal(hand, '7');
    expect(Array.from(result)).toEqual([1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
  });

  it('炸弹潜力阶梯 / 三带二 / 2+2+1 结构位（res[5..7], res[9], res[10]）', () => {
    // 打 7：wild H7；S7 C7 D7（3 门）+ H6 S6（2 门）+ C8（1 门）
    const hand = card2array(cards('H7', 'S7', 'C7', 'D7', 'H6', 'S6', 'C8'));
    const result = procUniversal(hand, '7');
    expect(result[0]).toBe(1); // 有通配牌
    expect(result[1]).toBe(0); // 无同花顺补位窗口
    expect(Array.from(result.slice(2, 5))).toEqual([0, 0, 0]);
    expect(Array.from(result.slice(5, 8))).toEqual([1, 1, 1]); // 最大 3 门 → 3/2/1 阶梯
    expect(result[8]).toBe(0); // 末尾连续点数不足 4
    expect(result[9]).toBe(1); // 6(2 门) + 7(3 门) → 3+2
    expect(result[10]).toBe(1); // 6(2)+7(3)+8(1) → 2+2+1 结构
    expect(result[11]).toBe(0); // 无相邻 2+2
  });
});

describe('DanZeroEncoder 状态块布局与 encodeState（513 维）', () => {
  // 本组用例校验「原始 DanZero 特征口径」（与训练数据一致）：只 PASS 过的座位写全 -1 哨兵。
  // 全局默认已切换为满血口径（全 0），故这里显式打开哨兵口径，用例结束后恢复默认。
  beforeEach(() => {
    setUseMinusOneForPassOnly(true);
  });
  afterEach(() => {
    setUseMinusOneForPassOnly(false);
  });

  it('DANZERO_STATE_BLOCKS 与 danzero_weights_meta.json 的 input_feature_layout 严格一致', () => {
    const metaStateBlocks = META.input_feature_layout.slice(0, 14);
    expect(DANZERO_STATE_BLOCKS.map((block) => [block.name, block.offset, block.length])).toEqual(
      metaStateBlocks.map((block) => [block.name, block.offset, block.length]),
    );
    expect(META.input_feature_layout[14]).toEqual({
      name: 'candidate_action',
      offset: 513,
      length: 54,
    });
    const lastMetaBlock = META.input_feature_layout[13];
    expect(lastMetaBlock.offset + lastMetaBlock.length).toBe(DANZERO_STATE_DIM);
    expect(DANZERO_STATE_DIM + DANZERO_ACTION_DIM).toBe(567);
  });

  it('开局（无历史）：手牌 / 通配 / 未见牌 / 哨兵 / 张数 one-hot / 级牌 one-hot 全部正确', () => {
    const hand = cards('H7', 'S7');
    const state = encodeState(observationOf({ hand, level: '7' }));
    expect(state).toHaveLength(513);

    // 0..54 手牌
    expect(blockOf(state, 0, 54)).toEqual(Array.from(card2array(hand)));
    // 54..66 通配特征（有 wild → res[0]=1；最大 1 门 → res[7]=1）
    expect(blockOf(state, 54, 12)).toEqual([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]);
    // 66..120 未见牌 = 2 - 手牌
    const unseen = blockOf(state, 66, 54);
    expect(unseen[20]).toBe(1); // H7 手中有 1 张
    expect(unseen[21]).toBe(1); // S7 手中有 1 张
    expect(unseen[0]).toBe(2); // 未持有的槽位默认 2
    expect(unseen.every((value) => value >= 0 && value <= 2)).toBe(true);
    // 120..174 最近动作：开局无历史 → 全 -1；174..228 队友最近动作 → 全 -1
    expect(blockOf(state, 120, 54).every((value) => value === -1)).toBe(true);
    expect(blockOf(state, 174, 54).every((value) => value === -1)).toBe(true);
    // 228..390 三家已出牌 → 全 0
    expect(sumBlock(state, 228, 162)).toBe(0);
    // 390..474 三家剩余张数 one-hot（27 张 → 下标 27）
    expect(state[390 + 27]).toBe(1);
    expect(state[418 + 27]).toBe(1);
    expect(state[446 + 27]).toBe(1);
    expect(sumBlock(state, 390, 28)).toBe(1);
    expect(sumBlock(state, 418, 28)).toBe(1);
    expect(sumBlock(state, 446, 28)).toBe(1);
    // 474..513 级牌 one-hot：打 7 → 下标 5
    expect(state[474 + 5]).toBe(1);
    expect(state[487 + 5]).toBe(1);
    expect(state[500 + 5]).toBe(1);
    expect(sumBlock(state, 474, 39)).toBe(3);
  });

  it('中局：最近动作为 PASS → 全 0；队友动作 / 三家已出牌 / 未见牌扣减正确', () => {
    const hand = cards('H7', 'S9', 'C4');
    const history: PlayRecord[] = [
      playRecord(0, comboOf(['D5'], '7'), 20, true),
      playRecord(1, comboOf(['S3', 'S3'], '7'), 20),
      playRecord(2, comboOf(['H6'], '7'), 20),
      playRecord(3, null, 21),
    ];
    const state = encodeState(
      observationOf({
        hand,
        level: '7',
        handCounts: { 1: 20, 2: 19, 3: 21 },
        playHistory: history,
      }),
    );

    // last_action：最近一条是 PASS → 全 0
    expect(blockOf(state, 120, 54).every((value) => value === 0)).toBe(true);
    // last_teammate_action：对家最近出牌 H6 → 槽位 16
    expect(state[174 + 16]).toBe(1);
    expect(sumBlock(state, 174, 54)).toBe(1);
    // 下家已出牌 S3 × 2（槽位 5）；对家 H6（槽位 16）；上家恰好 PASS 1 次（未出真牌）→ 全 -1 哨兵
    expect(state[228 + 5]).toBe(2);
    expect(sumBlock(state, 228, 54)).toBe(2);
    expect(state[282 + 16]).toBe(1);
    expect(sumBlock(state, 282, 54)).toBe(1);
    expect(blockOf(state, 336, 54).every((value) => value === -1)).toBe(true);
    expect(sumBlock(state, 336, 54)).toBe(-54);
    // 未见牌：2 - 手牌 - 已出牌（D5 / S3×2 / H6）
    expect(state[66 + 15]).toBe(1); // D5：已出 1 张
    expect(state[66 + 5]).toBe(0); // S3：已出 2 张
    expect(state[66 + 16]).toBe(1); // H6：已出 1 张
    expect(state[66 + 20]).toBe(1); // H7 在手中 1 张
    expect(state[66 + 29]).toBe(1); // S9 在手中 1 张
    expect(state[66 + 10]).toBe(1); // C4 在手中 1 张
    expect(state[66 + 0]).toBe(2); // 未涉及槽位仍为 2
    // 张数 one-hot
    expect(state[390 + 20]).toBe(1);
    expect(state[418 + 19]).toBe(1);
    expect(state[446 + 21]).toBe(1);
  });

  it('最近动作为出牌 / 队友已出完 / 无队友记录 的哨兵语义', () => {
    const hand = cards('S9');
    const downPlay = playRecord(1, comboOf(['S3', 'S3'], '7'), 20);
    const withDownLast = encodeState(
      observationOf({ hand, level: '7', playHistory: [downPlay] }),
    );
    expect(withDownLast[120 + 5]).toBe(2); // last_action = S3 × 2
    expect(sumBlock(withDownLast, 120, 54)).toBe(2);
    expect(blockOf(withDownLast, 174, 54).every((value) => value === -1)).toBe(true);

    const partnerPlay = playRecord(2, comboOf(['H6'], '7'), 20);
    const partnerFinished = encodeState(
      observationOf({
        hand,
        level: '7',
        playHistory: [partnerPlay],
        finishedOrder: [2],
      }),
    );
    expect(blockOf(partnerFinished, 174, 54).every((value) => value === -1)).toBe(true);
    expect(partnerFinished[282 + 16]).toBe(1); // 但队友已出牌累计仍保留
  });

  it('级牌上下文可覆盖己方 / 敌方级牌（缺省取 observation.level）', () => {
    const state = encodeState(observationOf({ hand: cards('S9'), level: '7' }), {
      selfLevel: '5',
      opponentLevel: 'A',
    });
    expect(state[474 + 3]).toBe(1); // 己方打 5
    expect(state[487 + 12]).toBe(1); // 敌方打 A
    expect(state[500 + 5]).toBe(1); // 当前打 7
  });

  it('三家已出牌累计三态：从未行动 → 全 0；只 PASS → 全 -1；出过真牌后忽略其 PASS 记录', () => {
    const hand = cards('S9');
    const history: PlayRecord[] = [
      // 下家（1）：先 PASS → 出对 3 → 再 PASS → 已出过真牌，只累加真牌计数（忽略 PASS）
      playRecord(1, null, 27),
      playRecord(1, comboOf(['S3', 'C3'], '7'), 25),
      playRecord(1, null, 25),
      // 对家（2）：恰好 PASS 1 次、从未出真牌 → 全 -1 哨兵
      playRecord(2, null, 27),
      // 上家（3）：从未轮到行动（无记录）→ 全 0
    ];
    const state = encodeState(observationOf({ hand, level: '7', playHistory: history }));

    expect(state[228 + 5]).toBe(1); // S3（槽位 1*4+1）
    expect(state[228 + 6]).toBe(1); // C3（槽位 1*4+2）
    expect(sumBlock(state, 228, 54)).toBe(2);
    expect(blockOf(state, 282, 54).every((value) => value === -1)).toBe(true);
    expect(sumBlock(state, 282, 54)).toBe(-54);
    expect(sumBlock(state, 336, 54)).toBe(0);
  });

  it('复现「打 A（南北 A / 东西 2）：西领出 223344 → 北 PASS → 东手握 ♥34567 同花顺」：北家累计块全 -1，东家三段级数 = [2, A, A]', () => {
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
    round.play('west', west.slice(0, 6)); // 西领出连对 223344
    round.pass('north'); // 北 PASS，轮到东家

    const observation = observeRound(round, 'east');
    expect(observation.level).toBe('A');
    expect(observation.teamLevels).toEqual({
      northSouth: 'A',
      eastWest: '2',
      selfTeam: 'eastWest',
    });

    const state = encodeState(observation);
    // 观察者 = 东家：0=东、1=南（下家）、2=西（对家）、3=北（上家）
    // 北家恰好 PASS 1 次、从未打出真牌 → 上家累计块全 -1（不再错填为全 0）
    expect(blockOf(state, 336, 54).every((value) => value === -1)).toBe(true);
    expect(sumBlock(state, 336, 54)).toBe(-54);
    // 南家从未轮到行动 → 下家累计块全 0
    expect(sumBlock(state, 228, 54)).toBe(0);
    // 西家（对家）已打出连对 223344 共 6 张 → 对家累计块合计 6
    expect(sumBlock(state, 282, 54)).toBe(6);
    // 后 39 维：己方（东西打 2）= 2 → 下标 0；敌方（南北打 A）= A → 下标 12；当前主牌 = A → 下标 12
    expect(state[474 + 0]).toBe(1);
    expect(state[487 + 12]).toBe(1);
    expect(state[500 + 12]).toBe(1);
    expect(sumBlock(state, 474, 39)).toBe(3);
  });

  it('teamLevels 自动填入三段级数：南北队观察者取 [A, 2, A]，显式 levelContext 仍可覆盖', () => {
    const observation = observationOf({
      hand: cards('S9'),
      level: 'A',
      teamLevels: { northSouth: 'A', eastWest: '2', selfTeam: 'northSouth' },
    });

    const auto = encodeState(observation);
    expect(auto[474 + 12]).toBe(1); // 己方（南北）打 A
    expect(auto[487 + 0]).toBe(1); // 敌方（东西）打 2
    expect(auto[500 + 12]).toBe(1); // 当前主牌 A
    expect(sumBlock(auto, 474, 39)).toBe(3);

    const overridden = encodeState(observation, { selfLevel: '5', opponentLevel: 'K' });
    expect(overridden[474 + 3]).toBe(1); // 显式覆盖：己方打 5
    expect(overridden[487 + 11]).toBe(1); // 显式覆盖：敌方打 K
    expect(overridden[500 + 12]).toBe(1); // 当前主牌仍取 observation.level
  });

  it('与黄金样本 opening_27_cards_single_candidate 交叉校验（除手工常量 universal 块）', () => {
    const sample = sampleOf('opening_27_cards_single_candidate');
    const hand = cardsFromHandBlock(sample.input.slice(0, 54));
    expect(hand).toHaveLength(27);
    const state = encodeState(observationOf({ hand, level: '2' }));

    // 手牌 / 未见牌 / 最近动作 / 队友最近动作 / 三家已出牌 / 张数 one-hot / 级牌 one-hot 应与黄金样本一致
    const ranges: readonly (readonly [number, number])[] = [
      [0, 54],
      [66, 120],
      [120, 174],
      [174, 228],
      [228, 390],
      [390, 474],
      [474, 513],
    ];
    for (const [start, end] of ranges) {
      expect(Array.from(state.slice(start, end))).toEqual(sample.input.slice(start, end));
    }
    // 说明：黄金样本的 universal_card_flags 是导出脚本写入的手工常量（[1,0,...]），
    // 并非由 proc_universal 计算，因此不对该 12 维块做等价比对。

    // 候选动作：黄金样本为最低槽位单张 → 校验 encodeAction 的 513..567 块
    const singleHand = evaluate([hand[0]], '2');
    expect(singleHand).not.toBeNull();
    if (singleHand) {
      const action = encodeAction(comboFromHand(singleHand, '2'));
      expect(Array.from(action)).toEqual(sample.input.slice(513, 567));
    }
  });

  it('encodeAction：PASS → 全 0；出牌 → card2array(combo.cards)', () => {
    const pass = encodeAction('pass');
    expect(pass).toHaveLength(54);
    expect(Array.from(pass).every((value) => value === 0)).toBe(true);
    expect(Array.from(encodeAction(null)).every((value) => value === 0)).toBe(true);

    const combo = comboOf(['H7', 'S7'], '7');
    const action = encodeAction(combo);
    expect(action).toHaveLength(54);
    expect(Array.from(action)).toEqual(Array.from(card2array(combo.cards)));
    expect(action[20]).toBe(1);
    expect(action[21]).toBe(1);
  });

});

describe('DanZeroEncoder 「恰好 1 次 PASS → -1」次数相关哨兵与诊断打点', () => {
  afterEach(() => {
    setUseMinusOneForPassOnly(false); // 恢复满血口径默认（全 0）
    setPlayedBlocksTraceSink(null);
  });

  it('默认全局开关为 false（恰好 1 次 PASS → 全 0 满血口径）；切换为 true 后恢复哨兵全 -1', () => {
    const hand = cards('S9');
    const history: PlayRecord[] = [
      playRecord(1, null, 27), // 下家恰好 PASS 1 次（从未出真牌）
      playRecord(2, comboOf(['S3'], '7'), 26), // 对家已出真牌
      // 上家从未轮到行动
    ];
    const obs = observationOf({ hand, level: '7', playHistory: history });

    expect(getUseMinusOneForPassOnly()).toBe(false);
    const legacyState = encodeState(obs);
    expect(sumBlock(legacyState, 228, 54)).toBe(0);
    expect(sumBlock(legacyState, 282, 54)).toBe(1);
    expect(sumBlock(legacyState, 336, 54)).toBe(0);

    setUseMinusOneForPassOnly(true);
    expect(getUseMinusOneForPassOnly()).toBe(true);
    const sentinelState = encodeState(obs);
    expect(blockOf(sentinelState, 228, 54).every((value) => value === -1)).toBe(true);
    expect(sumBlock(sentinelState, 282, 54)).toBe(1);
    expect(sumBlock(sentinelState, 336, 54)).toBe(0);
  });

  it('encodeState options 可按次覆盖全局开关（不改全局值），并上报三家累计块诊断打点', () => {
    const hand = cards('S9');
    const history: PlayRecord[] = [
      playRecord(1, null, 27),
      playRecord(1, null, 27),
      playRecord(2, null, 27),
    ];
    const obs = observationOf({ hand, level: '7', playHistory: history });

    let trace: readonly DanZeroPlayedBlockTrace[] = [];
    const legacy = encodeState(obs, {}, {
      useMinusOneForPassOnly: false,
      onPlayedBlocks: (blocks) => {
        trace = blocks;
      },
    });
    expect(sumBlock(legacy, 228, 54)).toBe(0);
    expect(sumBlock(legacy, 282, 54)).toBe(0);
    expect(sumBlock(legacy, 336, 54)).toBe(0);
    expect(trace.map((item) => item.seat)).toEqual([1, 2, 3]);
    expect(trace[0]).toMatchObject({
      records: 2,
      passCount: 2,
      realPlays: 0,
      realCards: 0,
      acted: true,
      sentinel: false,
      allZero: true,
    });
    expect(trace[1]).toMatchObject({
      records: 1,
      passCount: 1,
      acted: true,
      sentinel: false,
      allZero: true,
    });
    expect(trace[2]).toMatchObject({
      records: 0,
      passCount: 0,
      acted: false,
      sentinel: false,
      allZero: true,
    });
    expect(getUseMinusOneForPassOnly()).toBe(false); // 全局值（默认 false）不受按次覆盖影响

    const withSentinel = encodeState(obs, {}, {
      useMinusOneForPassOnly: true,
      onPlayedBlocks: (blocks) => {
        trace = blocks;
      },
    });
    // 下家：PASS 2 次且从未出真牌 → 原版 reduce 得 [-1,-1] ≠ [-1]，card2array 跳过全部 -1 → 全 0
    expect(sumBlock(withSentinel, 228, 54)).toBe(0);
    expect(blockOf(withSentinel, 228, 54).every((value) => value === 0)).toBe(true);
    // 对家：恰好 1 次 PASS 且从未出真牌 → 原版 reduce 得 [-1] → 全 -1 哨兵
    expect(blockOf(withSentinel, 282, 54).every((value) => value === -1)).toBe(true);
    expect(sumBlock(withSentinel, 282, 54)).toBe(-54);
    // 上家：从未轮到行动 → 全 0
    expect(sumBlock(withSentinel, 336, 54)).toBe(0);
    expect(trace[0]).toMatchObject({
      records: 2,
      passCount: 2,
      realPlays: 0,
      sentinel: false,
      allZero: true,
    });
    expect(trace[1]).toMatchObject({
      records: 1,
      passCount: 1,
      realPlays: 0,
      sentinel: true,
      allZero: false,
    });
    expect(trace[2]).toMatchObject({ records: 0, sentinel: false, allZero: true });
  });

  it('PASS 2 次以上且从未出真牌 → 累计块全 0（非全 -1，对齐 card2array 的 ==[-1] 单元素守卫）', () => {
    const hand = cards('S9');
    const history: PlayRecord[] = [
      playRecord(1, null, 27),
      playRecord(1, null, 27), // 下家：PASS × 2，从未出真牌
      playRecord(2, null, 27),
      playRecord(2, null, 27),
      playRecord(2, null, 27), // 对家：PASS × 3，从未出真牌
      // 上家：从未轮到行动
    ];
    const obs = observationOf({ hand, level: '7', playHistory: history });
    let trace: readonly DanZeroPlayedBlockTrace[] = [];
    const state = encodeState(obs, {}, {
      onPlayedBlocks: (blocks) => {
        trace = blocks;
      },
    });

    expect(blockOf(state, 228, 54).every((value) => value === 0)).toBe(true);
    expect(blockOf(state, 282, 54).every((value) => value === 0)).toBe(true);
    expect(blockOf(state, 336, 54).every((value) => value === 0)).toBe(true);
    expect(trace[0]).toMatchObject({
      records: 2,
      passCount: 2,
      realPlays: 0,
      realCards: 0,
      sentinel: false,
      allZero: true,
    });
    expect(trace[1]).toMatchObject({
      records: 3,
      passCount: 3,
      realPlays: 0,
      realCards: 0,
      sentinel: false,
      allZero: true,
    });
    expect(trace[2]).toMatchObject({ records: 0, sentinel: false, allZero: true });
  });

  it('恰好 1 次 PASS 且从未出真牌 → 全 -1 哨兵；PASS 后再出真牌只计真牌', () => {
    setUseMinusOneForPassOnly(true); // 本用例校验哨兵口径（默认已为满血口径全 0）
    const hand = cards('S9');
    const history: PlayRecord[] = [
      playRecord(1, null, 27), // 下家：恰好 1 次 PASS，从未出真牌 → 全 -1
      playRecord(2, null, 27), // 对家：先 PASS 后出真牌 → 只计真牌（忽略 PASS）
      playRecord(2, comboOf(['S3'], '7'), 26),
      // 上家：从未轮到行动 → 全 0
    ];
    const obs = observationOf({ hand, level: '7', playHistory: history });
    let trace: readonly DanZeroPlayedBlockTrace[] = [];
    const state = encodeState(obs, {}, {
      onPlayedBlocks: (blocks) => {
        trace = blocks;
      },
    });

    expect(blockOf(state, 228, 54).every((value) => value === -1)).toBe(true);
    expect(sumBlock(state, 228, 54)).toBe(-54);
    expect(trace[0]).toMatchObject({
      records: 1,
      passCount: 1,
      realPlays: 0,
      sentinel: true,
      allZero: false,
    });

    expect(state[282 + 5]).toBe(1); // S3（槽位 1*4+1）
    expect(sumBlock(state, 282, 54)).toBe(1);
    expect(trace[1]).toMatchObject({
      records: 2,
      passCount: 1,
      realPlays: 1,
      realCards: 1,
      sentinel: false,
      allZero: false,
    });

    expect(blockOf(state, 336, 54).every((value) => value === 0)).toBe(true);
    expect(trace[2]).toMatchObject({ records: 0, sentinel: false, allZero: true });
  });

  it('setPlayedBlocksTraceSink：全局打点回调在每次 encodeState 时触发，传 null 关闭', () => {
    setUseMinusOneForPassOnly(true); // 打点里 sentinel=true 需要哨兵口径
    const obs = observationOf({
      hand: cards('S9'),
      level: '7',
      playHistory: [playRecord(1, null, 27)],
    });
    const calls: Array<readonly DanZeroPlayedBlockTrace[]> = [];
    setPlayedBlocksTraceSink((blocks) => calls.push(blocks));
    encodeState(obs);
    encodeState(obs);
    expect(calls).toHaveLength(2);
    expect(calls[0][0].sentinel).toBe(true);

    setPlayedBlocksTraceSink(null);
    encodeState(obs);
    expect(calls).toHaveLength(2);
  });
});


