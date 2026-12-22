import { describe, expect, it } from 'vitest';
import { dealCards, mulberry32 } from '../../Deck';
import type { Seat as EngineSeat } from '../../Deck';
import { GameRound } from '../../GameRound';
import { legalActions, observeRound, observeTributeChoice } from '../adapter';
import { HeuristicAgent } from '../decision';
import { engineSeatOf, relativeSeatOf } from '../seats';
import type { Card, Observation } from '../types';

/** Observation 允许的字段白名单（与规格 M0 要求一一对应） */
const ALLOWED_KEYS = [
  'finishedOrder',
  'hand',
  'handCounts',
  'lastPlay',
  'lastPlaySeat',
  'level',
  'playHistory',
  'teamLevels',
  'tribute',
] as const;

type AllowedKey = (typeof ALLOWED_KEYS)[number];
type Assert<T extends true> = T;
type IsExact<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;
type HasKey<T, K extends PropertyKey> = K extends keyof T ? true : false;

/** 编译期断言：Observation 的字段集合必须恰好等于白名单（多一个字段都会编译失败） */
export type _ObservationKeysAreWhitelisted = Assert<IsExact<keyof Observation, AllowedKey>>;
/** 编译期断言：Observation 不含任何“他人手牌”字段 */
export type _NoHandsField = Assert<HasKey<Observation, 'hands'> extends false ? true : false>;
export type _NoOpponentHandsField = Assert<
  HasKey<Observation, 'opponentHands'> extends false ? true : false
>;
export type _NoOtherHandsField = Assert<HasKey<Observation, 'otherHands'> extends false ? true : false>;
/** 编译期断言：手牌字段只能是“自己的牌组” Card[] */
export type _HandIsCardArray = Assert<Observation['hand'] extends readonly Card[] ? true : false>;
export type _HandIsNotPerSeatRecord = Assert<
  Observation['hand'] extends Readonly<Record<number, readonly Card[]>> ? false : true
>;

const ENGINE_SEATS: readonly EngineSeat[] = ['north', 'east', 'south', 'west'];

/** 用 ai_v2 HeuristicAgent 推进一回合（只经 adapter 只读 Observation 决策） */
function takeAiTurn(round: GameRound): void {
  const seat = round.currentTurn;
  const observation = observeRound(round, seat);
  const legal = legalActions(observation);
  const agent = new HeuristicAgent();
  const action = agent.chooseAction(observation, legal.combos, legal.canPass);
  if (action === 'pass') round.pass(seat);
  else round.play(seat, action.cards);
}

/** 用 ai_v2 推进若干步，得到“对局中”的状态 */
function advance(round: GameRound, steps: number): void {
  let taken = 0;
  while (!round.isFinished && taken < steps) {
    takeAiTurn(round);
    taken += 1;
  }
}

describe('Observation 结构与信息边界', () => {
  it('运行期字段集合与白名单完全一致，且整体只读', () => {
    const deal = dealCards('2', mulberry32(11));
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    advance(round, 10);

    for (const viewer of ENGINE_SEATS) {
      const observation = observeRound(round, viewer);
      expect(Object.keys(observation).sort()).toEqual([...ALLOWED_KEYS].sort());
      expect(Object.isFrozen(observation)).toBe(true);
      expect(Object.isFrozen(observation.hand)).toBe(true);
      expect(Object.isFrozen(observation.handCounts)).toBe(true);
      expect(Object.isFrozen(observation.playHistory)).toBe(true);
      expect(Object.isFrozen(observation.finishedOrder)).toBe(true);
    }
  });

  it('Observation 序列化后不含任何其他玩家的剩余手牌', () => {
    const deal = dealCards('5', mulberry32(20260301));
    const round = new GameRound({
      level: '5',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    advance(round, 25);
    expect(round.isFinished).toBe(false);

    for (const viewer of ENGINE_SEATS) {
      const observation = observeRound(round, viewer);
      const serialized = JSON.stringify(observation);
      // 自己的手牌 id 必须出现（作为对照）
      for (const card of round.handOf(viewer)) {
        expect(serialized.includes(card.id)).toBe(true);
      }
      // 其余三家当前仍握在手里的牌 id 绝不能出现
      for (const seat of ENGINE_SEATS) {
        if (seat === viewer) continue;
        for (const card of round.handOf(seat)) {
          expect(serialized.includes(card.id)).toBe(false);
        }
      }
    }
  });

  it('handCounts 以观察者为相对 0 号位映射各家剩余张数', () => {
    const deal = dealCards('9', mulberry32(88));
    const round = new GameRound({
      level: '9',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    advance(round, 15);

    for (const viewer of ENGINE_SEATS) {
      const observation = observeRound(round, viewer);
      for (const rel of [0, 1, 2, 3] as const) {
        const abs = engineSeatOf(rel, viewer);
        expect(observation.handCounts[rel]).toBe(round.handSizeOf(abs));
      }
      // 相对 0 号位就是观察者本人：手牌张数与 handCounts[0] 一致
      expect(observation.hand).toHaveLength(observation.handCounts[0]);
      expect(observation.hand.map((card) => card.id)).toEqual(
        round.handOf(viewer).map((card) => card.id),
      );
    }
  });

  it('桌面状态（lastPlay / lastPlaySeat）与引擎一致', () => {
    const deal = dealCards('2', mulberry32(505));
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    advance(round, 1);
    // 领出第一手后，桌面有牌
    const lastMove = round.lastValidMove;
    const lastMoveBy = round.lastMoveBy;
    expect(lastMove).not.toBeNull();
    expect(lastMoveBy).not.toBeNull();

    const tableOwner = lastMoveBy as EngineSeat;
    for (const viewer of ENGINE_SEATS) {
      const observation = observeRound(round, viewer);
      expect(observation.lastPlay).not.toBeNull();
      expect(observation.lastPlay!.cards.map((card) => card.id)).toEqual(
        lastMove!.cards.map((card) => card.id),
      );
      expect(observation.lastPlay!.type).toBe(lastMove!.kind);
      expect(observation.lastPlaySeat).toBe(relativeSeatOf(tableOwner, viewer));
    }
  });

  it('playHistory 完整记录出牌与 pass，pass 记录保留当回合剩余张数', () => {
    const deal = dealCards('7', mulberry32(4242));
    const round = new GameRound({
      level: '7',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    advance(round, 40);

    const viewer: EngineSeat = 'north';
    const observation = observeRound(round, viewer);
    const history = observation.playHistory;

    const playEvents = round.events.filter((event) => event.type === 'play');
    const passEvents = round.events.filter((event) => event.type === 'pass');
    expect(history.filter((record) => record.combo !== null)).toHaveLength(playEvents.length);
    expect(history.filter((record) => record.combo === null)).toHaveLength(passEvents.length);

    // 独立重放事件日志：核对每条记录的剩余张数与 leading 标记
    const sizes: Record<EngineSeat, number> = { north: 27, east: 27, south: 27, west: 27 };
    let cursor = 0;
    let tableHasCards = false;
    for (const event of round.events) {
      if (event.type === 'play') {
        sizes[event.player] -= event.cards.length;
        const record = history[cursor];
        cursor += 1;
        expect(record.seat).toBe(relativeSeatOf(event.player, viewer));
        expect(record.remaining).toBe(sizes[event.player]);
        expect(record.leading).toBe(!tableHasCards);
        expect(record.combo).not.toBeNull();
        expect([...record.combo!.cards.map((card) => card.id)].sort()).toEqual(
          [...event.cards.map((card) => card.id)].sort(),
        );
        tableHasCards = true;
      } else if (event.type === 'pass') {
        const record = history[cursor];
        cursor += 1;
        expect(record.seat).toBe(relativeSeatOf(event.player, viewer));
        expect(record.combo).toBeNull();
        expect(record.remaining).toBe(sizes[event.player]);
        expect(record.leading).toBe(false);
      } else if (event.type === 'trickEnd') {
        tableHasCards = false;
      }
    }
    expect(cursor).toBe(history.length);
  });

  it('已完成名次按相对座位记录；tribute 默认为 null', () => {
    const deal = dealCards('2', mulberry32(9));
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
    });
    while (!round.isFinished) takeAiTurn(round);

    const viewer: EngineSeat = 'south';
    const observation = observeRound(round, viewer);
    expect(observation.tribute).toBeNull();
    expect(observation.finishedOrder).toEqual(
      round.finishedOrder.map((seat) => relativeSeatOf(seat, viewer)),
    );
    // 桌面状态与引擎保持一致（终局时引擎保留最后一手）
    expect(observation.lastPlay === null).toBe(round.lastValidMove === null);
    expect(observation.lastPlaySeat).toBe(
      round.lastValidMove === null || round.lastMoveBy === null
        ? null
        : relativeSeatOf(round.lastMoveBy, viewer),
    );
  });

  it('teamLevels 透传真实双队独立级数（南北 A / 东西 2），并按观察者所在队伍标记 selfTeam', () => {
    const deal = dealCards('A', mulberry32(20261222));
    const round = new GameRound({
      level: 'A',
      roundNumber: 2,
      hands: deal.hands,
      firstLead: deal.markedCardOwner,
      teamLevels: { northSouth: 'A', eastWest: '2' },
    });
    advance(round, 3);

    for (const viewer of ENGINE_SEATS) {
      const observation = observeRound(round, viewer);
      expect(observation.teamLevels).toEqual({
        northSouth: 'A',
        eastWest: '2',
        selfTeam: viewer === 'north' || viewer === 'south' ? 'northSouth' : 'eastWest',
      });
      expect(Object.isFrozen(observation.teamLevels)).toBe(true);
    }
    // 进还贡选牌阶段尚未组成新一局：无双方级数信息 → null（编码器退化为 level）
    expect(observeTributeChoice([], 'A').teamLevels).toBeNull();
  });
});
