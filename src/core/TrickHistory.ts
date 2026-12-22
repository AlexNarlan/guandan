/**
 * 上一轮（已结束牌墩）出牌记录
 *
 * 一墩结束、进入新一轮领出时，桌面中央的“当前轮”牌面会被清空，
 * 玩家容易忘记上一轮是谁用什么牌赢走的。
 * 本模块只读取 RoundEvent 事件流（纯函数、无副作用），把【最近一墩已结束】的
 * 出牌 / Pass / 接风信息汇总出来，供桌面同时展示“当前轮 + 上一轮”。
 */

import type { Card, EvaluatedHand } from './types';
import { describeHand } from './GameRound';
import type { RoundEvent } from './GameRound';
import { SEATS } from './Deck';
import type { Seat } from './Deck';

/** 一墩内的一次出牌（座位 + 具体牌面 + 牌型解释） */
export interface TrickPlay {
  readonly seat: Seat;
  readonly cards: readonly Card[];
  readonly hand: EvaluatedHand;
}

/** 一墩（已完成）的完整摘要 */
export interface TrickSummary {
  /** 本墩按时间顺序的所有出牌（不含 Pass） */
  readonly plays: readonly TrickPlay[];
  /** 本墩 Pass 过的座位（按 Pass 时间顺序，去重） */
  readonly passes: readonly Seat[];
  /** 赢下本墩的那手牌（= 本墩最后一次出牌）；理论上本墩有出牌必有值 */
  readonly winningPlay: TrickPlay | null;
  /** 墩结束后接手领出的座位（接风时为其对家） */
  readonly leader: Seat | null;
  /** 是否触发【接风】 */
  readonly jiefeng: boolean;
}

/** 某个座位在本墩的出牌 / 不出（供紧凑行展示） */
export interface TrickSeatEntry {
  readonly seat: Seat;
  /** 该座位在本墩的最后一手牌；没出过牌为 null */
  readonly play: TrickPlay | null;
  /** 该座位本墩 Pass 过（且没有出过牌） */
  readonly passed: boolean;
}

/**
 * 取【最近一墩已结束】的完整出牌摘要：
 * 遇到 trickEnd 时把当前累积的出牌 / Pass 定格为“上一轮”，随后重新累积；
 * 尚未产生 trickEnd（如首墩仍在进行中）时返回 null。
 */
export function lastCompletedTrick(events: readonly RoundEvent[]): TrickSummary | null {
  let plays: TrickPlay[] = [];
  let passes: Seat[] = [];
  let completed: TrickSummary | null = null;

  for (const event of events) {
    switch (event.type) {
      case 'play':
        plays.push({ seat: event.player, cards: event.cards, hand: event.hand });
        break;
      case 'pass':
        if (!passes.includes(event.player)) passes.push(event.player);
        break;
      case 'trickEnd':
        completed = {
          plays,
          passes,
          winningPlay: plays.length > 0 ? plays[plays.length - 1] : null,
          leader: event.leader,
          jiefeng: event.jiefeng,
        };
        plays = [];
        passes = [];
        break;
      default:
        break;
    }
  }

  return completed;
}

/** 按固定座位顺序（北 → 东 → 南 → 西）展开各家的出牌 / 不出记录 */
export function trickSeatEntries(trick: TrickSummary): TrickSeatEntry[] {
  return SEATS.map((seat) => {
    const seatPlays = trick.plays.filter((play) => play.seat === seat);
    const play = seatPlays.length > 0 ? seatPlays[seatPlays.length - 1] : null;
    return {
      seat,
      play,
      passed: play === null && trick.passes.includes(seat),
    };
  });
}

/** 取某一座位在上一轮（已结束牌墩）的记录；无该座位记录时为 null */
export function trickSeatEntryOf(trick: TrickSummary, seat: Seat): TrickSeatEntry | null {
  return trickSeatEntries(trick).find((entry) => entry.seat === seat) ?? null;
}

/**
 * 某一座位在上一轮（已结束牌墩）的动作文本摘要：
 * 牌型描述（如「三带二 带 A」）/「不出」/「未出牌」；无该座位记录时为 null。
 */
export function trickSeatActionText(trick: TrickSummary, seat: Seat): string | null {
  const entry = trickSeatEntryOf(trick, seat);
  if (entry === null) return null;
  if (entry.play) return describeHand(entry.play.hand);
  return entry.passed ? '不出' : '未出牌';
}
