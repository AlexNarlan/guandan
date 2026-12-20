/**
 * 相对座位（0=我、1=下家、2=对家、3=上家）与规则引擎绝对方位（north/east/south/west）的映射。
 *
 * 引擎出牌顺序：north → east → south → west → north（north 与 south 同队）。
 * 若观察者（相对 0 号位）坐在 base 位，则相对座位 r 对应引擎座位 base 之后第 r 个座位，
 * 这样相对 2 号位恒为对家。
 */

import type { Seat as EngineSeat } from '../Deck';
import type { Seat } from './types';

/** 引擎出牌顺序（与 Deck.SEATS 一致） */
export const ENGINE_SEAT_ORDER: readonly EngineSeat[] = ['north', 'east', 'south', 'west'];

const SEAT_COUNT = 4;

/** 相对座位的下一家（出牌顺序中的下一位） */
export function nextSeatOf(seat: Seat): Seat {
  return ((seat + 1) % SEAT_COUNT) as Seat;
}

/** 相对座位的对家（队友） */
export function partnerSeatOf(seat: Seat): Seat {
  return ((seat + 2) % SEAT_COUNT) as Seat;
}

/** 相对座位的上家（出牌顺序中的上一位） */
export function previousSeatOf(seat: Seat): Seat {
  return ((seat + 3) % SEAT_COUNT) as Seat;
}

/** 是否为对手座位（下家 1 / 上家 3） */
export function isOpponentSeat(seat: Seat): boolean {
  return seat === 1 || seat === 3;
}

/** 以 base 位的观察者为相对 0 号位，求引擎绝对方位对应的相对座位 */
export function relativeSeatOf(absolute: EngineSeat, base: EngineSeat = 'north'): Seat {
  const diff =
    ENGINE_SEAT_ORDER.indexOf(absolute) - ENGINE_SEAT_ORDER.indexOf(base);
  return (((diff % SEAT_COUNT) + SEAT_COUNT) % SEAT_COUNT) as Seat;
}

/** 相对座位对应的引擎绝对方位（base 为观察者所在的绝对方位） */
export function engineSeatOf(relative: Seat, base: EngineSeat = 'north'): EngineSeat {
  const index = (ENGINE_SEAT_ORDER.indexOf(base) + relative) % SEAT_COUNT;
  return ENGINE_SEAT_ORDER[index];
}

/** 以 base 为观察者时，四个绝对座位各自的相对座位编号 */
export function relativeSeatMap(base: EngineSeat = 'north'): Readonly<Record<EngineSeat, Seat>> {
  const map = {
    north: relativeSeatOf('north', base),
    east: relativeSeatOf('east', base),
    south: relativeSeatOf('south', base),
    west: relativeSeatOf('west', base),
  };
  return Object.freeze(map);
}

/** 以 base 为观察者时，四个相对座位各自的绝对座位 */
export function engineSeatMap(base: EngineSeat = 'north'): Readonly<Record<Seat, EngineSeat>> {
  const map = {
    0: engineSeatOf(0, base),
    1: engineSeatOf(1, base),
    2: engineSeatOf(2, base),
    3: engineSeatOf(3, base),
  };
  return Object.freeze(map);
}
