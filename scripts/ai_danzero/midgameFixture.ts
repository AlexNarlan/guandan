/**
 * 固定复杂中局样本（多核加速比压测共用；绝不依赖随机时间 / 环境）。
 *
 * 目标：构造一个**真实合法**的中局局面 —— 打 A（level = 'A'）、四家各 15 张手牌、
 * 轮到相对 0 号位（north，观察者本人）领出（lastPlay = null，候选分支最多，搜索最"复杂"）。
 *
 * 构造方式（确定性，逐手由规则引擎校验）：
 * - 用 dealCards + mulberry32 发一副 27×4 的牌；
 * - 连打 12 墩「四家各出 1 张单牌」：领出者出最小单牌，其余三家依次出「能压过桌面的最小单牌」；
 *   一墩四人出完后，其余三家依次 PASS 结束本墩，出牌权回到本墩最后出牌者；
 * - 每墩领出者按 -1 座位轮转（north→west→south→east），12 墩后领出权正好回到 north；
 * - 每家正好打出 12 张 → 各剩 15 张；共 84 条出牌记录（48 手牌 + 36 次 PASS）。
 * 若某副牌在 12 墩内出现「无单牌可压」则换下一个种子重试（保证最终样本一定满足 15/15/15/15）。
 */

import { dealCards, mulberry32 } from '../../src/core/Deck';
import type { EngineSeat } from '../../src/core/Deck';
import { GameRound } from '../../src/core/GameRound';
import { comboFromHand, legalCombos, observeRound } from '../../src/core/ai_v2/adapter';
import type { Observation } from '../../src/core/ai_v2/types';
import type { Level } from '../../src/core/types';

/** 中局样本取用的级牌（打 A） */
export const MIDGAME_LEVEL: Level = 'A';
/** 中局样本每家手牌数 */
export const MIDGAME_CARDS_PER_SEAT = 15;
/** 构造中局所需的墩数：27 − 12 = 15（每墩每家出 1 张） */
export const MIDGAME_TRICKS = 12;
/** 种子搜索上限（正常 1~3 个种子即可命中） */
const MAX_SEED_ATTEMPTS = 200;

export interface MidgameFixture {
  /** 以 north（相对 0 号位）为观察者的只读观测 */
  readonly observation: Observation;
  readonly level: Level;
  readonly handCounts: readonly [number, number, number, number];
  /** 出牌记录条数（含 PASS） */
  readonly recordCount: number;
  /** 实际命中的发牌种子 */
  readonly seed: number;
}

const SEAT_ORDER: readonly EngineSeat[] = ['north', 'east', 'south', 'west'];

function tryBuildFixture(level: Level, seed: number): MidgameFixture | null {
  const deal = dealCards(level, mulberry32(seed));
  const round = new GameRound({
    level,
    roundNumber: 1,
    hands: deal.hands,
    firstLead: 'north',
  });
  try {
    for (let trick = 0; trick < MIDGAME_TRICKS; trick += 1) {
      for (let step = 0; step < SEAT_ORDER.length; step += 1) {
        const seat = round.currentTurn;
        const last = round.lastValidMove;
        const previous = last ? comboFromHand(last, level) : null;
        const legal = legalCombos(round.handOf(seat), level, previous);
        const single = legal.combos.find((combo) => combo.type === 'single');
        if (!single) return null; // 该副牌无法按「单牌递增」脚本打完 12 墩 → 换种子
        round.play(seat, single.cards);
      }
      // 其余三家依次 PASS：本墩结束，领出权回到本墩第 4 位出牌者
      while (round.lastValidMove !== null) round.pass(round.currentTurn);
    }
  } catch {
    return null;
  }
  for (const seat of SEAT_ORDER) {
    if (round.handSizeOf(seat) !== MIDGAME_CARDS_PER_SEAT) return null;
  }
  if (round.currentTurn !== 'north' || round.lastValidMove !== null) return null;
  const observation = observeRound(round, 'north');
  const handCounts: [number, number, number, number] = [
    observation.handCounts[0],
    observation.handCounts[1],
    observation.handCounts[2],
    observation.handCounts[3],
  ];
  return {
    observation,
    level,
    handCounts,
    recordCount: observation.playHistory.length,
    seed,
  };
}

/**
 * 生成固定中局样本（默认打 A、四家 15 张、0 号位领出）。
 * 同 (level, seedBase) 恒返回同一局面；seedBase 起逐个尝试直到命中。
 */
export function buildMidgameFixture(
  level: Level = MIDGAME_LEVEL,
  seedBase = 20261223,
): MidgameFixture {
  for (let offset = 0; offset < MAX_SEED_ATTEMPTS; offset += 1) {
    const fixture = tryBuildFixture(level, seedBase + offset);
    if (fixture !== null) return fixture;
  }
  throw new Error(
    `buildMidgameFixture: 在 ${MAX_SEED_ATTEMPTS} 个种子内未能构造 ${level} 级 15/15/15/15 中局样本`,
  );
}
