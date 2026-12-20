/**
 * 轻量局面模拟器（供 M5 残局搜索使用）
 *
 * 设计原则（规格第 6 节 + 隔离铁律）：
 * - 【不重写规则】：合法动作来自引擎 HintEngine（adapter.legalCombos），状态转移直接调用引擎
 *   GameRound.play / pass（牌型校验、大小比较、接风、双下提前结束、结算升级全部由引擎完成）；
 * - 只做一件事：用「当前 Observation + belief.sampleHiddenHands 采样的三家隐藏手牌」
 *   构造一个引擎 GameRound 的“中局状态”（通过注入其内部字段），并提供 snapshot / restore
 *   以支持 alpha-beta 回溯；
 * - 搜索模块只依赖 Observation / Belief / AIConfig，绝不访问对局驱动（harness）里的真实状态。
 */

import { GameRound } from '../GameRound';
import type { RoundEvent, RoundResult } from '../GameRound';
import { teamOf } from '../Deck';
import type { Seat as EngineSeat } from '../Deck';
import type { Card, EvaluatedHand, Level } from '../types';
import { comboFromHand, evaluatedHandOf, legalCombos } from './adapter';
import type { LegalActions } from './adapter';
import { engineSeatOf, relativeSeatOf } from './seats';
import type { HiddenHands } from './belief';
import type { Combo, Observation, Seat } from './types';

/** 引擎 GameRound 的内部可变字段（TS private 仅编译期限制；运行时是普通属性） */
interface MutableRound {
  hands: Record<EngineSeat, Card[]>;
  turn: EngineSeat;
  lastPlay: EvaluatedHand | null;
  lastPlayer: EngineSeat | null;
  passes: number;
  finished: EngineSeat[];
  log: RoundEvent[];
  seq: number;
  roundResult: RoundResult | null;
}

export interface SimulatorSnapshot {
  readonly hands: Readonly<Record<EngineSeat, Card[]>>;
  readonly turn: EngineSeat;
  readonly lastPlay: EvaluatedHand | null;
  readonly lastPlayer: EngineSeat | null;
  readonly passes: number;
  readonly finished: readonly EngineSeat[];
  readonly logLength: number;
  readonly seq: number;
  readonly roundResult: RoundResult | null;
}

/** 当前桌面之后已连续 pass 的次数（由出牌记录推导：末尾连续的 pass 条数；领出时为 0） */
function trailingPasses(observation: Observation): number {
  if (observation.lastPlay === null) return 0;
  let count = 0;
  for (let i = observation.playHistory.length - 1; i >= 0; i -= 1) {
    if (observation.playHistory[i].combo === null) count += 1;
    else break;
  }
  return count;
}

/**
 * 轻量局面模拟器：包装一个处于“当前中局状态”的引擎 GameRound。
 * 座位约定与 Observation 一致：相对座位 0=我、1=下家、2=对家、3=上家；基准位默认 'north'。
 */
export class GameSimulator {
  private readonly round: GameRound;
  private readonly mutable: MutableRound;
  private readonly base: EngineSeat;
  /** 当前所打级牌 */
  readonly level: Level;

  private constructor(round: GameRound, level: Level, base: EngineSeat) {
    this.round = round;
    this.mutable = round as unknown as MutableRound;
    this.base = base;
    this.level = level;
  }

  /** 用 Observation + 采样的隐藏手牌构造中局模拟器（不改动任何传入对象） */
  static fromObservation(
    observation: Observation,
    hiddenHands: HiddenHands,
    base: EngineSeat = 'north',
  ): GameSimulator {
    const handsByAbs: Record<EngineSeat, Card[]> = {
      north: [],
      east: [],
      south: [],
      west: [],
    };
    for (const rel of [0, 1, 2, 3] as const) {
      const abs = engineSeatOf(rel, base);
      const hand: readonly Card[] =
        rel === 0 ? observation.hand : hiddenHands[rel as 1 | 2 | 3];
      handsByAbs[abs] = [...hand];
    }

    const myAbs = engineSeatOf(0, base); // 当前行动者就是我
    const round = new GameRound({
      level: observation.level,
      roundNumber: 1,
      hands: handsByAbs,
      firstLead: myAbs,
    });

    const mutable = round as unknown as MutableRound;
    mutable.turn = myAbs;
    mutable.lastPlay = observation.lastPlay
      ? evaluatedHandOf(observation.lastPlay, observation.level)
      : null;
    mutable.lastPlayer =
      observation.lastPlay !== null && observation.lastPlaySeat !== null
        ? engineSeatOf(observation.lastPlaySeat, base)
        : null;
    mutable.passes = trailingPasses(observation);
    mutable.finished.length = 0;
    for (const rel of observation.finishedOrder) {
      mutable.finished.push(engineSeatOf(rel, base));
    }

    return new GameSimulator(round, observation.level, base);
  }

  /** 是否已终局（引擎结算完成：双下提前结束或三游产生） */
  get isFinished(): boolean {
    return this.round.isFinished;
  }

  /** 当前行动座位（相对） */
  turnSeat(): Seat {
    return relativeSeatOf(this.round.currentTurn, this.base);
  }

  /** 指定相对座位的剩余手牌（只读） */
  handOf(seat: Seat): readonly Card[] {
    return this.round.handOf(engineSeatOf(seat, this.base));
  }

  /** 桌面最大牌（相对座位视角的 Combo）；null 表示轮到领出 */
  lastPlayCombo(): Combo | null {
    const hand = this.round.lastValidMove;
    return hand ? comboFromHand(hand, this.level) : null;
  }

  lastPlayOwner(): Seat | null {
    const by = this.round.lastMoveBy;
    return by === null ? null : relativeSeatOf(by, this.base);
  }

  consecutivePasses(): number {
    return this.round.consecutivePasses;
  }

  /** 当前座位的全部合法动作（引擎 HintEngine；与 adapter.legalActions 等价） */
  legalActions(): LegalActions {
    const seat = this.turnSeat();
    return legalCombos(this.handOf(seat), this.level, this.lastPlayCombo());
  }

  /**
   * 应用一个动作（完全由引擎 GameRound 执行：play 校验牌型 / 大小比较并推进回合，
   * pass 处理连续 pass 计数、墩结束、接风等）。非法动作会抛引擎的 IllegalMoveError。
   */
  apply(action: Combo | 'pass'): void {
    const abs = engineSeatOf(this.turnSeat(), this.base);
    if (action === 'pass') {
      this.round.pass(abs);
      return;
    }
    this.round.play(abs, action.cards);
  }

  /**
   * 终局估值：MAX 方（我 0 + 对家 2）的团队升级数。
   * 我方获胜 → +(升级数 1~3)，我方落败 → −(升级数)。未终局返回 null。
   */
  terminalValue(): number | null {
    const result = this.round.result;
    if (!result) return null;
    const maxTeam = teamOf(this.base); // 相对 0 号位（我）与对家同队
    return result.winningTeam === maxTeam ? result.upgrade : -result.upgrade;
  }

  /** 保存当前状态（供回溯） */
  snapshot(): SimulatorSnapshot {
    const m = this.mutable;
    return {
      hands: {
        north: m.hands.north,
        east: m.hands.east,
        south: m.hands.south,
        west: m.hands.west,
      },
      turn: m.turn,
      lastPlay: m.lastPlay,
      lastPlayer: m.lastPlayer,
      passes: m.passes,
      finished: [...m.finished],
      logLength: m.log.length,
      seq: m.seq,
      roundResult: m.roundResult,
    };
  }

  /** 恢复到 snapshot 保存的状态 */
  restore(snapshot: SimulatorSnapshot): void {
    const m = this.mutable;
    m.hands.north = snapshot.hands.north;
    m.hands.east = snapshot.hands.east;
    m.hands.south = snapshot.hands.south;
    m.hands.west = snapshot.hands.west;
    m.turn = snapshot.turn;
    m.lastPlay = snapshot.lastPlay;
    m.lastPlayer = snapshot.lastPlayer;
    m.passes = snapshot.passes;
    m.finished.length = 0;
    for (const seat of snapshot.finished) m.finished.push(seat);
    m.log.length = snapshot.logLength;
    m.seq = snapshot.seq;
    m.roundResult = snapshot.roundResult;
  }
}
