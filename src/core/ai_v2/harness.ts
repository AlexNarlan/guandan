/**
 * 对局测试驱动（harness）
 *
 * 职责：
 * - 调用规则引擎 GameRound 打完完整一局；
 * - 每个回合只把【当前行动座位自己的 Observation】（只含自己手牌与公开信息）交给对应 Agent；
 * - 严格校验 Agent 的动作：不在 legal 里 / 领出时 pass / 引擎判定非法 → 抛 IllegalActionError；
 * - 记录动作数、出牌记录、名次（相对座位）与引擎结算结果；
 * - 设单局动作上限，超过抛 DeadlockError（防死循环）。
 *
 * M0 只覆盖单局（首局发牌 → 明牌持有者领出）。续局进贡 / 还贡（chooseTribute / chooseReturn）留待 M4。
 */

import { CARDS_PER_PLAYER, dealCards } from '../Deck';
import type { Rng, Seat as EngineSeat } from '../Deck';
import type { Card } from '../types';
import { GameRound, IllegalMoveError, determineFirstLead } from '../GameRound';
import type { RoundResult, TeamLevels } from '../GameRound';
import { comboFromHand, legalActions, observeRound } from './adapter';
import { ENGINE_SEAT_ORDER, relativeSeatOf } from './seats';
import type { Agent, Combo, Level, PlayRecord, Seat } from './types';

/** 单局动作上限默认值（规则上远小于此值；用于防死循环） */
export const DEFAULT_MAX_ACTIONS = 2000;

/** Agent 返回了非法动作（不在 legal 里、领出时 pass、或引擎拒绝） */
export class IllegalActionError extends Error {
  readonly seat: Seat;
  readonly reason: string;

  constructor(seat: Seat, reason: string, message: string) {
    super(message);
    this.name = 'IllegalActionError';
    this.seat = seat;
    this.reason = reason;
  }
}

/** 超过动作上限仍未终局（死循环保护） */
export class DeadlockError extends Error {
  readonly actions: number;

  constructor(actions: number, message: string) {
    super(message);
    this.name = 'DeadlockError';
    this.actions = actions;
  }
}

/** 相对座位的名次 */
export interface Ranking {
  readonly first: Seat;
  readonly second: Seat;
  readonly third: Seat | null;
  readonly fourth: Seat | null;
  /** 出完手牌的顺序（相对座位；双下为 2 人） */
  readonly order: readonly Seat[];
  readonly doubleDown: boolean;
  readonly upgrade: 1 | 2 | 3;
}

export interface HarnessResult {
  /** 引擎原始结算结果（绝对方位） */
  readonly result: RoundResult;
  /** 名次（相对座位，base 位为 0 号） */
  readonly ranking: Ranking;
  /** 本局总动作数（出牌 + pass） */
  readonly actions: number;
  /** 本局出牌 / pass 记录（座号以 base 位为 0 号位） */
  readonly playHistory: readonly PlayRecord[];
}

export interface HarnessOptions {
  /** 相对 0 号位所坐的引擎绝对方位（默认 'north'） */
  readonly base?: EngineSeat;
  /** 单局动作上限（默认 DEFAULT_MAX_ACTIONS） */
  readonly maxActions?: number;
}

/** 由引擎结算结果映射出相对座位的名次 */
export function rankingFromResult(result: RoundResult, base: EngineSeat): Ranking {
  return Object.freeze({
    first: relativeSeatOf(result.first, base),
    second: relativeSeatOf(result.second, base),
    third: result.third === null ? null : relativeSeatOf(result.third, base),
    fourth: result.fourth === null ? null : relativeSeatOf(result.fourth, base),
    order: Object.freeze(result.finishingOrder.map((seat) => relativeSeatOf(seat, base))),
    doubleDown: result.isDoubleDown,
    upgrade: result.upgrade,
  });
}

/** 一手牌与候选组合是否打出同一组牌（按牌 id 比较，与顺序无关） */
function sameCards(combo: Combo, cards: readonly Card[]): boolean {
  if (combo.size !== cards.length) return false;
  const ids = new Set(combo.cards.map((card) => card.id));
  if (ids.size !== cards.length) return false;
  return cards.every((card) => ids.has(card.id));
}

/**
 * 出牌记录在 harness 内以“base 位为 0 号位”的座号维护；
 * 交给某个观察者前旋转为“观察者本人为 0 号位”的座号。
 * shift = relativeSeatOf(base, viewer)：base 位在观察者视角下的相对座号。
 */
function toViewerHistory(records: readonly PlayRecord[], shift: Seat): readonly PlayRecord[] {
  if (shift === 0) return records;
  return records.map((record) =>
    Object.freeze({
      seat: ((record.seat + shift) % 4) as Seat,
      combo: record.combo,
      remaining: record.remaining,
      leading: record.leading,
    }),
  );
}

/** 已发好牌的一局配置（绝对方位） */
export interface RoundSetup {
  readonly level: Level;
  readonly roundNumber?: number;
  readonly hands: Readonly<Record<EngineSeat, readonly Card[]>>;
  readonly firstLead: EngineSeat;
  /** 双队独立级数（缺省时两队均按 level 初始化，与 GameRound 默认行为一致） */
  readonly teamLevels?: TeamLevels;
}

function toIllegalActionError(error: unknown, seat: Seat): IllegalActionError {
  if (error instanceof IllegalMoveError) {
    return new IllegalActionError(seat, error.reason, error.message);
  }
  if (error instanceof IllegalActionError) return error;
  return new IllegalActionError(
    seat,
    'engineError',
    error instanceof Error ? error.message : String(error),
  );
}

/**
 * 用四个 Agent 打完一局（Agent 以相对座位为 key：0 坐 base 位，依次 1/2/3）。
 * 任何非法动作都会抛出 IllegalActionError；超过动作上限抛出 DeadlockError。
 */
export function playRound(
  setup: RoundSetup,
  agents: Readonly<Record<Seat, Agent>>,
  options: HarnessOptions = {},
): HarnessResult {
  const base = options.base ?? 'north';
  const maxActions = options.maxActions ?? DEFAULT_MAX_ACTIONS;

  const round = new GameRound({
    level: setup.level,
    roundNumber: setup.roundNumber ?? 1,
    hands: setup.hands,
    firstLead: setup.firstLead,
    teamLevels: setup.teamLevels,
  });

  const playHistory: PlayRecord[] = [];
  let actions = 0;

  while (!round.isFinished) {
    if (actions >= maxActions) {
      throw new DeadlockError(
        actions,
        `对局异常：超过 ${maxActions} 次动作仍未终局（当前轮到 ${round.currentTurn}）`,
      );
    }

    const absSeat = round.currentTurn;
    const relSeat = relativeSeatOf(absSeat, base);
    const agent = agents[relSeat];
    if (!agent) throw new Error(`harness: 缺少相对座位 ${relSeat} 的 Agent`);

    const observation = observeRound(round, absSeat, {
      playHistory: toViewerHistory(playHistory, relativeSeatOf(base, absSeat)),
    });
    const legal = legalActions(observation);

    const action = agent.chooseAction(observation, legal.combos, legal.canPass);
    actions += 1;

    if (action === 'pass') {
      if (!legal.canPass) {
        throw new IllegalActionError(relSeat, 'mustLead', `座位 ${relSeat} 在领出时选择了 pass`);
      }
      try {
        round.pass(absSeat);
      } catch (error) {
        throw toIllegalActionError(error, relSeat);
      }
      playHistory.push(
        Object.freeze({
          seat: relSeat,
          combo: null,
          remaining: round.handSizeOf(absSeat),
          leading: false,
        }),
      );
      continue;
    }

    if (typeof action !== 'object' || action === null || !Array.isArray(action.cards)) {
      throw new IllegalActionError(relSeat, 'malformed', `座位 ${relSeat} 返回了无法识别的动作`);
    }
    const matched = legal.combos.find((combo) => sameCards(combo, action.cards));
    if (!matched) {
      throw new IllegalActionError(
        relSeat,
        'notInLegal',
        `座位 ${relSeat} 出的牌不在 legal 集合中`,
      );
    }

    const leading = round.lastValidMove === null;
    const validation = round.validatePlay(absSeat, matched.cards);
    if (!validation.ok) {
      throw new IllegalActionError(
        relSeat,
        validation.reason,
        `引擎判定非法（${validation.reason}）：${validation.message}`,
      );
    }
    let playedHand;
    try {
      playedHand = round.play(absSeat, matched.cards);
    } catch (error) {
      throw toIllegalActionError(error, relSeat);
    }
    playHistory.push(
      Object.freeze({
        seat: relSeat,
        combo: comboFromHand(playedHand, round.level),
        remaining: round.handSizeOf(absSeat),
        leading,
      }),
    );
  }

  const result = round.result;
  if (!result) throw new Error('对局异常：循环结束时引擎未给出结算结果');

  return Object.freeze({
    result,
    ranking: rankingFromResult(result, base),
    actions,
    playHistory: Object.freeze([...playHistory]),
  });
}

export interface DealtRoundOptions extends HarnessOptions {
  /** 相对座位 → Agent */
  readonly agents: Readonly<Record<Seat, Agent>>;
  readonly level: Level;
  /** 发牌随机源（默认 Math.random） */
  readonly rng?: Rng;
  readonly roundNumber?: number;
  /** 双队独立级数（缺省时两队均按 level 初始化） */
  readonly teamLevels?: TeamLevels;
}

/**
 * 发一副新牌并打完一局：发牌（每人 27 张）→ 首局明牌持有者领出 → 终局。
 */
export function playDealtRound(options: DealtRoundOptions): HarnessResult {
  const rng = options.rng ?? Math.random;
  const deal = dealCards(options.level, rng);
  const roundNumber = options.roundNumber ?? 1;
  const firstLead = determineFirstLead({
    roundNumber,
    level: options.level,
    markedCardOwner: deal.markedCardOwner,
  });
  const seats: readonly EngineSeat[] = ENGINE_SEAT_ORDER;
  for (const seat of seats) {
    if (deal.hands[seat].length !== CARDS_PER_PLAYER) {
      throw new Error(`发牌异常：${seat} 起手 ${deal.hands[seat].length} 张`);
    }
  }
  return playRound(
    {
      level: options.level,
      roundNumber,
      hands: deal.hands,
      firstLead,
      teamLevels: options.teamLevels,
    },
    options.agents,
    { base: options.base, maxActions: options.maxActions },
  );
}
