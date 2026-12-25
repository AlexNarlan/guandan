/**
 * 掼蛋单局回合流转状态机
 *
 * 负责：
 * - 出牌 / 跟牌 / Pass 校验（复用 CardEvaluator 的牌型识别与大小比较）
 * - 牌墩（Trick）流转：桌面最大牌型（Last Valid Move）、连续 Pass 计数、墩结束后的领出权
 * - 掼蛋特色“接风”：出完手牌的玩家，若其余在场玩家全部 Pass，出牌权交给其【对家】
 * - 名次记录（头游 / 二游 / 三游 / 末游）与提前终止：
 *     1. 二游产生时若与头游同队（双下）→ 立即结束，胜方升 3 级，败方两人并列末游、待进双贡；
 *     2. 否则继续到三游产生 → 剩余玩家自动为末游，随即结束（一三名升 2 级、一四名升 1 级）
 * - 升级数与下一局级数计算
 * - 续局第一手领出人判定（明牌 / 抗贡 / 单贡 / 双贡）与贡牌选择
 */

import { BOMB_TIER, NORMAL_RANKS } from './types';
import type { Card, EvaluatedHand, Level, PatternKind, Rank } from './types';
import {
  canBeat,
  effectiveRankValue,
  evaluate,
  evaluateAll,
  evaluateAs,
  isWildCard,
  selectPlayInterpretation,
} from './CardEvaluator';
import {
  SEATS,
  formatCards,
  nextSeat,
  partnerOf,
  seatLabel,
  sortHand,
  teamLabel,
  teamOf,
} from './Deck';
import type { Seat, Team } from './Deck';

// ---------------------------------------------------------------------------
// 非法操作与校验结果
// ---------------------------------------------------------------------------

export type IllegalMoveReason =
  | 'roundFinished'
  | 'notYourTurn'
  | 'playerFinished'
  | 'emptyPlay'
  | 'cardsNotInHand'
  | 'invalidPattern'
  | 'cannotBeat'
  | 'mustLead';

export class IllegalMoveError extends Error {
  readonly reason: IllegalMoveReason;

  constructor(reason: IllegalMoveReason, message: string) {
    super(message);
    this.name = 'IllegalMoveError';
    this.reason = reason;
  }
}

export interface PlayOptions {
  /**
   * 指定这手牌的牌型解释；缺省时统一按“向上取最大”规则选择最强 / 最大有效点数解释。
   * 禁止把构成炸弹 / 同花顺的牌组强制降级为普通非炸弹牌型。
   */
  readonly kind?: PatternKind;
}

export type PlayValidation =
  | { readonly ok: true; readonly hand: EvaluatedHand }
  | { readonly ok: false; readonly reason: IllegalMoveReason; readonly message: string };

type TurnError = { readonly ok: false; readonly reason: IllegalMoveReason; readonly message: string };

// ---------------------------------------------------------------------------
// 结算与事件
// ---------------------------------------------------------------------------

export type TributeMode = 'single' | 'double';

export interface RoundResult {
  readonly roundNumber: number;
  /** 本局所打的级数 */
  readonly levelPlayed: Level;
  /** 头游（第 1 名） */
  readonly first: Seat;
  /** 二游（第 2 名） */
  readonly second: Seat;
  /** 三游（第 3 名）；双下提前结束时为 null */
  readonly third: Seat | null;
  /** 末游（第 4 名）；双下提前结束时为 null（败方两人并列末游，见 lastPlace） */
  readonly fourth: Seat | null;
  /** 末游名单：双下时为败方两人，否则为最后一名一人 */
  readonly lastPlace: readonly Seat[];
  /** 实际出完手牌的顺序（双下 2 人，其余 3 人） */
  readonly finishingOrder: readonly Seat[];
  readonly winningTeam: Team;
  /** 胜方升级数：双下 3 级、一三名 2 级、一四名 1 级 */
  readonly upgrade: 1 | 2 | 3;
  /** 是否双下（头游二游同队提前结束） */
  readonly isDoubleDown: boolean;
  /** 胜方在本局开始前所处的级数（用于展示「升 X 级：A → B」） */
  readonly winnerLevelBefore: Level;
  /** 胜方下一局要打的级数（= 胜方升级后的级数，也是下一局全桌主牌） */
  readonly nextLevel: Level;
  /** 结算后双方各自的级数（胜方已升级，败方保持不变） */
  readonly teamLevelsAfter: TeamLevels;
  /** 是否已打过 A */
  readonly passedA: boolean;
  /** 下一局进贡模式：双下 → 双贡；否则 → 单贡 */
  readonly tributeModeForNextRound: TributeMode;
}

export type RoundEvent =
  | {
      readonly type: 'play';
      readonly seq: number;
      readonly player: Seat;
      readonly cards: readonly Card[];
      readonly hand: EvaluatedHand;
      readonly remaining: number;
      /** 是否为本墩领出 */
      readonly leading: boolean;
    }
  | { readonly type: 'pass'; readonly seq: number; readonly player: Seat }
  | {
      readonly type: 'trickEnd';
      readonly seq: number;
      /** 本墩最后出牌并赢下该墩的玩家 */
      readonly winner: Seat;
      /** 下一墩的领出者 */
      readonly leader: Seat;
      /** 是否触发接风 */
      readonly jiefeng: boolean;
    }
  | { readonly type: 'finish'; readonly seq: number; readonly player: Seat; readonly position: number }
  | { readonly type: 'roundEnd'; readonly seq: number; readonly result: RoundResult };

/** 级数推进：2 → 3 → … → K → A；超过 A 记为打过 A */
export interface LevelAdvance {
  readonly level: Level;
  readonly passedA: boolean;
}

/**
 * 级数推进：
 * - 只有本局本身就是打 A（level === 'A'）并**搭档非末游**（升级数 ≥ 2：一三名/双下）才算真正过 A；
 *   打 A 时一四名（+1，搭档末游）**不能过 A**，停留在 A；
 * - 在 K 或更低级数升级抵达 / 跨过 A，均停在 'A' 且 marked passedA = false，
 *   必须实打一局打 A 并达成「搭档非末游」才能过 A。
 */
export function advanceLevel(level: Level, upgrade: number): LevelAdvance {
  if (level === 'A') return { level: 'A', passedA: upgrade >= 2 };
  const currentIndex = NORMAL_RANKS.indexOf(level);
  const targetIndex = currentIndex + upgrade;
  if (targetIndex >= NORMAL_RANKS.length) return { level: 'A', passedA: false };
  return { level: NORMAL_RANKS[targetIndex], passedA: false };
}

// ---------------------------------------------------------------------------
// 双队独立级数制
// ---------------------------------------------------------------------------

/** 双队独立级数：南北队与东西队各自独立维护当前所打的级数（初始均为 2） */
export interface TeamLevels {
  readonly northSouth: Level;
  readonly eastWest: Level;
}

/** 首局时两队的初始级数 */
export const INITIAL_TEAM_LEVELS: TeamLevels = { northSouth: '2', eastWest: '2' };

/** 读取某支队伍当前的级数 */
export function levelOfTeam(teamLevels: TeamLevels, team: Team): Level {
  return team === 'northSouth' ? teamLevels.northSouth : teamLevels.eastWest;
}

/** 记分状态：两队各自的级数 + 本局实际所打的级牌（由上一局胜方决定） */
export interface MatchLevels extends TeamLevels {
  readonly activeLevel: Level;
}

/** 新开一场比赛时的初始级数状态（两队均打 2，本局打 2） */
export function createMatchLevels(): MatchLevels {
  return { ...INITIAL_TEAM_LEVELS, activeLevel: '2' };
}

export interface TeamLevelAdvance {
  /** 升级后双方的级数（只有胜方推进，败方不变） */
  readonly teamLevels: TeamLevels;
  /** 下一局全桌主牌级牌（= 胜方升级后的级数） */
  readonly activeLevel: Level;
  readonly passedA: boolean;
}

/**
 * 双队独立级数制下的升级：
 * - 只推进【胜方自己】的级数（升 upgrade 级），败方级数保持不变；
 * - 例如南北打 3、东西打 2，本局东西双下升 3 级 → 东西 2→5，南北仍为 3；
 *   下一局全桌主牌（activeLevel）切换为胜方东西队的 5。
 */
export function advanceTeamLevels(
  teamLevels: TeamLevels,
  winningTeam: Team,
  upgrade: number,
  playedLevel?: Level,
): TeamLevelAdvance {
  const before = levelOfTeam(teamLevels, winningTeam);
  const advanced = advanceLevel(before, upgrade);
  const next: TeamLevels =
    winningTeam === 'northSouth'
      ? { ...teamLevels, northSouth: advanced.level }
      : { ...teamLevels, eastWest: advanced.level };
  // 过 A 三个条件缺一不可（修正双队独立级数下的判定）：
  //   1) 本局实际所打级数就是 A（打的是 A 局）；
  //   2) 胜方**自己**的级数就是 A（打对手的 A 局获胜不算自己过 A —— 原先只看 playedLevel 会误判）；
  //   3) 搭档非末游（升级数 ≥ 2；打 A 时一四名 +1 不能过 A）。
  const passedA =
    playedLevel !== undefined
      ? playedLevel === 'A' && before === 'A' && upgrade >= 2
      : advanced.passedA;
  return { teamLevels: next, activeLevel: advanced.level, passedA };
}

/** 按本局结算结果推进双方级数（纯函数，便于 UI 状态与测试复用） */
export function applyRoundResultToLevels(
  teamLevels: TeamLevels,
  result: Pick<RoundResult, 'winningTeam' | 'upgrade'>,
): TeamLevelAdvance {
  return advanceTeamLevels(teamLevels, result.winningTeam, result.upgrade);
}

/** 顶部状态栏展示文本，如「南北: 打3 | 东西: 打5 · 本局打 5」 */
export function formatLevelStatus(teamLevels: TeamLevels, activeLevel: Level): string {
  return `南北: 打${teamLevels.northSouth} | 东西: 打${teamLevels.eastWest} · 本局打 ${activeLevel}`;
}

// ---------------------------------------------------------------------------
// 单局状态机
// ---------------------------------------------------------------------------

export interface GameRoundInit {
  /** 本局所打的级数 */
  readonly level: Level;
  /** 局数（默认 1） */
  readonly roundNumber?: number;
  /** 四个方位的初始手牌 */
  readonly hands: Record<Seat, readonly Card[]>;
  /** 第一手领出者 */
  readonly firstLead: Seat;
  /** 南北队 / 东西队各自当前级数；缺省时两队均按本局 level 初始化 */
  readonly teamLevels?: TeamLevels;
}

export class GameRound {
  readonly level: Level;
  readonly roundNumber: number;
  /** 两队各自的当前级数（用于双队独立级数制升级计算） */
  readonly teamLevels: TeamLevels;

  private readonly hands: Record<Seat, Card[]>;
  private turn: Seat;
  private lastPlay: EvaluatedHand | null = null;
  private lastPlayer: Seat | null = null;
  private passes = 0;
  private readonly finished: Seat[] = [];
  private roundResult: RoundResult | null = null;
  private readonly log: RoundEvent[] = [];
  private seq = 0;

  constructor(init: GameRoundInit) {
    this.level = init.level;
    this.roundNumber = init.roundNumber ?? 1;
    this.teamLevels = init.teamLevels ?? { northSouth: this.level, eastWest: this.level };

    const seenIds = new Set<string>();
    this.hands = { north: [], south: [], east: [], west: [] };
    for (const seat of SEATS) {
      const cards = init.hands[seat];
      if (!cards) throw new Error(`初始化失败：${seat} 缺少手牌`);
      for (const card of cards) {
        if (seenIds.has(card.id)) throw new Error(`初始化失败：牌 ${card.id} 重复出现`);
        seenIds.add(card.id);
      }
      this.hands[seat] = sortHand(cards, this.level);
    }
    this.turn = init.firstLead;
  }

  // ---- 只读状态 ----

  /** 当前该谁出牌 */
  get currentTurn(): Seat {
    return this.turn;
  }

  /** 当前桌面最大牌型（Last Valid Move）；null 表示轮到领出 */
  get lastValidMove(): EvaluatedHand | null {
    return this.lastPlay;
  }

  /** 桌面最大牌型的出牌者 */
  get lastMoveBy(): Seat | null {
    return this.lastPlayer;
  }

  /** 自桌面最大牌型之后的连续 Pass 次数 */
  get consecutivePasses(): number {
    return this.passes;
  }

  /** 已出完手牌的玩家（按名次先后） */
  get finishedOrder(): readonly Seat[] {
    return this.finished;
  }

  /** 仍在场（未出完手牌）的座位 */
  get activeSeats(): Seat[] {
    return SEATS.filter((seat) => !this.finished.includes(seat));
  }

  get isFinished(): boolean {
    return this.roundResult !== null;
  }

  /** 结算结果；未结束时为 null */
  get result(): RoundResult | null {
    return this.roundResult;
  }

  /** 局内事件日志 */
  get events(): readonly RoundEvent[] {
    return this.log;
  }

  /** 指定座位的剩余手牌（只读，请勿修改） */
  handOf(seat: Seat): readonly Card[] {
    return this.hands[seat];
  }

  handSizeOf(seat: Seat): number {
    return this.hands[seat].length;
  }

  /**
   * 克隆当前未结束对局的完整逻辑状态，用于分叉反事实评估（如改判裁判）。
   * 不复制历史事件日志；克隆体继续出牌/Pass 与后续结算结果与原局独立且等价。
   */
  clone(): GameRound {
    if (this.roundResult !== null) throw new Error('clone: 对局已结束，无法克隆');
    const copy = new GameRound({
      level: this.level,
      roundNumber: this.roundNumber,
      hands: this.hands,
      firstLead: this.turn,
      teamLevels: this.teamLevels,
    });
    copy.turn = this.turn;
    copy.lastPlay = this.lastPlay;
    copy.lastPlayer = this.lastPlayer;
    copy.passes = this.passes;
    copy.finished.push(...this.finished);
    return copy;
  }

  // ---- 出牌校验 ----

  private static pickFromHand(hand: readonly Card[], cards: readonly Card[]): Card[] | null {
    const owned = new Map(hand.map((card) => [card.id, card]));
    const used = new Set<string>();
    const picked: Card[] = [];
    for (const card of cards) {
      if (used.has(card.id)) return null;
      const actual = owned.get(card.id);
      if (!actual) return null;
      used.add(card.id);
      picked.push(actual);
    }
    return picked;
  }

  private checkTurn(seat: Seat): TurnError | null {
    if (this.roundResult) {
      return { ok: false, reason: 'roundFinished', message: '本局已结束，不能再操作' };
    }
    if (this.finished.includes(seat)) {
      return { ok: false, reason: 'playerFinished', message: `${seatLabel(seat)} 已出完手牌` };
    }
    if (seat !== this.turn) {
      return {
        ok: false,
        reason: 'notYourTurn',
        message: `还没轮到${seatLabel(seat)}出牌（当前应由${seatLabel(this.turn)}出牌）`,
      };
    }
    return null;
  }

  private resolvePlay(
    seat: Seat,
    cards: readonly Card[],
    options?: PlayOptions,
  ): PlayValidation {
    const turnError = this.checkTurn(seat);
    if (turnError) return turnError;
    if (cards.length === 0) return { ok: false, reason: 'emptyPlay', message: '至少要出一张牌' };

    const picked = GameRound.pickFromHand(this.hands[seat], cards);
    if (!picked) return { ok: false, reason: 'cardsNotInHand', message: '出牌包含不在手牌中的牌' };

    const lastPlay = this.lastPlay;

    if (options?.kind) {
      const forced = evaluateAs(picked, this.level, options.kind);
      if (!forced) {
        const strongest = evaluate(picked, this.level);
        if (strongest && strongest.bombTier > BOMB_TIER.NONE) {
          return {
            ok: false,
            reason: 'invalidPattern',
            message: '这组牌构成炸弹 / 同花顺，不能降级为普通牌型',
          };
        }
        return { ok: false, reason: 'invalidPattern', message: `这手牌不能解释为 ${options.kind}` };
      }
      if (lastPlay && !canBeat(forced, lastPlay)) {
        return { ok: false, reason: 'cannotBeat', message: '这手牌大不过桌面上的牌' };
      }
      return { ok: true, hand: forced };
    }

    // 无论领出还是跟牌：一律向上取最大解释；构成炸弹 / 同花顺时禁止降级为普通牌型
    const resolved = selectPlayInterpretation(picked, this.level, lastPlay);
    if (!resolved) {
      const interpretations = evaluateAll(picked, this.level);
      if (interpretations.length === 0) {
        return { ok: false, reason: 'invalidPattern', message: '这手牌不属于任何合法牌型' };
      }
      return { ok: false, reason: 'cannotBeat', message: '这手牌大不过桌面上的牌' };
    }
    return { ok: true, hand: resolved };
  }

  /** 校验出牌是否合法（不修改状态） */
  validatePlay(seat: Seat, cards: readonly Card[], options?: PlayOptions): PlayValidation {
    return this.resolvePlay(seat, cards, options);
  }

  // ---- 动作 ----

  /**
   * 出牌（领出或跟牌）。非法时抛出 IllegalMoveError。
   * 返回本手牌实际采用的牌型解释。
   */
  play(seat: Seat, cards: readonly Card[], options?: PlayOptions): EvaluatedHand {
    const validation = this.resolvePlay(seat, cards, options);
    if (!validation.ok) throw new IllegalMoveError(validation.reason, validation.message);

    const hand = validation.hand;
    const picked = GameRound.pickFromHand(this.hands[seat], cards);
    if (!picked) throw new IllegalMoveError('cardsNotInHand', '出牌包含不在手牌中的牌');

    const playedIds = new Set(picked.map((card) => card.id));
    this.hands[seat] = this.hands[seat].filter((card) => !playedIds.has(card.id));

    const leading = this.lastPlay === null;
    this.lastPlay = hand;
    this.lastPlayer = seat;
    this.passes = 0;
    this.emit({
      type: 'play',
      seq: this.nextSeq(),
      player: seat,
      cards: picked,
      hand,
      remaining: this.hands[seat].length,
      leading,
    });

    if (this.hands[seat].length === 0) {
      this.finished.push(seat);
      this.emit({
        type: 'finish',
        seq: this.nextSeq(),
        player: seat,
        position: this.finished.length,
      });
      this.checkRoundEnd();
      if (this.roundResult) return hand;
    }

    this.turn = this.nextActiveSeat(seat);
    return hand;
  }

  /**
   * 过牌（Pass）。只能在跟牌时使用：领出（桌面无牌）时不能 Pass。
   * 若所有在场玩家都 Pass，则本墩结束：出牌权回到最后出牌者；
   * 若最后出牌者已出完手牌，则触发【接风】，出牌权交给其【对家】。
   */
  pass(seat: Seat): void {
    const turnError = this.checkTurn(seat);
    if (turnError) throw new IllegalMoveError(turnError.reason, turnError.message);
    if (this.lastPlay === null) {
      throw new IllegalMoveError('mustLead', '领出时不能 Pass，必须出牌');
    }

    this.passes += 1;
    this.emit({ type: 'pass', seq: this.nextSeq(), player: seat });

    const activeCount = SEATS.length - this.finished.length;
    const trickWinner = this.lastPlayer;
    if (trickWinner === null) throw new Error('状态异常：有桌面牌但没有出牌者');
    const winnerFinished = this.finished.includes(trickWinner);
    // 最后出牌者若已走完，需全部在场玩家都 Pass；否则除出牌者外的在场玩家全部 Pass
    const passesNeeded = winnerFinished ? activeCount : activeCount - 1;

    if (this.passes >= passesNeeded) {
      let leader: Seat;
      let jiefeng = false;
      if (winnerFinished) {
        // 接风：出完牌者的对家接手领出
        const partner = partnerOf(trickWinner);
        if (!this.finished.includes(partner)) {
          leader = partner;
          jiefeng = true;
        } else {
          // 理论上不会发生（同队两人都出完时本局已结束），兜底顺延到下一个在场玩家
          leader = this.nextActiveSeat(trickWinner);
        }
      } else {
        leader = trickWinner;
      }

      this.lastPlay = null;
      this.lastPlayer = null;
      this.passes = 0;
      this.turn = leader;
      this.emit({
        type: 'trickEnd',
        seq: this.nextSeq(),
        winner: trickWinner,
        leader,
        jiefeng,
      });
    } else {
      this.turn = this.nextActiveSeat(seat);
    }
  }

  // ---- 内部流转 ----

  private nextActiveSeat(from: Seat): Seat {
    let seat = nextSeat(from);
    while (this.finished.includes(seat)) seat = nextSeat(seat);
    return seat;
  }

  private nextSeq(): number {
    this.seq += 1;
    return this.seq;
  }

  private emit(event: RoundEvent): void {
    this.log.push(event);
  }

  private checkRoundEnd(): void {
    if (this.roundResult) return;
    if (this.finished.length === 2) {
      const [first, second] = this.finished;
      // 双下：头游与二游同队 → 立即结束，无需决出三、四名
      if (teamOf(first) === teamOf(second)) this.finishRound();
      return;
    }
    // 三游产生 → 剩余玩家自动为末游，立即结束
    if (this.finished.length >= 3) this.finishRound();
  }

  private finishRound(): void {
    const order = [...this.finished];
    const first = order[0];
    const second = order[1];
    const winningTeam = teamOf(first);

    let third: Seat | null = null;
    let fourth: Seat | null = null;
    let lastPlace: Seat[];
    let upgrade: 1 | 2 | 3;
    let isDoubleDown = false;

    if (order.length === 2) {
      // 双下：败方两人并列末游，胜方升 3 级
      isDoubleDown = true;
      upgrade = 3;
      lastPlace = SEATS.filter((seat) => teamOf(seat) !== winningTeam);
    } else {
      third = order[2];
      fourth = SEATS.find((seat) => !order.includes(seat)) ?? null;
      if (!third || !fourth) throw new Error('状态异常：三游结算缺少座位');
      // 一三名（头游与三游同队）升 2 级；一四名（头游与末游同队）升 1 级
      upgrade = teamOf(third) === winningTeam ? 2 : 1;
      lastPlace = [fourth];
    }

    // 双队独立级数制：只按【胜方自己】的级数推进，败方级数保持不变
    const winnerLevelBefore = levelOfTeam(this.teamLevels, winningTeam);
    const teamAdvance = advanceTeamLevels(this.teamLevels, winningTeam, upgrade, this.level);
    const result: RoundResult = {
      roundNumber: this.roundNumber,
      levelPlayed: this.level,
      first,
      second,
      third,
      fourth,
      lastPlace,
      finishingOrder: order,
      winningTeam,
      upgrade,
      isDoubleDown,
      winnerLevelBefore,
      nextLevel: teamAdvance.activeLevel,
      teamLevelsAfter: teamAdvance.teamLevels,
      passedA: teamAdvance.passedA,
      tributeModeForNextRound: isDoubleDown ? 'double' : 'single',
    };
    this.roundResult = result;
    this.emit({ type: 'roundEnd', seq: this.nextSeq(), result });
  }
}

// ---------------------------------------------------------------------------
// 续局：进贡与首轮领出人判定
// ---------------------------------------------------------------------------

export interface TributeOffering {
  /** 进贡者（上一局末游 / 双贡时为败方两人） */
  readonly from: Seat;
  /** 进贡的牌（除红桃级牌外手中最大的牌） */
  readonly card: Card;
}

export interface TributeInfo {
  /** 是否抗贡（如进贡方持有两张大王）；抗贡时上一局头游先出 */
  readonly resisted: boolean;
  readonly mode: TributeMode;
  /** 单贡 1 条、双贡 2 条进贡记录 */
  readonly offerings: readonly TributeOffering[];
}

/**
 * 选出进贡的牌：红桃级牌（逢人配）不能进贡，取其余牌中牌面最大的一张。
 * 手牌全部是逢人配时返回 null（实际牌局不会出现）。
 */
export function selectTributeCard(hand: readonly Card[], level: Level): Card | null {
  let best: Card | null = null;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (const card of hand) {
    if (isWildCard(card, level)) continue;
    const value = effectiveRankValue(card.rank, level);
    if (value > bestValue) {
      best = card;
      bestValue = value;
    }
  }
  return best;
}

export interface FirstLeadInput {
  /** 局数：1 为首局 */
  readonly roundNumber: number;
  /** 本局所打级数（用于比较进贡牌面大小） */
  readonly level: Level;
  /** 首局明牌持有者（首局必填） */
  readonly markedCardOwner?: Seat;
  /** 上一局结算结果（续局必填） */
  readonly previousResult?: RoundResult;
  /** 续局进贡信息；缺省视为无进贡（等价于抗贡，头游先出） */
  readonly tribute?: TributeInfo;
}

/**
 * 确定本局第一手领出人：
 * - 首局：持有“明牌”的玩家先出；
 * - 续局：
 *   · 抗贡 / 无进贡：上一局头游先出；
 *   · 单贡：进贡者（上一局末游）先出；
 *   · 双贡：进贡牌牌面大者先出；两张进贡牌点数相同则上一局头游的下家先出。
 */
export function determineFirstLead(input: FirstLeadInput): Seat {
  const { roundNumber, level, markedCardOwner, previousResult, tribute } = input;

  if (roundNumber <= 1 || !previousResult) {
    if (!markedCardOwner) throw new Error('首局必须提供明牌持有者（markedCardOwner）');
    return markedCardOwner;
  }

  if (!tribute || tribute.resisted) return previousResult.first;

  const offerings = tribute.offerings;
  const lastPlace = previousResult.lastPlace;

  if (tribute.mode === 'single') {
    if (offerings.length !== 1) throw new Error('单贡必须且只能有一条进贡记录');
    const giver = offerings[0].from;
    if (!lastPlace.includes(giver)) throw new Error('单贡的进贡者必须是上一局末游');
    return giver;
  }

  // 双贡
  if (offerings.length !== 2) throw new Error('双贡必须有两条进贡记录');
  for (const offering of offerings) {
    if (!lastPlace.includes(offering.from)) {
      throw new Error('双贡的进贡者必须是上一局的两位败方玩家');
    }
  }
  if (offerings[0].from === offerings[1].from) throw new Error('双贡的进贡者不能是同一人');

  const firstValue = effectiveRankValue(offerings[0].card.rank, level);
  const secondValue = effectiveRankValue(offerings[1].card.rank, level);
  if (firstValue > secondValue) return offerings[0].from;
  if (secondValue > firstValue) return offerings[1].from;
  // 点数相同：上一局头游的下家先出
  return nextSeat(previousResult.first);
}

// ---------------------------------------------------------------------------
// 事件日志格式化
// ---------------------------------------------------------------------------

const POSITION_LABELS: Record<number, string> = { 1: '头游', 2: '二游', 3: '三游', 4: '末游' };

function rankLabel(rank: Rank): string {
  if (rank === 'smallJoker') return '小王';
  if (rank === 'bigJoker') return '大王';
  return rank;
}

/** 生成牌型的可读描述，如“单张 7”“三带二 带 7”“5 张炸 9” */
export function describeHand(hand: EvaluatedHand): string {
  const main = rankLabel(hand.mainRank);
  switch (hand.kind) {
    case 'single':
      return `单张 ${main}`;
    case 'pair':
      return `对子 ${main}`;
    case 'triple':
      return `三张 ${main}`;
    case 'fullHouse':
      return `三带二 带 ${main}`;
    case 'straight':
      return `顺子 顶 ${main}`;
    case 'consecutivePairs':
      return `连对 顶 ${main}`;
    case 'steelPlate':
      return `钢板 顶 ${main}`;
    case 'bomb':
      return `${hand.length} 张炸 ${main}`;
    case 'straightFlush':
      return `同花顺 顶 ${main}`;
    case 'jokerBomb':
      return '天王炸';
  }
}

/** 将局内事件格式化为一行可读日志 */
export function formatRoundEvent(event: RoundEvent): string {
  switch (event.type) {
    case 'play':
      return `#${event.seq} ${seatLabel(event.player)} ${event.leading ? '领出' : '压牌'} ${describeHand(event.hand)} [${formatCards(event.cards)}]（余 ${event.remaining} 张）`;
    case 'pass':
      return `#${event.seq} ${seatLabel(event.player)} Pass`;
    case 'trickEnd':
      return event.jiefeng
        ? `#${event.seq} —— ${seatLabel(event.winner)} 已出完，其余人全 Pass，由对家 ${seatLabel(event.leader)} 接风领出 ——`
        : `#${event.seq} —— 其余人全 Pass，${seatLabel(event.leader)} 继续领出 ——`;
    case 'finish':
      return `#${event.seq} ★ ${seatLabel(event.player)} 出完手牌，成为${POSITION_LABELS[event.position] ?? `第 ${event.position} 名`}`;
    case 'roundEnd': {
      const r = event.result;
      const placement = r.isDoubleDown
        ? `头游 ${seatLabel(r.first)}、二游 ${seatLabel(r.second)}（双下），败方 ${r.lastPlace.map(seatLabel).join('、')} 并列末游`
        : `头游 ${seatLabel(r.first)}、二游 ${seatLabel(r.second)}、三游 ${seatLabel(r.third as Seat)}、末游 ${seatLabel(r.fourth as Seat)}`;
      const levelText = r.passedA ? '成功过 A · 赢得整场大胜利！' : `下一局打 ${r.nextLevel}`;
      return `#${event.seq} ★ 本局结束：${placement}；${teamLabel(r.winningTeam)} 升 ${r.upgrade} 级，${levelText}`;
    }
  }
}

/** 将整局事件日志渲染为多行文本 */
export function renderRoundLog(events: readonly RoundEvent[]): string {
  return events.map(formatRoundEvent).join('\n');
}

