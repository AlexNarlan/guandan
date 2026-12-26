/**
 * 掼蛋 AI v2 —— 核心类型（M0）
 *
 * 设计约定（对照规格第一部分第 1 节）：
 * 1. 座位采用【相对座位】：0=我、1=下家（对手）、2=对家（队友）、3=上家（对手），
 *    出牌顺序 0→1→2→3。与规则引擎的绝对方位（north/east/south/west）的映射见 seats.ts。
 * 2. Combo 是 AI 层对“一手牌”的统一表达：牌型、牌张、组合键、张数与逢人配用量。
 *    组合键 key 的编码规则见 adapter.ts（仅用于同类型比较与组合去重）。
 * 3. Observation 是 Agent 唯一能读取的信息：只包含自己的手牌与公开信息，
 *    【类型层面】不包含任何其他玩家的手牌字段（对局驱动按座位分别生成各自的 Observation）。
 */

import type { Card, Level } from '../types';

export type { Card, Level, NormalRank, Rank, Suit } from '../types';

/** 相对座位：0=我、1=下家（对手）、2=对家（队友）、3=上家（对手） */
export type Seat = 0 | 1 | 2 | 3;

export const SELF_SEAT: Seat = 0;
export const NEXT_SEAT: Seat = 1;
export const PARTNER_SEAT: Seat = 2;
export const PREV_SEAT: Seat = 3;

/** 全部相对座位（按出牌顺序） */
export const SEATS: readonly Seat[] = [0, 1, 2, 3];

/** 牌型（与规则引擎 PatternKind 一一对应） */
export type ComboType =
  | 'single'
  | 'pair'
  | 'triple'
  | 'fullHouse'
  | 'straight'
  | 'consecutivePairs'
  | 'steelPlate'
  | 'bomb'
  | 'straightFlush'
  | 'jokerBomb';

/** 炸弹类牌型：炸弹（4-10 张）、同花顺、天王炸 */
export const BOMB_CLASS_TYPES: readonly ComboType[] = ['bomb', 'straightFlush', 'jokerBomb'];

/**
 * 一手牌。
 * - type：牌型；
 * - cards：打出的牌张（只读）；
 * - key：组合键 = 类别（细分牌型；炸弹按牌力档 4炸<5炸<同花顺<6炸<7炸<8炸<天王炸）×32 + 点数，
 *        同一点数的同类型组合共用一个 key；编码见 adapter.ts 的 comboKey；
 * - size：张数；
 * - wildUsed：本手消耗的逢人配（红桃级牌）张数。
 */
export interface Combo {
  readonly type: ComboType;
  readonly cards: readonly Card[];
  readonly key: number;
  readonly size: number;
  readonly wildUsed: number;
}

/**
 * 一条出牌记录（公开信息）。
 * combo 为 null 表示该玩家本回合 Pass；leading 表示该手是否为该墩领出。
 */
export interface PlayRecord {
  readonly seat: Seat;
  readonly combo: Combo | null;
  /** 该玩家在本次动作之后的剩余手牌张数 */
  readonly remaining: number;
  readonly leading: boolean;
}

/** 一条进贡 / 还贡流转记录（牌面公开） */
export interface TributeExchangeRecord {
  readonly kind: 'tribute' | 'return';
  readonly from: Seat;
  readonly to: Seat;
  readonly card: Card;
}

/** 队伍标识：南北队（北 + 南） / 东西队（东 + 西） */
export type TeamId = 'northSouth' | 'eastWest';

/**
 * 双队独立级数制下的真实双方级数（公开信息，牌桌左上角本就公开显示）。
 * - northSouth / eastWest：两队各自当前所打的级数（来自 GameRound.teamLevels）；
 * - selfTeam：观察者（0 号位）所在队伍，供编码器按观察者所在队伍自动推导
 *   「己方级数 / 敌方级数」。
 */
export interface ObservationTeamLevels {
  readonly northSouth: Level;
  readonly eastWest: Level;
  readonly selfTeam: TeamId;
}

/** 进还贡信息（本局开局前公开展示；无进贡 / 首局为 null） */
export interface TributeObservation {
  readonly mode: 'single' | 'double';
  readonly resisted: boolean;
  /** 本局第一手领出者 */
  readonly firstLead: Seat;
  readonly exchanges: readonly TributeExchangeRecord[];
}

/**
 * Agent 的唯一输入。
 *
 * 字段白名单（严格不得扩充其他玩家手牌等信息）：
 * - hand：自己的手牌；
 * - handCounts：各家剩余张数；
 * - playHistory：本局全部出牌记录（含 pass）；
 * - lastPlay / lastPlaySeat：桌面最大牌及其出牌者（null 表示轮到自己领出）；
 * - finishedOrder：已完成名次（按名次先后）；
 * - level：当前级牌；
 * - teamLevels：双队独立级数（南北队 / 东西队真实级数 + 观察者所在队伍；公开信息）；
 * - tribute：本人可见的进还贡信息。
 */
export interface Observation {
  readonly hand: readonly Card[];
  readonly handCounts: Readonly<Record<Seat, number>>;
  readonly playHistory: readonly PlayRecord[];
  readonly lastPlay: Combo | null;
  readonly lastPlaySeat: Seat | null;
  readonly finishedOrder: readonly Seat[];
  readonly level: Level;
  /**
   * 双队独立级数（公开信息）：由 adapter 从 GameRound.teamLevels 透传真实级数，
   * 并附带观察者所在队伍 selfTeam，供 DanZero 编码器自动填入 [己方级数, 敌方级数]。
   * 缺省 / null 时视为双方级数都与 level 相同（例如进还贡选牌阶段的简化观测）。
   */
  readonly teamLevels?: ObservationTeamLevels | null;
  readonly tribute: TributeObservation | null;
}

/** Agent 的出牌决策：从 legal 中返回一手牌，或 'pass'（仅当 canPass 为真） */
export type AgentAction = Combo | 'pass';

/** AI 玩家统一接口（纯逻辑，不依赖 DOM / 浏览器 API） */
export interface Agent {
  readonly name?: string;

  /**
   * 选择动作。
   * @param observation 只读观测（只含自己手牌与公开信息）
   * @param legal 合法动作集合（由适配层调用规则引擎生成）
   * @param canPass 是否允许 pass（轮到自己领出时为 false）
   */
  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction;

  /** 选择进贡的牌（options 为规则指定的合法集合） */
  chooseTribute(observation: Observation, options: readonly Card[]): Card;

  /** 选择还贡的牌（options 为规则指定的合法集合） */
  chooseReturn(observation: Observation, options: readonly Card[]): Card;
}
