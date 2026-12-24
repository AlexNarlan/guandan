/**
 * DanZero 特征 / 动作编码器（567 维输入 = 513 状态 + 54 候选动作）
 *
 * 编码口径严格对照 danzero_weights_meta.json -> input_feature_layout，以及原版
 * Python DanzeroAgent.prepare() / proc_universal()（guandan_rlcard/baselines/danzero）。
 *
 * 状态 513 维（encodeState）：
 *   0   my_hand_cards          54  我的手牌多重计数
 *   54  universal_card_flags   12  proc_universal 通配牌特征
 *   66  other_unseen_cards     54  未见牌（两副牌每槽 2 张 − 我的当前手牌 − 全部已出牌）
 *   120 last_action            54  最近一次全场动作（无动作 → 全 -1；最近动作为 PASS → 全 0）
 *   174 last_teammate_action   54  队友最近一次动作（无 / 队友已出完 / 最近为 PASS → 全 -1）
 *   228 down_played_cards      54  下家已出牌累计（未行动 → 全 0；恰好 1 次 PASS 且未出真牌 → 全 -1；2 次以上 PASS → 全 0）
 *   282 teammate_played_cards  54  对家已出牌累计（同上三种状态）
 *   336 up_played_cards        54  上家已出牌累计（同上三种状态）
 *   390 down_cards_left        28  下家剩余张数 one-hot（下标 0..27）
 *   418 teammate_cards_left    28  对家剩余张数 one-hot
 *   446 up_cards_left          28  上家剩余张数 one-hot
 *   474 self_level             13  己方级牌 one-hot（2..A → 0..12；默认取 observation.teamLevels 中观察者所在队伍的级数）
 *   487 opponent_level         13  敌方级牌 one-hot（默认取 observation.teamLevels 中对手队伍的级数）
 *   500 current_level          13  当前所打级牌 one-hot（observation.level）
 *
 * 三家已出牌累计的三种状态（严格对齐原版 Python danzero_agent.py）：
 *   1. 该座位自本局开始从未轮到行动过        → 54 维全 0；
 *   2. 已行动过，且【恰好 PASS 过 1 次、从未打出真牌】 → 54 维全 -1（哨兵，等价 card2array([-1])）；
 *      ※ 原版 card2array 的 ==[-1] 守卫只匹配【单个 -1】：PASS 2 次以上（从头到尾未出真牌）时
 *        reduce 得 [-1,-1,...]，card2array 会跳过全部 -1 → 块仍为全 0。
 *   3. 已打出过至少一次真牌                  → 累加该座位全部非 PASS 出牌计数。
 * （哨兵是否写 -1 由全局开关 useMinusOneForPassOnly 控制，默认 true（与权重训练 / golden 样本口径一致）；false 时回退全 0 实验口径；
 *   也可在 encodeState(obs, levelContext, options) 中按次覆盖。）
 *
 * 动作 54 维（encodeAction）：
 *   PASS → 全 0；出牌 → card2array(combo.cards)
 *
 * 牌槽位口径（与原版 CardToNum / danutil.card2array 一致，并已用黄金样本手牌块核对）：
 *   slot = rankIndex * 4 + suitIndex，点数 2..A → 0..12，
 *   花色顺序 hearts=0, spades=1, clubs=2, diamonds=3；小王 = 52，大王 = 53。
 *   红桃逢人配（手牌级牌）槽位 = rankIndex(level) * 4 + 0。
 *
 * 说明：Observation 中座位恒为相对座位（0=我、1=下家、2=对家、3=上家），
 * 与 DanZero 的 down / teammate / up 语义一一对应。
 */

import { NORMAL_RANKS } from '../types';
import type { Card, Level, Suit } from '../types';
import type { Combo, Observation, PlayRecord, Seat } from '../ai_v2/types';
import { DANZERO_ACTION_DIM, DANZERO_STATE_DIM } from './DanZeroModel';

/** 54 维牌计数向量的槽位数 */
export const DANZERO_CARD_SLOTS = 54;
/** 通配牌特征维度（proc_universal） */
export const DANZERO_UNIVERSAL_DIM = 12;
/** 小王 / 大王槽位 */
export const DANZERO_SMALL_JOKER_SLOT = 52;
export const DANZERO_BIG_JOKER_SLOT = 53;

/** 花色 → 牌槽内偏移（原版 CardToNum：H=0, S=1, C=2, D=3；与 meta 的 input_feature_note 一致） */
export const DANZERO_SUIT_INDEX: Readonly<Record<Suit, number>> = Object.freeze({
  hearts: 0,
  spades: 1,
  clubs: 2,
  diamonds: 3,
});

/** 特征块描述（名称 / 起始下标 / 长度） */
export interface DanZeroFeatureBlock {
  readonly name: string;
  readonly offset: number;
  readonly length: number;
}

/**
 * 状态 513 维的 14 个特征块（名称与顺序同 danzero_weights_meta.json 的 input_feature_layout，
 * 第 15 块 candidate_action 由 encodeAction 单独生成）。
 */
export const DANZERO_STATE_BLOCKS: readonly DanZeroFeatureBlock[] = Object.freeze([
  Object.freeze({ name: 'my_hand_cards', offset: 0, length: 54 }),
  Object.freeze({ name: 'universal_card_flags', offset: 54, length: 12 }),
  Object.freeze({ name: 'other_unseen_cards', offset: 66, length: 54 }),
  Object.freeze({ name: 'last_action', offset: 120, length: 54 }),
  Object.freeze({ name: 'last_teammate_action', offset: 174, length: 54 }),
  Object.freeze({ name: 'down_played_cards', offset: 228, length: 54 }),
  Object.freeze({ name: 'teammate_played_cards', offset: 282, length: 54 }),
  Object.freeze({ name: 'up_played_cards', offset: 336, length: 54 }),
  Object.freeze({ name: 'down_cards_left', offset: 390, length: 28 }),
  Object.freeze({ name: 'teammate_cards_left', offset: 418, length: 28 }),
  Object.freeze({ name: 'up_cards_left', offset: 446, length: 28 }),
  Object.freeze({ name: 'self_level', offset: 474, length: 13 }),
  Object.freeze({ name: 'opponent_level', offset: 487, length: 13 }),
  Object.freeze({ name: 'current_level', offset: 500, length: 13 }),
]);

const OFF_HAND = 0;
const OFF_UNIVERSAL = 54;
const OFF_UNSEEN = 66;
const OFF_LAST_ACTION = 120;
const OFF_TEAMMATE_LAST = 174;
const OFF_DOWN_PLAYED = 228;
const OFF_TEAMMATE_PLAYED = 282;
const OFF_UP_PLAYED = 336;
const OFF_DOWN_LEFT = 390;
const OFF_TEAMMATE_LEFT = 418;
const OFF_UP_LEFT = 446;
const OFF_SELF_LEVEL = 474;
const OFF_OPPONENT_LEVEL = 487;
const OFF_CURRENT_LEVEL = 500;

/**
 * 级牌 / 敌方级牌显式覆盖项：
 * - 缺省时自动读取 observation.teamLevels（双队独立级数）：按观察者所在队伍 selfTeam
 *   取 [己方级数, 敌方级数]；
 * - observation.teamLevels 缺省 / null 时退化为二者均等于 observation.level；
 * - 显式传入的 selfLevel / opponentLevel 优先级最高（用于特殊场景 / 测试注入）。
 */
export interface DanZeroLevelContext {
  readonly selfLevel?: Level;
  readonly opponentLevel?: Level;
}

/**
 * 全局开关：三家已出牌累计块中「只 PASS 过（从未打出真牌）」的座位是否写全 -1 哨兵。
 * - true（默认，与权重训练 / golden 样本口径一致）：已行动但只 PASS 过 → 54 维全 -1 哨兵；
 * - false（实验口径）：只 PASS 过 → 54 维全 0（与「从未轮到行动」同形）。
 *   说明：此前 Windows 端曾把默认改成 false（未重训的特征改动）；基准 Phase 0.5 实测
 *   「旧大师 哨兵 vs 旧大师 全0」2000 局：哨兵 45.6% vs 全0 54.4%（差 8.8pp，显著）。
 *   按 D1 决策仍以「与训练一致」的哨兵口径为默认，全 0 保留为可选项/实验口径。
 *   可通过 setUseMinusOneForPassOnly() 全局切换，或在 encodeState 的 options 中按次覆盖。
 */
let useMinusOneForPassOnly = true;

/** 切换全局「只 PASS 过」哨兵口径（true = 全 -1 哨兵；false = 旧口径全 0） */
export function setUseMinusOneForPassOnly(value: boolean): void {
  useMinusOneForPassOnly = value;
}

/** 读取当前全局「只 PASS 过」哨兵口径 */
export function getUseMinusOneForPassOnly(): boolean {
  return useMinusOneForPassOnly;
}

/** 单个座位「已出牌累计」块的诊断打点信息（playedCardsOf 内部统计产生） */
export interface DanZeroPlayedBlockTrace {
  /** 相对座位：1=下家 / 2=对家 / 3=上家 */
  readonly seat: Seat;
  /** 该座位在 playHistory 中的记录条数（含 PASS） */
  readonly records: number;
  /** 其中 PASS 次数 */
  readonly passCount: number;
  /** 其中真实出牌次数（非 PASS） */
  readonly realPlays: number;
  /** 累计打出的真实牌张数 */
  readonly realCards: number;
  /** 该座位是否已行动过（有任意记录） */
  readonly acted: boolean;
  /** 输出块是否为全 -1 哨兵 */
  readonly sentinel: boolean;
  /** 输出块是否为全 0（从未行动，或旧口径下只 PASS） */
  readonly allZero: boolean;
}

/** encodeState 附加选项（缺省读全局开关、不打点，零额外开销） */
export interface DanZeroEncodeOptions {
  /** 按次覆盖「只 PASS 过」哨兵口径；缺省读取全局开关 */
  readonly useMinusOneForPassOnly?: boolean;
  /** 诊断打点：三家已出牌累计块计算完成后回调（按 下家/对家/上家 顺序） */
  readonly onPlayedBlocks?: (blocks: readonly DanZeroPlayedBlockTrace[]) => void;
}

/** 诊断打点回调类型（全局） */
export type PlayedBlocksTraceSink = (blocks: readonly DanZeroPlayedBlockTrace[]) => void;

/** 全局诊断打点回调（缺省 null：不回调、零开销）；由 diagnoseSentinel 脚本启用 */
let playedBlocksTraceSink: PlayedBlocksTraceSink | null = null;

/** 设置全局诊断打点回调（每次 encodeState 计算完三家累计块后触发；传 null 关闭） */
export function setPlayedBlocksTraceSink(sink: PlayedBlocksTraceSink | null): void {
  playedBlocksTraceSink = sink;
}

/**
 * 单张牌 → 54 维牌槽位下标。
 * 普通牌：rankIndex * 4 + suitIndex（2..A → 0..12；H=0,S=1,C=2,D=3）；小王 52、大王 53。
 */
export function cardSlotOf(card: Card): number {
  if (card.rank === 'smallJoker') return DANZERO_SMALL_JOKER_SLOT;
  if (card.rank === 'bigJoker') return DANZERO_BIG_JOKER_SLOT;
  if (card.suit === null) {
    throw new Error(`cardSlotOf: 普通牌 ${card.id} 缺少花色`);
  }
  return NORMAL_RANKS.indexOf(card.rank) * 4 + DANZERO_SUIT_INDEX[card.suit];
}

/**
 * 基础牌编码 card2array：54 维多重计数向量。
 * - 空牌列表 → 全 0；
 * - [-1] 哨兵（原版 card2array([-1])，表示“无动作 / PASS”）→ 全 -1；
 * - 正常出牌 → 每张牌在对应槽位 +1（两副牌同花色同点数最多累计到 2）。
 */
export function card2array(cards: readonly Card[] | readonly [-1]): Float32Array {
  const vector = new Float32Array(DANZERO_CARD_SLOTS);
  if (cards.length === 0) return vector;
  if (cards.length === 1 && cards[0] === -1) {
    vector.fill(-1);
    return vector;
  }
  for (const card of cards) {
    if (typeof card === 'number') continue; // 混入的 -1 哨兵忽略（与原版 card2array 一致）
    vector[cardSlotOf(card)] += 1;
  }
  return vector;
}

/** 把 [start, end) 区间写为固定值（等价 Python 的 res[start:end] = value） */
function fillRange(target: Float32Array, start: number, end: number, value: number): void {
  for (let i = start; i < end; i += 1) target[i] = value;
}

/**
 * 通配牌（红桃逢人配）特征 proc_universal：12 维，逐行移植原版 Python 实现。
 *
 * - res[0]：手牌是否含红桃级牌（通配牌）；不含时直接返回全 0；
 * - res[1]：是否存在「同花色 5 连张窗口缺 ≤ 1 张」→ 逢人配补同花顺潜力
 *   （窗口滑动循环边界与原版一致：right 从 5 开始到 12 结束）；
 * - res[2..7]：同点数最大“花色覆盖数”的炸弹潜力阶梯（≥6/5/4/3/2/单张，累积置 1）；
 * - res[8]：末尾连续非空点数 ≥ 4（原版 temp 语义：遇到空点数清零，结尾取连续长度）；
 * - res[9]：相邻两级 3+2（三带二结构）；res[10]：连续三级 2+2+1；
 * - res[11]：相邻两级 2+2。
 *
 * @param handCards 54 维手牌计数（card2array(hand)）
 * @param level 当前级牌（通配牌 = 红桃级牌）
 */
export function procUniversal(handCards: ArrayLike<number>, level: Level): Float32Array {
  const result = new Float32Array(DANZERO_UNIVERSAL_DIM);
  const curRank = NORMAL_RANKS.indexOf(level) + 1; // 原版 RANK[level] 取值 1..13
  const wildIndex = (curRank - 1) * 4; // 红桃（suit 0）级牌槽位
  if (handCards[wildIndex] === 0) return result;

  result[0] = 1;
  let rockFlag = 0;
  for (let suit = 0; suit < 4 && rockFlag === 0; suit += 1) {
    const window: number[] = [];
    for (let rank = 0; rank < 5; rank += 1) {
      const slot = suit + rank * 4;
      window.push(slot === wildIndex ? 0 : handCards[slot]);
    }
    let right = 5;
    while (right <= 12) {
      let zeros = 0;
      for (const value of window) {
        if (value === 0) zeros += 1;
      }
      if (zeros <= 1) {
        rockFlag = 1;
        break;
      }
      const slot = suit + right * 4;
      window.push(slot === wildIndex ? 0 : handCards[slot]);
      window.shift();
      right += 1;
    }
  }
  result[1] = rockFlag;

  // 同点数“花色覆盖数”（排除通配牌槽位；与原版一致：每个花色槽位最多计 1）
  const numCount = new Array<number>(13).fill(0);
  for (let suit = 0; suit < 4; suit += 1) {
    for (let rank = 0; rank < 13; rank += 1) {
      const slot = suit + rank * 4;
      if (handCards[slot] !== 0 && slot !== wildIndex) numCount[rank] += 1;
    }
  }
  const numMax = Math.max(...numCount);
  if (numMax >= 6) fillRange(result, 2, 8, 1);
  else if (numMax === 5) fillRange(result, 3, 8, 1);
  else if (numMax === 4) fillRange(result, 4, 8, 1);
  else if (numMax === 3) fillRange(result, 5, 8, 1);
  else if (numMax === 2) fillRange(result, 6, 8, 1);
  else result[7] = 1;

  let streak = 0;
  for (let i = 0; i < 13; i += 1) {
    if (numCount[i] === 0) {
      streak = 0;
      continue;
    }
    streak += 1;
    if (i >= 1) {
      const prev = numCount[i - 1];
      const cur = numCount[i];
      if ((cur === 2 && prev >= 3) || (cur >= 3 && prev === 2)) {
        result[9] = 1;
      } else if (cur === 2 && prev === 2) {
        result[11] = 1;
      }
    }
    if (i >= 2) {
      const a = numCount[i - 2];
      const b = numCount[i - 1];
      const c = numCount[i];
      if (
        (a === 1 && b >= 2 && c >= 2) ||
        (a >= 2 && b === 1 && c >= 2) ||
        (a >= 2 && b >= 2 && c === 1)
      ) {
        result[10] = 1;
      }
    }
  }
  if (streak >= 4) result[8] = 1;
  return result;
}

/** 原版 Python 命名别名（proc_universal） */
export const proc_universal = procUniversal;

/**
 * 某一座位已出牌的 54 维累计（按相对座位：1=下家 / 2=对家 / 3=上家），
 * 严格对齐原版 Python danzero_agent.py + danutil.card2array 的【PASS 次数相关】行为：
 * 1. 自本局开始从未轮到行动过（playHistory 无该座位记录）→ 全 0；
 * 2. 已行动过但只【恰好 1 条 PASS、从未出真牌】（records===1 && passCount===1）→
 *    useSentinel 为 true 时全 -1 哨兵（等价 card2array([-1])）；为 false 时回退旧口径全 0；
 *    NOTE：PASS 2 次以上且从未出真牌（records>=2 全为 PASS）→ 原版 reduce 得 [-1,-1,...]，
 *    card2array 跳过所有 -1 → 块仍为全 0（不是全 -1）；
 * 3. 已打出过至少一次真牌 → 累加该座位全部非 PASS 出牌计数（忽略其中的 PASS 记录）。
 *
 * 同时产出诊断打点（records / passCount / realPlays / realCards / sentinel / allZero），
 * 供 diagnoseSentinel 脚本统计真实对局中的触发比例与时机。
 */
function playedCardsOf(
  playHistory: readonly PlayRecord[],
  seat: Seat,
  useSentinel: boolean,
): { readonly block: Float32Array; readonly trace: DanZeroPlayedBlockTrace } {
  const block = new Float32Array(DANZERO_CARD_SLOTS);
  let records = 0;
  let passCount = 0;
  let realPlays = 0;
  let realCards = 0;
  for (const record of playHistory) {
    if (record.seat !== seat) continue;
    records += 1;
    if (record.combo === null) {
      passCount += 1;
      continue;
    }
    realPlays += 1;
    realCards += record.combo.cards.length;
    for (const card of record.combo.cards) block[cardSlotOf(card)] += 1;
  }
  const acted = records > 0;
  // 忠实对齐原版：哨兵只在【该座恰好仅 1 条记录且为 PASS、从未出真牌】时成立。
  // 原版 danutil.card2array 的 `list_cards == [-1]` 守卫仅匹配【单个 -1】；PASS 2 次以上
  // （reduce 得 [-1,-1,...]）时全部 -1 会被跳过，块仍为全 0 —— 不是全 -1。
  const sentinel =
    useSentinel && records === 1 && passCount === 1 && realPlays === 0;
  if (sentinel) block.fill(-1);
  const allZero = !sentinel && realCards === 0;
  return {
    block,
    trace: {
      seat,
      records,
      passCount,
      realPlays,
      realCards,
      acted,
      sentinel,
      allZero,
    },
  };
}

/**
 * 解析 [己方级数, 敌方级数]：
 * 显式 levelContext 覆盖 > observation.teamLevels（按观察者所在队伍 selfTeam 取真实双队级数）
 * > observation.level（双方均退化为当前主牌级数）。
 */
function resolveTeamLevels(
  observation: Observation,
  levelContext: DanZeroLevelContext,
): { readonly selfLevel: Level; readonly opponentLevel: Level } {
  const teams = observation.teamLevels ?? null;
  const teamSelf =
    teams === null
      ? undefined
      : teams.selfTeam === 'northSouth'
        ? teams.northSouth
        : teams.eastWest;
  const teamOpponent =
    teams === null
      ? undefined
      : teams.selfTeam === 'northSouth'
        ? teams.eastWest
        : teams.northSouth;
  return {
    selfLevel: levelContext.selfLevel ?? teamSelf ?? observation.level,
    opponentLevel: levelContext.opponentLevel ?? teamOpponent ?? observation.level,
  };
}

/** 剩余张数 one-hot（28 维，下标 = 剩余张数 0..27，越界钳制） */
function writeCountOneHot(state: Float32Array, offset: number, remaining: number): void {
  const index = Math.min(27, Math.max(0, Math.trunc(remaining)));
  state[offset + index] = 1;
}

/** 级牌 → one-hot 下标（2..A → 0..12） */
function levelIndexOf(level: Level): number {
  const index = NORMAL_RANKS.indexOf(level);
  if (index < 0) throw new Error(`DanZeroEncoder: 未知级牌 ${String(level)}`);
  return index;
}

/**
 * 状态特征编码：513 维（14 个特征块，布局见文件头与 DANZERO_STATE_BLOCKS）。
 * 只读取 Observation 的公开信息与自己的手牌，不接触任何隐藏信息。
 */
export function encodeState(
  observation: Observation,
  levelContext: DanZeroLevelContext = {},
  options: DanZeroEncodeOptions = {},
): Float32Array {
  const state = new Float32Array(DANZERO_STATE_DIM);
  const { hand, playHistory, handCounts } = observation;

  // 1) 我的手牌（54）
  const handBlock = card2array(hand);
  state.set(handBlock, OFF_HAND);

  // 2) 通配牌特征（12）
  state.set(procUniversal(handBlock, observation.level), OFF_UNIVERSAL);

  // 3) 未见牌（54）：两副牌每个槽位 2 张 − 当前手牌 − 全部已出牌
  const unseen = new Float32Array(DANZERO_CARD_SLOTS).fill(2);
  for (const card of hand) unseen[cardSlotOf(card)] -= 1;
  for (const record of playHistory) {
    if (record.combo === null) continue;
    for (const card of record.combo.cards) unseen[cardSlotOf(card)] -= 1;
  }
  for (let slot = 0; slot < DANZERO_CARD_SLOTS; slot += 1) {
    state[OFF_UNSEEN + slot] = Math.min(2, Math.max(0, unseen[slot]));
  }

  // 4) 最近一次全场动作（54）：无历史 → 全 -1；最近动作为 PASS → 全 0；否则牌计数
  const lastRecord = playHistory.length > 0 ? playHistory[playHistory.length - 1] : null;
  if (lastRecord === null) {
    state.fill(-1, OFF_LAST_ACTION, OFF_LAST_ACTION + DANZERO_CARD_SLOTS);
  } else if (lastRecord.combo !== null) {
    state.set(card2array(lastRecord.combo.cards), OFF_LAST_ACTION);
  }

  // 5) 队友最近一次动作（54）：无记录 / 队友已出完 / 最近动作为 PASS → 全 -1
  const partnerFinished = observation.finishedOrder.includes(2);
  let teammateRecord: PlayRecord | null = null;
  if (!partnerFinished) {
    for (let i = playHistory.length - 1; i >= 0; i -= 1) {
      if (playHistory[i].seat === 2) {
        teammateRecord = playHistory[i];
        break;
      }
    }
  }
  if (teammateRecord !== null && teammateRecord.combo !== null) {
    state.set(card2array(teammateRecord.combo.cards), OFF_TEAMMATE_LAST);
  } else {
    state.fill(-1, OFF_TEAMMATE_LAST, OFF_TEAMMATE_LAST + DANZERO_CARD_SLOTS);
  }

  // 6~8) 下家 / 对家 / 上家已出牌累计（54 × 3）
  //      「只 PASS 过」口径：按次 options.useMinusOneForPassOnly 优先，否则读取全局开关
  const useSentinel = options.useMinusOneForPassOnly ?? useMinusOneForPassOnly;
  const downPlayed = playedCardsOf(playHistory, 1, useSentinel);
  const teammatePlayed = playedCardsOf(playHistory, 2, useSentinel);
  const upPlayed = playedCardsOf(playHistory, 3, useSentinel);
  state.set(downPlayed.block, OFF_DOWN_PLAYED);
  state.set(teammatePlayed.block, OFF_TEAMMATE_PLAYED);
  state.set(upPlayed.block, OFF_UP_PLAYED);
  if (options.onPlayedBlocks || playedBlocksTraceSink) {
    const traces: readonly DanZeroPlayedBlockTrace[] = [
      downPlayed.trace,
      teammatePlayed.trace,
      upPlayed.trace,
    ];
    options.onPlayedBlocks?.(traces);
    playedBlocksTraceSink?.(traces);
  }

  // 9~11) 三家剩余张数 one-hot（28 × 3）
  writeCountOneHot(state, OFF_DOWN_LEFT, handCounts[1]);
  writeCountOneHot(state, OFF_TEAMMATE_LEFT, handCounts[2]);
  writeCountOneHot(state, OFF_UP_LEFT, handCounts[3]);

  // 12~14) 己方 / 敌方 / 当前级牌 one-hot（13 × 3）：
  // 默认按观察者所在队伍自动填入 observation.teamLevels 的真实双队级数
  const { selfLevel, opponentLevel } = resolveTeamLevels(observation, levelContext);
  state[OFF_SELF_LEVEL + levelIndexOf(selfLevel)] = 1;
  state[OFF_OPPONENT_LEVEL + levelIndexOf(opponentLevel)] = 1;
  state[OFF_CURRENT_LEVEL + levelIndexOf(observation.level)] = 1;

  return state;
}

/**
 * 候选动作编码：54 维。
 * - PASS（'pass' 或 null）→ 全 0 向量（与 golden sample 4 的 PASS 候选一致）；
 * - 正常出牌 → card2array(combo.cards)。
 */
export function encodeAction(action: Combo | 'pass' | null): Float32Array {
  if (action === null || action === 'pass') return new Float32Array(DANZERO_ACTION_DIM);
  return card2array(action.cards);
}


