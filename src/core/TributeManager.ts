/**
 * 进贡与还贡管理（正统掼蛋规则实现）
 *
 * 规则摘要：
 * 1. 抗贡：败方（上一局末游方，双贡时为败方两人）合计持有 2 张大王 → 抗贡成功，
 *    免除进贡与还贡，由上一局头游先出牌。
 * 2. 单贡（一三名 / 一四名）：
 *    - 末游向头游进贡除红桃级牌（逢人配）外最大的一张牌；
 *    - 头游还一张 ≤10 的牌（不能还逢人配；若手中没有 ≤10 的牌则还除逢人配外最小的牌）给末游；
 *    - 进贡者（末游）获得首圈出牌权。
 * 3. 双贡（双下，严格按正统规矩）：
 *    - 败方两人各自拿出除逢人配外最大的单张；
 *    - 牌面大者进给【头游】，牌面小者进给【二游】；点数相同则头游的下家进给头游；
 *    - 头游、二游各自选出一张 ≤10 的牌作为还贡；
 *    - **标准规则：头游的还贡牌给大牌进贡者、二游的还贡牌给小牌进贡者（一一对应，进贡方不能挑牌）**；
 *    - 首圈出牌权归进贡大牌者（点数相同则归头游下家）。
 *    （地方变体“大贡者优先挑选还牌”仅在显式传入 choices.priorityPick=true 时启用，用于对照实验。）
 */

import { effectiveRankValue, isJokerRank, isWildCard, naturalValue } from './CardEvaluator';
import { formatCard, nextSeat, seatLabel } from './Deck';
import type { Seat } from './Deck';
import { selectTributeCard } from './GameRound';
import type { RoundResult, TributeInfo, TributeMode } from './GameRound';
import type { Card, Level } from './types';

/** 一次进贡 / 还贡的牌张转移记录 */
export interface TributeExchange {
  readonly kind: 'tribute' | 'return';
  readonly from: Seat;
  readonly to: Seat;
  readonly card: Card;
}

/** 可注入的选择策略（默认策略见 defaultChooseReturnCard / defaultChoosePriorityCard） */
export interface TributeChoiceStrategies {
  /** 收贡方（头游 / 二游）选择还贡牌；返回 null 表示没有牌可还 */
  readonly chooseReturnCard?: (hand: readonly Card[], level: Level) => Card | null;
  /**
   * （仅地方变体）双贡时进贡大牌者在两张还贡牌中优先挑选一张；
   * 标准规则不使用本回调；仅当 `choices.priorityPick === true` 时生效。
   * hand 为进贡大牌者当前手牌（已扣除进贡牌，尚未收入还牌），供 AI 试算整手估值。
   */
  readonly choosePriorityCard?: (
    options: readonly Card[],
    level: Level,
    hand?: readonly Card[],
  ) => Card;
}

/**
 * 可还贡的牌池（用于人类还贡交互与合法性校验）：
 * - 正常：手牌中所有点数 ≤ 10 且非逢人配的牌；
 * - 极端情况（手牌均 > 10 或仅剩逢人配）：放开“除逢人配外最小的牌”可选
 *   （与 defaultChooseReturnCard 的兜底策略保持一致）；
 * - 手牌全为逢人配时，返回其中最小的一张。
 */
export function returnableCards(hand: readonly Card[], level: Level): Card[] {
  if (hand.length === 0) return [];
  const legal = hand.filter((card) => isReturnableCard(card, level));
  if (legal.length > 0) return legal;
  const nonWild = hand.filter((card) => !isWildCard(card, level));
  const pool = nonWild.length > 0 ? nonWild : [...hand];
  const minValue = Math.min(...pool.map((card) => effectiveRankValue(card.rank, level)));
  return pool.filter((card) => effectiveRankValue(card.rank, level) === minValue);
}

export interface SettleTributeInput {
  /** 上一局结算结果（提供头游、二游、末游方与贡制） */
  readonly previousResult: RoundResult;
  /** 新一局刚发好的四家手牌 */
  readonly hands: Record<Seat, readonly Card[]>;
  /** 新一局所打级数 */
  readonly level: Level;
  readonly strategy?: TributeChoiceStrategies;
}

/**
 * 进贡第一阶段结果（只完成“进贡”牌张转移，尚未决定还贡牌）。
 * 人类交互界面据此提示还贡 / 优先挑选；全 AI 时可直接交给 completeTribute。
 */
export interface TributeContext {
  readonly mode: TributeMode;
  readonly resisted: boolean;
  readonly level: Level;
  readonly first: Seat;
  readonly second: Seat;
  /** 进贡者：单贡为末游一人，双贡为败方两人 */
  readonly givers: readonly Seat[];
  /** 双贡时进贡大牌者；单贡 / 抗贡为 null */
  readonly bigGiver: Seat | null;
  /** 双贡时进贡小牌者；单贡 / 抗贡为 null */
  readonly smallGiver: Seat | null;
  readonly firstLead: Seat;
  /** 完成进贡（尚未还贡）后的四家手牌 */
  readonly hands: Record<Seat, Card[]>;
  /** 已确定的进贡流转（单贡 1 条、双贡 2 条） */
  readonly tributeExchanges: readonly TributeExchange[];
  /** 需要挑选还贡牌的座位（单贡：头游；双贡：头游与二游） */
  readonly returnSeats: readonly Seat[];
}

/** 人类 / 界面显式指定的选择结果 */
export interface TributeChoices {
  /** 需要还贡的座位 → 指定还出的牌 */
  readonly returnCards?: Partial<Record<Seat, Card>>;
  /**
   * 双贡变体开关（默认 false = 标准规则：头游还牌给大贡者、二游还牌给小贡者，不可挑）。
   * 仅当为 true 时，才允许大贡者从两张还牌里挑一张（配合 priorityCard 或 strategy.choosePriorityCard）。
   */
  readonly priorityPick?: boolean;
  /** （仅 priorityPick=true 变体）大贡者优先挑选的还贡牌 */
  readonly priorityCard?: Card | null;
}

export interface TributeSettlement {
  /** 本局贡制：单贡 / 双贡 */
  readonly mode: TributeMode;
  /** 是否抗贡成功 */
  readonly resisted: boolean;
  /** 本局第一手领出者 */
  readonly firstLead: Seat;
  /** 完成进贡 / 还贡后的四家手牌（不修改入参） */
  readonly hands: Record<Seat, Card[]>;
  /** 进贡与还贡的流转明细 */
  readonly exchanges: readonly TributeExchange[];
  /** 与 determineFirstLead 兼容的进贡信息记录 */
  readonly tributeInfo: TributeInfo;
  /** 人类可读的进贡过程摘要（用于界面提示） */
  readonly summary: string;
}

/**
 * 抗贡判定：败方（上一局末游方）合计抓到 2 张大王（同一人双大王或两人各一张）即可抗贡。
 */
export function canResistTribute(
  previousResult: RoundResult,
  hands: Record<Seat, readonly Card[]>,
): boolean {
  let bigJokerCount = 0;
  for (const seat of previousResult.lastPlace) {
    bigJokerCount += hands[seat].filter((card) => card.rank === 'bigJoker').length;
  }
  return bigJokerCount >= 2;
}

/** 该牌能否作为还贡牌：非王牌、非逢人配、牌面点数不大于 10 */
export function isReturnableCard(card: Card, level: Level): boolean {
  if (isJokerRank(card.rank) || card.suit === null) return false;
  if (isWildCard(card, level)) return false;
  return naturalValue(card.rank) <= 10;
}

/**
 * 默认还贡策略：优先在 ≤10 的可还牌中选有效点数最小的一张（尽量还弱牌）；
 * 若手中没有 ≤10 的牌，则退而在除逢人配外的牌中选最小的一张；再不行则还最小的一张。
 */
export function defaultChooseReturnCard(hand: readonly Card[], level: Level): Card | null {
  if (hand.length === 0) return null;
  const returnable = hand.filter((card) => isReturnableCard(card, level));
  const nonWild = hand.filter((card) => !isWildCard(card, level));
  const pool = returnable.length > 0 ? returnable : nonWild.length > 0 ? nonWild : [...hand];
  return [...pool].sort((a, b) => {
    const diff = effectiveRankValue(a.rank, level) - effectiveRankValue(b.rank, level);
    if (diff !== 0) return diff;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  })[0];
}

/** 默认优先挑选策略（仅 priorityPick=true 地方变体用）：在两张还贡牌中选有效点数更大的一张 */
export function defaultChoosePriorityCard(options: readonly Card[], level: Level): Card {
  const sorted = [...options].sort((a, b) => {
    const diff = effectiveRankValue(b.rank, level) - effectiveRankValue(a.rank, level);
    if (diff !== 0) return diff;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  return sorted[0];
}

/**
 * 进贡第一阶段：处理抗贡判定与“进贡”牌张转移（不修改入参），
 * 返回可供后续选择还贡牌 / 优先挑选的上下文。
 */
export function beginTribute(input: SettleTributeInput): TributeContext {
  const { previousResult, level } = input;

  // 复制手牌，避免修改入参
  const hands: Record<Seat, Card[]> = {
    north: [...input.hands.north],
    south: [...input.hands.south],
    east: [...input.hands.east],
    west: [...input.hands.west],
  };

  const mode: TributeMode = previousResult.tributeModeForNextRound;
  const first = previousResult.first;
  const second = previousResult.second;
  const givers = [...previousResult.lastPlace];

  // ---- 1. 抗贡判定 ----
  if (canResistTribute(previousResult, hands)) {
    return {
      mode,
      resisted: true,
      level,
      first,
      second,
      givers,
      bigGiver: null,
      smallGiver: null,
      firstLead: first,
      hands,
      tributeExchanges: [],
      returnSeats: [],
    };
  }

  const takeCard = (seat: Seat, card: Card): Card => {
    const list = hands[seat];
    const index = list.findIndex((item) => item.id === card.id);
    if (index < 0) throw new Error(`进贡异常：${seatLabel(seat)} 手中没有 ${formatCard(card)}`);
    return list.splice(index, 1)[0];
  };
  const giveCard = (seat: Seat, card: Card): void => {
    hands[seat].push(card);
  };
  const maxCardOf = (seat: Seat): Card => {
    const card = selectTributeCard(hands[seat], level);
    if (!card) throw new Error(`进贡异常：${seatLabel(seat)} 没有可进贡的牌`);
    return card;
  };

  // ---- 2. 单贡：末游向头游进贡最大单张 ----
  if (mode === 'single') {
    if (givers.length !== 1) throw new Error('单贡应只有一位进贡者（末游）');
    const giver = givers[0];
    const tributeCard = maxCardOf(giver);
    takeCard(giver, tributeCard);
    giveCard(first, tributeCard);
    return {
      mode,
      resisted: false,
      level,
      first,
      second,
      givers,
      bigGiver: null,
      smallGiver: null,
      firstLead: giver,
      hands,
      tributeExchanges: [{ kind: 'tribute', from: giver, to: first, card: tributeCard }],
      returnSeats: [first],
    };
  }

  // ---- 3. 双贡：败方两人各进最大单张 ----
  if (givers.length !== 2) throw new Error('双贡应有两位进贡者（败方两人）');
  const giverA = givers[0];
  const giverB = givers[1];
  const cardA = maxCardOf(giverA);
  const cardB = maxCardOf(giverB);
  const valueA = effectiveRankValue(cardA.rank, level);
  const valueB = effectiveRankValue(cardB.rank, level);

  // 判定“进贡大牌者”：牌面大者；点数相同则头游的下家
  let bigGiver: Seat;
  if (valueA !== valueB) {
    bigGiver = valueA > valueB ? giverA : giverB;
  } else {
    const downstream = nextSeat(first);
    if (giverA === downstream) bigGiver = giverA;
    else if (giverB === downstream) bigGiver = giverB;
    else bigGiver = giverA;
  }
  const smallGiver = bigGiver === giverA ? giverB : giverA;
  const bigCard = bigGiver === giverA ? cardA : cardB;
  const smallCard = bigGiver === giverA ? cardB : cardA;

  // 牌面大者进给头游，牌面小者进给二游
  takeCard(bigGiver, bigCard);
  giveCard(first, bigCard);
  takeCard(smallGiver, smallCard);
  giveCard(second, smallCard);

  return {
    mode,
    resisted: false,
    level,
    first,
    second,
    givers,
    bigGiver,
    smallGiver,
    firstLead: bigGiver,
    hands,
    tributeExchanges: [
      { kind: 'tribute', from: bigGiver, to: first, card: bigCard },
      { kind: 'tribute', from: smallGiver, to: second, card: smallCard },
    ],
    returnSeats: [first, second],
  };
}

/**
 * 预览还贡牌（不修改任何状态）：按默认或注入策略为每个 returnSeats 选出还贡牌。
 * 供界面/测试预览两位赢家将还出的牌。
 */
export function previewReturnCards(
  context: TributeContext,
  strategy: TributeChoiceStrategies = {},
): Partial<Record<Seat, Card>> {
  const chooseReturnCard = strategy.chooseReturnCard ?? defaultChooseReturnCard;
  const result: Partial<Record<Seat, Card>> = {};
  for (const seat of context.returnSeats) {
    const card = chooseReturnCard(context.hands[seat], context.level);
    if (card) result[seat] = card;
  }
  return result;
}

/**
 * 进贡第二阶段：按 choices / 策略完成还贡与结算，返回最终结算结果。
 * - choices.returnCards 中显式指定的牌必须是合法的可还贡牌（returnableCards）；
 * - 双贡默认按标准规则：头游还牌 → 大贡者、二游还牌 → 小贡者（不可挑牌）；
 * - 仅当 choices.priorityPick === true 时才启用地方变体（priorityCard 或 strategy.choosePriorityCard 从两张还牌中挑一张）；
 * - 未指定的部分回退到 strategy 或默认策略。
 */
export function completeTribute(
  context: TributeContext,
  choices: TributeChoices = {},
  strategy: TributeChoiceStrategies = {},
): TributeSettlement {
  const { level, mode, first, second } = context;
  const chooseReturnCard = strategy.chooseReturnCard ?? defaultChooseReturnCard;
  const choosePriorityCard = strategy.choosePriorityCard ?? defaultChoosePriorityCard;

  // 复制上下文手牌，避免修改 context
  const hands: Record<Seat, Card[]> = {
    north: [...context.hands.north],
    south: [...context.hands.south],
    east: [...context.hands.east],
    west: [...context.hands.west],
  };

  // ---- 1. 抗贡：免除进贡与还贡 ----
  if (context.resisted) {
    const giverNames = context.givers.map(seatLabel).join('、');
    return {
      mode,
      resisted: true,
      firstLead: context.firstLead,
      hands,
      exchanges: [],
      tributeInfo: { resisted: true, mode, offerings: [] },
      summary: `抗贡成功！败方（${giverNames}）合计手握两张大王，免除进贡；由上一局头游${seatLabel(first)}先出牌`,
    };
  }

  const takeCard = (seat: Seat, card: Card): Card => {
    const list = hands[seat];
    const index = list.findIndex((item) => item.id === card.id);
    if (index < 0) throw new Error(`进贡异常：${seatLabel(seat)} 手中没有 ${formatCard(card)}`);
    return list.splice(index, 1)[0];
  };
  const giveCard = (seat: Seat, card: Card): void => {
    hands[seat].push(card);
  };
  const resolveReturn = (seat: Seat): Card => {
    const hand = hands[seat];
    const chosen = choices.returnCards?.[seat];
    if (chosen) {
      if (!hand.some((item) => item.id === chosen.id)) {
        throw new Error(`还贡异常：${seatLabel(seat)} 手中没有 ${formatCard(chosen)}`);
      }
      const allowed = returnableCards(hand, level);
      if (!allowed.some((item) => item.id === chosen.id)) {
        throw new Error(
          `还贡异常：${formatCard(chosen)} 不符合还贡规则（需为不大于 10 的非逢人配牌）`,
        );
      }
      return chosen;
    }
    const card = chooseReturnCard(hand, level);
    if (!card) throw new Error(`还贡异常：${seatLabel(seat)} 没有可还贡的牌`);
    if (!hand.some((item) => item.id === card.id)) {
      throw new Error(`还贡异常：${seatLabel(seat)} 选择了不在手中的牌`);
    }
    return card;
  };

  // ---- 2. 单贡流程 ----
  if (mode === 'single') {
    if (context.givers.length !== 1 || context.tributeExchanges.length !== 1) {
      throw new Error('单贡应只有一位进贡者（末游）');
    }
    const giver = context.givers[0];
    const tributeCard = context.tributeExchanges[0].card;
    const returnCard = resolveReturn(first);
    takeCard(first, returnCard);
    giveCard(giver, returnCard);

    const exchanges: TributeExchange[] = [
      { kind: 'tribute', from: giver, to: first, card: tributeCard },
      { kind: 'return', from: first, to: giver, card: returnCard },
    ];
    return {
      mode,
      resisted: false,
      firstLead: context.firstLead,
      hands,
      exchanges,
      tributeInfo: { resisted: false, mode, offerings: [{ from: giver, card: tributeCard }] },
      summary:
        `单贡：${seatLabel(giver)} 向 ${seatLabel(first)} 进贡 ${formatCard(tributeCard)}，` +
        `${seatLabel(first)} 还贡 ${formatCard(returnCard)}；进贡者 ${seatLabel(giver)} 获得首圈出牌权`,
    };
  }

  // ---- 3. 双贡流程 ----
  if (context.givers.length !== 2 || context.tributeExchanges.length !== 2) {
    throw new Error('双贡应有两位进贡者（败方两人）');
  }
  const bigGiver = context.bigGiver;
  const smallGiver = context.smallGiver;
  if (bigGiver === null || smallGiver === null) throw new Error('进贡异常：双贡缺少进退贡者信息');
  const bigTribute = context.tributeExchanges[0];
  const smallTribute = context.tributeExchanges[1];

  // 头游、二游各自选出一张 ≤10 的牌作为还贡
  const returnByFirst = resolveReturn(first);
  const returnBySecond = resolveReturn(second);
  takeCard(first, returnByFirst);
  takeCard(second, returnBySecond);

  // 标准规则：头游还牌给大贡者、二游还牌给小贡者（一一对应，进贡方不能挑）。
  // 仅当显式 choices.priorityPick === true 时启用地方变体（大贡者从两张还牌中挑一张）。
  let preferred: Card;
  let leftover: Card;
  const priorityVariant = choices.priorityPick === true;
  if (priorityVariant) {
    const priorityPool = [returnByFirst, returnBySecond];
    if (choices.priorityCard) {
      const matched = priorityPool.find((item) => item.id === choices.priorityCard?.id);
      if (!matched) throw new Error('进贡异常：优先挑选的牌不在还贡牌之中');
      preferred = matched;
    } else {
      preferred = choosePriorityCard(priorityPool, level, hands[bigGiver]);
      if (!priorityPool.some((item) => item.id === preferred.id)) {
        throw new Error('进贡异常：优先挑选的牌不在还贡牌之中');
      }
    }
    leftover = preferred.id === returnByFirst.id ? returnBySecond : returnByFirst;
  } else {
    if (choices.priorityCard) {
      throw new Error(
        '进贡异常：标准规则下双贡不允许优先挑选还牌（如需地方变体请显式设置 priorityPick: true）',
      );
    }
    preferred = returnByFirst; // 头游的还牌 → 大贡者
    leftover = returnBySecond; // 二游的还牌 → 小贡者
  }
  const preferredFrom = preferred.id === returnByFirst.id ? first : second;
  const leftoverFrom = leftover.id === returnByFirst.id ? first : second;

  giveCard(bigGiver, preferred);
  giveCard(smallGiver, leftover);

  const exchanges: TributeExchange[] = [
    { kind: 'tribute', from: bigGiver, to: first, card: bigTribute.card },
    { kind: 'tribute', from: smallGiver, to: second, card: smallTribute.card },
    { kind: 'return', from: preferredFrom, to: bigGiver, card: preferred },
    { kind: 'return', from: leftoverFrom, to: smallGiver, card: leftover },
  ];

  const firstReturnTo = preferred.id === returnByFirst.id ? bigGiver : smallGiver;
  const secondReturnTo = preferred.id === returnBySecond.id ? bigGiver : smallGiver;
  const priorityNote = priorityVariant
    ? `${seatLabel(bigGiver)} 行使优先选择权拿到 ${formatCard(preferred)}；`
    : '';
  return {
    mode,
    resisted: false,
    firstLead: context.firstLead,
    hands,
    exchanges,
    tributeInfo: {
      resisted: false,
      mode,
      offerings: [
        { from: bigGiver, card: bigTribute.card },
        { from: smallGiver, card: smallTribute.card },
      ],
    },
    summary:
      `双贡：${seatLabel(bigGiver)} 向 ${seatLabel(first)} 进贡 ${formatCard(bigTribute.card)}，` +
      `${seatLabel(smallGiver)} 向 ${seatLabel(second)} 进贡 ${formatCard(smallTribute.card)}；` +
      `${seatLabel(first)} 还贡 ${formatCard(returnByFirst)}（给${seatLabel(firstReturnTo)}），` +
      `${seatLabel(second)} 还贡 ${formatCard(returnBySecond)}（给${seatLabel(secondReturnTo)}）；` +
      `${priorityNote}进贡大牌者 ${seatLabel(bigGiver)} 获得首圈出牌权`,
  };
}

/**
 * 结算一局开始前的进贡与还贡（一次性完成，等价于 beginTribute + completeTribute 默认策略）：
 * 返回完成牌张转移后的四家手牌、首圈领出者、流转明细与可读摘要。
 */
export function settleTribute(input: SettleTributeInput): TributeSettlement {
  return completeTribute(beginTribute(input), {}, input.strategy ?? {});
}

