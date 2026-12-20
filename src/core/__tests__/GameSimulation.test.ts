import { describe, expect, it } from 'vitest';
import type { Card, Level } from '../types';
import { effectiveRankValue } from '../CardEvaluator';
import {
  CARDS_PER_PLAYER,
  SEATS,
  dealCards,
  formatCard,
  formatCards,
  mulberry32,
  nextSeat,
  seatLabel,
  teamLabel,
  teamOf,
} from '../Deck';
import type { Seat } from '../Deck';
import {
  GameRound,
  advanceLevel,
  determineFirstLead,
  renderRoundLog,
  selectTributeCard,
} from '../GameRound';
import type { RoundResult, TributeInfo } from '../GameRound';
import { legalActions, observeRound } from '../ai_v2/adapter';
import { HeuristicAgent } from '../ai_v2/decision';

/** 用 ai_v2 HeuristicAgent（只经 adapter 的只读 Observation 决策）一直行动直到本局结束 */
function simulate(round: GameRound): number {
  const agents = new Map<Seat, HeuristicAgent>();
  let actions = 0;
  while (!round.isFinished) {
    actions += 1;
    if (actions > 2000) throw new Error('仿真异常：超过 2000 次行动仍未结束本局');
    const seat = round.currentTurn;
    let agent = agents.get(seat);
    if (!agent) {
      agent = new HeuristicAgent();
      agents.set(seat, agent);
    }
    const observation = observeRound(round, seat);
    const legal = legalActions(observation);
    const action = agent.chooseAction(observation, legal.combos, legal.canPass);
    if (action === 'pass') round.pass(seat);
    else round.play(seat, action.cards);
  }
  return actions;
}

/** 校验一局结束后的全部不变量，并返回结算结果 */
function checkInvariants(round: GameRound, level: Level): RoundResult {
  expect(round.isFinished).toBe(true);
  const result = round.result!;
  expect(result.levelPlayed).toBe(level);
  expect(result.winningTeam).toBe(teamOf(result.first));
  expect(result.finishingOrder).toEqual(round.finishedOrder);

  const order = result.finishingOrder;
  expect(order.length === 2 || order.length === 3).toBe(true);
  expect(new Set(order).size).toBe(order.length);
  expect(order[0]).toBe(result.first);
  expect(order[1]).toBe(result.second);

  if (result.isDoubleDown) {
    // 双下：头游二游同队，剩下一队两人并列末游，胜方升 3 级
    expect(order).toHaveLength(2);
    expect(teamOf(order[0])).toBe(teamOf(order[1]));
    expect(result.third).toBeNull();
    expect(result.fourth).toBeNull();
    expect(result.lastPlace).toHaveLength(2);
    for (const seat of result.lastPlace) {
      expect(teamOf(seat)).not.toBe(result.winningTeam);
    }
    expect(result.upgrade).toBe(3);
    expect(result.tributeModeForNextRound).toBe('double');
  } else {
    // 一三名 / 一四名：决出三游后结束，剩余一人为末游
    expect(order).toHaveLength(3);
    expect(teamOf(order[0])).not.toBe(teamOf(order[1]));
    const remaining = SEATS.find((seat) => !order.includes(seat))!;
    expect(result.third).toBe(order[2]);
    expect(result.fourth).toBe(remaining);
    expect(result.lastPlace).toEqual([remaining]);
    expect(result.upgrade).toBe(teamOf(order[2]) === result.winningTeam ? 2 : 1);
    expect(result.tributeModeForNextRound).toBe('single');
  }

  // 升级与下一局级数
  const advanced = advanceLevel(level, result.upgrade);
  expect(result.nextLevel).toBe(advanced.level);
  expect(result.passedA).toBe(advanced.passedA);

  // 牌张守恒：每人 出牌数 + 剩余手牌数 = 27
  const playedBySeat: Record<Seat, number> = { north: 0, east: 0, south: 0, west: 0 };
  let playEvents = 0;
  for (const event of round.events) {
    if (event.type === 'play') {
      playEvents += 1;
      expect(event.cards.length).toBeGreaterThan(0);
      expect(event.hand.cards).toHaveLength(event.cards.length);
      expect(event.remaining).toBeGreaterThanOrEqual(0);
      playedBySeat[event.player] += event.cards.length;
    }
  }
  expect(playEvents).toBeGreaterThan(0);
  for (const seat of SEATS) {
    expect(playedBySeat[seat] + round.handSizeOf(seat)).toBe(CARDS_PER_PLAYER);
  }
  // 已出完牌的玩家手牌为 0；末游 / 双下败方手中仍有牌
  for (const seat of order) expect(round.handSizeOf(seat)).toBe(0);
  for (const seat of result.lastPlace) expect(round.handSizeOf(seat)).toBeGreaterThan(0);

  // 事件日志的最后一条必为 roundEnd
  expect(round.events.at(-1)).toMatchObject({ type: 'roundEnd' });

  return result;
}

describe('完整单局仿真（4 人 ai_v2 自动对战）', () => {
  it('首局：发牌 27 张 → 领出 → 压牌 / Pass / 接风 → 决出名次与升级', () => {
    const level: Level = '2';
    const deal = dealCards(level, mulberry32(20260214));

    // 发牌阶段：每人 27 张
    expect(deal.hands.north).toHaveLength(CARDS_PER_PLAYER);
    expect(deal.hands.east).toHaveLength(CARDS_PER_PLAYER);
    expect(deal.hands.south).toHaveLength(CARDS_PER_PLAYER);
    expect(deal.hands.west).toHaveLength(CARDS_PER_PLAYER);

    // 首局领出人 = 明牌持有者
    const firstLead = determineFirstLead({
      roundNumber: 1,
      level,
      markedCardOwner: deal.markedCardOwner,
    });
    expect(firstLead).toBe(deal.markedCardOwner);

    const round = new GameRound({ level, roundNumber: 1, hands: deal.hands, firstLead });
    const actions = simulate(round);
    const result = checkInvariants(round, level);

    // 控制台输出完整对战日志（用于人工复盘与汇报）
    const header = [
      `===== 掼蛋单局仿真：第 1 局 · 打 ${level} =====`,
      `首局明牌：${formatCard(deal.markedCard)}（持有者：${seatLabel(deal.markedCardOwner)}，获得第一手领出权）`,
      ...SEATS.map(
        (seat) => `  ${seatLabel(seat)} 起手 ${deal.hands[seat].length} 张：${formatCards(deal.hands[seat])}`,
      ),
    ];
    console.log([...header, renderRoundLog(round.events)].join('\n'));
    const jiefengCount = round.events.filter(
      (event) => event.type === 'trickEnd' && event.jiefeng,
    ).length;
    console.log(
      `【仿真统计】行动 ${actions} 次，事件 ${round.events.length} 条，接风 ${jiefengCount} 次；升降级结果见上`,
    );

    expect(result.roundNumber).toBe(1);
    expect(round.events.filter((event) => event.type === 'finish')).toHaveLength(
      result.finishingOrder.length,
    );
    expect(actions).toBeLessThan(2000);
  });

  it('相同种子下仿真过程与结果完全可复现', () => {
    const run = () => {
      const level: Level = '9';
      const deal = dealCards(level, mulberry32(777));
      const round = new GameRound({
        level,
        roundNumber: 1,
        hands: deal.hands,
        firstLead: deal.markedCardOwner,
      });
      simulate(round);
      return { log: renderRoundLog(round.events), result: round.result! };
    };
    const first = run();
    const second = run();
    expect(first.log).toBe(second.log);
    expect(first.result).toEqual(second.result);
  });

  it('多组随机种子（30 局）全部正常终局，名次与升级计算正确', () => {
    const levels: Level[] = ['2', '3', '5', '7', '10', 'J', 'K', 'A'];
    const stats = { doubleDown: 0, oneThree: 0, oneFour: 0, jiefeng: 0, actions: 0 };

    for (let seed = 1; seed <= 30; seed += 1) {
      const level = levels[seed % levels.length];
      const deal = dealCards(level, mulberry32(seed * 7919));
      const round = new GameRound({
        level,
        roundNumber: 1,
        hands: deal.hands,
        firstLead: deal.markedCardOwner,
      });
      stats.actions += simulate(round);
      const result = checkInvariants(round, level);

      if (result.isDoubleDown) stats.doubleDown += 1;
      else if (result.upgrade === 2) stats.oneThree += 1;
      else stats.oneFour += 1;
      stats.jiefeng += round.events.filter(
        (event) => event.type === 'trickEnd' && event.jiefeng,
      ).length;
    }

    console.log(
      `【30 局仿真统计】双下 ${stats.doubleDown} 局，一三名 ${stats.oneThree} 局，一四名 ${stats.oneFour} 局；` +
        `接风共 ${stats.jiefeng} 次；平均每局行动 ${(stats.actions / 30).toFixed(1)} 次`,
    );
    expect(stats.doubleDown + stats.oneThree + stats.oneFour).toBe(30);
  }, 30_000);
});

/** 根据上一局结算结果与新发手牌，构造下一局的进贡信息（本仿真不抗贡） */
function buildTribute(
  previous: RoundResult,
  hands: Record<Seat, readonly Card[]>,
  level: Level,
): TributeInfo {
  const mode = previous.tributeModeForNextRound;
  const givers = mode === 'double' ? previous.lastPlace : [previous.lastPlace[0]];
  const offerings = givers.map((from) => {
    const card = selectTributeCard(hands[from], level);
    if (!card) throw new Error('手牌中没有任何可进贡的牌');
    return { from, card };
  });
  return { resisted: false, mode, offerings };
}

describe('续局仿真（进贡 → 首轮领出人 → 下一局终局）', () => {
  it('连续打完 3 局：级别按升级推进，续局领出人符合进贡规则', () => {
    let level: Level = '2';
    let previous: RoundResult | null = null;
    const summaries: string[] = [];

    for (let roundNumber = 1; roundNumber <= 3; roundNumber += 1) {
      const deal = dealCards(level, mulberry32(5000 + roundNumber * 17));

      let firstLead: Seat;
      let leadNote: string;
      if (!previous) {
        // 首局：明牌持有者领出
        firstLead = determineFirstLead({
          roundNumber,
          level,
          markedCardOwner: deal.markedCardOwner,
        });
        leadNote = `首局明牌 ${formatCard(deal.markedCard)} → ${seatLabel(firstLead)} 先出`;
      } else {
        // 续局：按上一局结果与进贡信息确定领出人
        const tribute = buildTribute(previous, deal.hands, level);
        firstLead = determineFirstLead({
          roundNumber,
          level,
          previousResult: previous,
          tribute,
        });
        leadNote =
          `续局${tribute.mode === 'double' ? '双贡' : '单贡'}：` +
          tribute.offerings
            .map((offering) => `${seatLabel(offering.from)} 进贡 ${formatCard(offering.card)}`)
            .join('，') +
          ` → ${seatLabel(firstLead)} 先出`;

        // 复核领出人规则
        if (tribute.mode === 'single') {
          expect(firstLead).toBe(previous.lastPlace[0]);
        } else {
          const [a, b] = tribute.offerings;
          const valueA = effectiveRankValue(a.card.rank, level);
          const valueB = effectiveRankValue(b.card.rank, level);
          if (valueA > valueB) expect(firstLead).toBe(a.from);
          else if (valueB > valueA) expect(firstLead).toBe(b.from);
          else expect(firstLead).toBe(nextSeat(previous.first));
        }
      }

      const round = new GameRound({ level, roundNumber, hands: deal.hands, firstLead });
      simulate(round);
      const result = checkInvariants(round, level);

      const outcome = result.isDoubleDown
        ? '双下'
        : result.upgrade === 2
          ? '一三名'
          : '一四名';
      summaries.push(
        `第 ${roundNumber} 局（打 ${level}）：${outcome}，${teamLabel(result.winningTeam)} 升 ${result.upgrade} 级 → 下一局打 ${result.nextLevel}；${leadNote}`,
      );

      previous = result;
      level = result.nextLevel;
    }

    console.log(`===== 续局仿真（连续 3 局）=====\n${summaries.join('\n')}`);
    expect(summaries).toHaveLength(3);
    expect(previous).not.toBeNull();
    expect(previous!.roundNumber).toBe(3);
  });
});
