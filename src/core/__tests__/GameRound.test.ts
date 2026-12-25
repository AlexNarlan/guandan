import { describe, expect, it } from 'vitest';
import { BOMB_TIER } from '../types';
import { evaluate } from '../CardEvaluator';
import type { Level } from '../types';
import { SEATS, nextSeat, teamOf } from '../Deck';
import {
  GameRound,
  IllegalMoveError,
  advanceLevel,
  advanceTeamLevels,
  applyRoundResultToLevels,
  describeHand,
  determineFirstLead,
  formatLevelStatus,
  formatRoundEvent,
  renderRoundLog,
  selectTributeCard,
} from '../GameRound';
import type { RoundResult } from '../GameRound';
import { cards, parseCard } from './helpers';

/** 捕获非法操作抛出的 IllegalMoveError；若操作成功则直接让测试失败 */
function catchIllegal(action: () => unknown): IllegalMoveError {
  try {
    action();
  } catch (error) {
    if (error instanceof IllegalMoveError) return error;
    throw error;
  }
  throw new Error('预期抛出 IllegalMoveError，但操作成功了');
}

describe('基本流转：领出、压牌、连续 Pass 与墩结束', () => {
  it('完整走通一墩：领出 → 压牌 → 三家 Pass → 出牌权回到最后出牌者', () => {
    const north = cards('S3', 'S9');
    const east = cards('S4', 'S10');
    const south = cards('S5', 'SJ');
    const west = cards('S6', 'SQ');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    expect(round.currentTurn).toBe('north');
    expect(round.lastValidMove).toBeNull();
    expect(round.consecutivePasses).toBe(0);
    expect(round.activeSeats).toEqual(['north', 'east', 'south', 'west']);

    // 北领出单张 3
    const lead = round.play('north', [north[0]]);
    expect(lead.kind).toBe('single');
    expect(lead.value).toBe(3);
    expect(round.lastValidMove).toBe(lead);
    expect(round.lastMoveBy).toBe('north');
    expect(round.currentTurn).toBe('east');
    expect(round.consecutivePasses).toBe(0);
    expect(round.handSizeOf('north')).toBe(1);

    // 东用单张 4 压过
    const beat = round.play('east', [east[0]]);
    expect(beat.kind).toBe('single');
    expect(beat.value).toBe(4);
    expect(round.currentTurn).toBe('south');
    expect(round.lastMoveBy).toBe('east');

    // 南、西、北依次 Pass
    round.pass('south');
    expect(round.consecutivePasses).toBe(1);
    expect(round.currentTurn).toBe('west');
    round.pass('west');
    expect(round.consecutivePasses).toBe(2);
    expect(round.currentTurn).toBe('north');
    round.pass('north');
    // 连续 3 次 Pass → 本墩结束，出牌权回到东
    expect(round.lastValidMove).toBeNull();
    expect(round.lastMoveBy).toBeNull();
    expect(round.consecutivePasses).toBe(0);
    expect(round.currentTurn).toBe('east');
    expect(round.isFinished).toBe(false);

    const trickEnds = round.events.filter((event) => event.type === 'trickEnd');
    expect(trickEnds).toHaveLength(1);
    expect(trickEnds[0]).toMatchObject({ winner: 'east', leader: 'east', jiefeng: false });
  });

  it('出牌校验：拦截 非当前玩家 / 大不过 / 非法牌型 / 领出 Pass / 不在手牌 / 空出牌', () => {
    const north = cards('S9', 'S3');
    const east = cards('S2', 'C4');
    const south = cards('S5', 'S6');
    const west = cards('S7', 'S8');
    const round = new GameRound({
      level: '5',
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    expect(catchIllegal(() => round.play('east', [east[0]])).reason).toBe('notYourTurn');
    expect(catchIllegal(() => round.pass('east')).reason).toBe('notYourTurn');
    expect(catchIllegal(() => round.pass('north')).reason).toBe('mustLead');
    expect(catchIllegal(() => round.play('north', [])).reason).toBe('emptyPlay');
    // 两张不同点数不是对子
    expect(catchIllegal(() => round.play('north', [north[0], north[1]])).reason).toBe('invalidPattern');
    // 出的牌不在自己手里
    expect(catchIllegal(() => round.play('north', [east[0]])).reason).toBe('cardsNotInHand');
    // 重复使用同一张牌
    expect(catchIllegal(() => round.play('north', [north[0], north[0]])).reason).toBe('cardsNotInHand');

    // 合法领出单张 3
    round.play('north', [north[1]]);
    // 东用单张 2 压不过 3
    const error = catchIllegal(() => round.play('east', [east[0]]));
    expect(error.reason).toBe('cannotBeat');
    // validatePlay 只校验不修改状态
    const validation = round.validatePlay('east', [east[0]]);
    expect(validation).toMatchObject({ ok: false, reason: 'cannotBeat' });
    expect(round.currentTurn).toBe('east');
    expect(round.handSizeOf('east')).toBe(2);

    // 东用单张 4 合法压过
    const beat = round.play('east', [east[1]]);
    expect(beat.value).toBe(4);
    expect(round.lastValidMove).toBe(beat);
    expect(round.handSizeOf('east')).toBe(1);
  });

  it('validatePlay 对合法出牌返回采用的最强解释', () => {
    const north = cards('S7', 'H5');
    const east = cards('S3', 'S4');
    const south = cards('S5', 'S6');
    const west = cards('S8', 'S9');
    const round = new GameRound({ level: '5', hands: { north, east, south, west }, firstLead: 'north' });
    const validation = round.validatePlay('north', [north[0], north[1]]);
    expect(validation.ok).toBe(true);
    if (validation.ok) {
      expect(validation.hand.kind).toBe('pair');
      expect(validation.hand.value).toBe(7);
      expect(validation.hand.wildAssignments).toHaveLength(1);
    }
    // 校验不产生任何状态变化
    expect(round.handSizeOf('north')).toBe(2);
    expect(round.events).toHaveLength(0);
  });
});

describe('接风（出完牌者的对家接手领出）', () => {
  it('出完最后一张手牌后其余三家全部 Pass：出牌权交给对家', () => {
    const north = cards('LJ');
    const east = cards('S3', 'S4');
    const south = cards('S6', 'S7');
    const west = cards('S8', 'S9');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    round.play('north', [north[0]]); // 北出小王并走完，成为头游
    expect(round.finishedOrder).toEqual(['north']);
    expect(round.isFinished).toBe(false);
    expect(round.currentTurn).toBe('east');

    // 已出完的玩家不能再操作
    expect(catchIllegal(() => round.play('north', [])).reason).toBe('playerFinished');
    expect(catchIllegal(() => round.pass('north')).reason).toBe('playerFinished');

    round.pass('east');
    expect(round.currentTurn).toBe('south');
    round.pass('south');
    expect(round.currentTurn).toBe('west');
    round.pass('west');

    // 三家全部 Pass → 北的对家（南）接风领出
    expect(round.currentTurn).toBe('south');
    expect(round.lastValidMove).toBeNull();
    expect(round.consecutivePasses).toBe(0);
    const jiefengEvent = round.events.find((event) => event.type === 'trickEnd');
    expect(jiefengEvent).toMatchObject({ winner: 'north', leader: 'south', jiefeng: true });
    expect(round.activeSeats).toEqual(['east', 'south', 'west']);

    // 接风后南可以正常领出
    const lead = round.play('south', [south[0]]);
    expect(lead.kind).toBe('single');
    expect(lead.value).toBe(6);
    expect(round.currentTurn).toBe('west');
  });

  it('出完牌后被别人压住则不触发接风，按正常顺序继续', () => {
    const north = cards('S5');
    const east = cards('S7', 'S8');
    const south = cards('S9', 'S10');
    const west = cards('S3', 'S4');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    round.play('north', [north[0]]); // 北出单张 5 走完，头游
    const beat = round.play('east', [east[0]]); // 东用单张 7 压住
    expect(beat.value).toBe(7);
    expect(round.lastMoveBy).toBe('east');

    round.pass('south');
    expect(round.consecutivePasses).toBe(1);
    round.pass('west');
    // 在场 3 人（东、南、西），最后出牌者东未走完 → 其余 2 人 Pass 即结束本墩，东继续领出
    expect(round.currentTurn).toBe('east');
    expect(round.lastValidMove).toBeNull();
    const trickEnds = round.events.filter((event) => event.type === 'trickEnd');
    expect(trickEnds).toHaveLength(1);
    expect(trickEnds[0]).toMatchObject({ winner: 'east', leader: 'east', jiefeng: false });
  });
});

describe('提前终止与升级结算', () => {
  it('双下：头游二游同队立即结束，胜方升 3 级，败方两人并列末游', () => {
    const north = cards('LJ');
    const east = cards('S3', 'S4');
    const south = cards('BJ');
    const west = cards('S5', 'S6');
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    round.play('north', [north[0]]); // 北出小王走完，头游
    expect(round.finishedOrder).toEqual(['north']);
    round.pass('east');
    expect(round.currentTurn).toBe('south');

    round.play('south', [south[0]]); // 南出大王压过并走完，二游；与头游同队 → 双下立即结束
    expect(round.isFinished).toBe(true);
    expect(round.finishedOrder).toEqual(['north', 'south']);

    const result = round.result!;
    expect(result).toMatchObject({
      roundNumber: 1,
      levelPlayed: '2',
      first: 'north',
      second: 'south',
      third: null,
      fourth: null,
      winningTeam: 'northSouth',
      upgrade: 3,
      isDoubleDown: true,
      nextLevel: '5',
      passedA: false,
      tributeModeForNextRound: 'double',
    });
    expect(result.lastPlace).toEqual(['east', 'west']);
    expect(result.finishingOrder).toEqual(['north', 'south']);
    // 败方两人手牌未出完
    expect(round.handSizeOf('east')).toBe(2);
    expect(round.handSizeOf('west')).toBe(2);
    // 结束后不能再操作
    expect(catchIllegal(() => round.play('west', [west[0]])).reason).toBe('roundFinished');
    expect(catchIllegal(() => round.pass('west')).reason).toBe('roundFinished');
  });

  it('一三名：头游三游同队升 2 级，剩余玩家自动末游并立即结束', () => {
    const north = cards('LJ');
    const east = cards('BJ');
    const south = cards('S5');
    const west = cards('S4', 'S6');
    const round = new GameRound({
      level: '3',
      roundNumber: 2,
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    round.play('north', [north[0]]); // 北头游
    expect(round.currentTurn).toBe('east');
    round.play('east', [east[0]]); // 东用大王压过并走完，二游（不同队）→ 牌局继续
    expect(round.finishedOrder).toEqual(['north', 'east']);
    expect(round.isFinished).toBe(false);
    expect(round.currentTurn).toBe('south');

    round.pass('south');
    round.pass('west'); // 全场 Pass → 东的对家（西）接风
    expect(round.currentTurn).toBe('west');
    expect(round.lastValidMove).toBeNull();

    round.play('west', [west[0]]); // 西领出单张 4
    expect(round.currentTurn).toBe('south');
    round.play('south', [south[0]]); // 南用单张 5 压过并走完，三游
    expect(round.isFinished).toBe(true);

    const result = round.result!;
    expect(result).toMatchObject({
      roundNumber: 2,
      levelPlayed: '3',
      first: 'north',
      second: 'east',
      third: 'south',
      fourth: 'west',
      winningTeam: 'northSouth',
      upgrade: 2,
      isDoubleDown: false,
      nextLevel: '5',
      passedA: false,
      tributeModeForNextRound: 'single',
    });
    expect(result.lastPlace).toEqual(['west']);
    expect(result.finishingOrder).toEqual(['north', 'east', 'south']);
    expect(round.handSizeOf('west')).toBe(1);
    expect(round.handSizeOf('south')).toBe(0);
  });

  it('一四名：头游与末游同队升 1 级', () => {
    const north = cards('LJ');
    const east = cards('BJ');
    const south = cards('S6', 'S7');
    const west = cards('S4');
    const round = new GameRound({
      level: 'K',
      roundNumber: 3,
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    round.play('north', [north[0]]);
    round.play('east', [east[0]]);
    round.pass('south');
    round.pass('west');
    expect(round.currentTurn).toBe('west'); // 接风
    round.play('west', [west[0]]); // 西出完成为三游，牌局立刻结束，南自动末游

    expect(round.isFinished).toBe(true);
    const result = round.result!;
    expect(result).toMatchObject({
      first: 'north',
      second: 'east',
      third: 'west',
      fourth: 'south',
      winningTeam: 'northSouth',
      upgrade: 1,
      isDoubleDown: false,
      nextLevel: 'A',
      passedA: false,
      tributeModeForNextRound: 'single',
    });
    expect(result.lastPlace).toEqual(['south']);
    expect(result.finishingOrder).toEqual(['north', 'east', 'west']);
  });
});

describe('逢人配在牌局中的出牌解释', () => {
  /** 东领出三带二 222 带 KK（点数 2），南、西 Pass，轮到北 */
  function setupMultiInterpretRound() {
    const north = cards('S3', 'C3', 'D3', 'H5', 'H5');
    const east = cards('S2', 'C2', 'D2', 'SK', 'CK', 'D6');
    const south = cards('S8', 'S9', 'D10');
    const west = cards('S10', 'SJ', 'DQ');
    const round = new GameRound({
      level: '5',
      hands: { north, east, south, west },
      firstLead: 'east',
    });
    const led = round.play('east', [east[0], east[1], east[2], east[3], east[4]]);
    expect(led.kind).toBe('fullHouse');
    expect(led.value).toBe(2);
    round.pass('south');
    round.pass('west');
    expect(round.currentTurn).toBe('north');
    return { round, north };
  }

  it('禁止炸弹降级：3 3 3 + 两张红桃 5 跟牌时只能作 5 张 3 炸弹，不能降级为三带二', () => {
    const { round, north } = setupMultiInterpretRound();
    const played = round.play('north', [north[0], north[1], north[2], north[3], north[4]]);
    expect(played.kind).toBe('bomb');
    expect(played.bombTier).toBe(BOMB_TIER.FIVE);
    expect(played.value).toBe(3);
    expect(played.wildAssignments.map((assignment) => assignment.asRank)).toEqual(['3', '3']);
  });

  it('禁止炸弹降级：构成同花顺的牌组不能通过 PlayOptions.kind 强制按普通牌型打出', () => {
    const { round, north } = setupMultiInterpretRound();
    expect(
      catchIllegal(() =>
        round.play('north', [north[0], north[1], north[2], north[3], north[4]], {
          kind: 'fullHouse',
        }),
      ).reason,
    ).toBe('invalidPattern');
    // 强制指定炸弹解释仍然合法
    const played = round.play('north', [north[0], north[1], north[2], north[3], north[4]], {
      kind: 'bomb',
    });
    expect(played.kind).toBe('bomb');
  });

  it('开局西家出 顺子 顶 7，北家手握 ♠10♠J♠Q♠K♥2 时绝不会将其当普通顺子打出', () => {
    const north = cards('S10', 'SJ', 'SQ', 'SK', 'H2', 'C9');
    const east = cards('C3', 'C4');
    const south = cards('D3', 'D4');
    const west = cards('S3', 'H4', 'C5', 'D6', 'S7', 'D9');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'west',
    });

    // 西家领出普通顺子 34567（顶 7）
    const led = round.play('west', west.slice(0, 5));
    expect(led.kind).toBe('straight');
    expect(led.value).toBe(7);
    expect(round.currentTurn).toBe('north');

    const flushCards = north.slice(0, 5);
    // 不能强制降级为普通顺子
    const validation = round.validatePlay('north', flushCards, { kind: 'straight' });
    expect(validation).toMatchObject({ ok: false, reason: 'invalidPattern' });

    // 实际打出时永远按最大的 10JQKA 同花顺炸弹解释
    const played = round.play('north', flushCards);
    expect(played.kind).toBe('straightFlush');
    expect(played.bombTier).toBe(BOMB_TIER.STRAIGHT_FLUSH);
    expect(played.value).toBe(14);
    expect(played.mainRank).toBe('A');
  });

  it('同牌型多种逢人配替换时向上取最大有效点数（跟牌也取最大而非最弱）', () => {
    // 上一手：顺子 23456（顶 6）；北家 4 5 6 7 + 红桃 5 可作 34567(顶 7) 或 45678(顶 8)，都能压过
    const north = cards('S4', 'C5', 'D6', 'S7', 'H5', 'C9');
    const east = cards('C8', 'C10');
    const south = cards('D8', 'D10');
    const west = cards('S2', 'H3', 'C4', 'D5', 'S6', 'D9');
    const round = new GameRound({
      level: '5',
      hands: { north, east, south, west },
      firstLead: 'west',
    });
    // 西领出 23456 普通顺子（顶 6）
    expect(round.play('west', west.slice(0, 5)).value).toBe(6);
    // 北家 4567 + 逢人配：向上取最大有效点数 8（45678），而不是最弱的 7（34567）
    const played = round.play('north', north.slice(0, 5));
    expect(played.kind).toBe('straight');
    expect(played.value).toBe(8);
    expect(played.mainRank).toBe('8');
    expect(played.wildAssignments[0]).toMatchObject({ asRank: '8' });
  });

  it('可用 PlayOptions.kind 强制指定牌型解释（如按炸弹打出）', () => {
    const { round, north } = setupMultiInterpretRound();
    const played = round.play('north', [north[0], north[1], north[2], north[3], north[4]], {
      kind: 'bomb',
    });
    expect(played.kind).toBe('bomb');
    expect(played.bombTier).toBe(BOMB_TIER.FIVE);
    expect(played.value).toBe(3);

    // 指定不存在的解释会被拦截
    const { round: round2, north: north2 } = setupMultiInterpretRound();
    expect(
      catchIllegal(() =>
        round2.play('north', [north2[0], north2[1], north2[2], north2[3], north2[4]], {
          kind: 'straight',
        }),
      ).reason,
    ).toBe('invalidPattern');
  });

  it('领出逢人配组合取最强解释，跟牌时按桌面牌型选择可用解释', () => {
    const north = cards('S7', 'H5', 'S2');
    const east = cards('S8', 'C8', 'D4');
    const south = cards('S9', 'C9', 'D10');
    const west = cards('S3', 'C3', 'D6');
    const round = new GameRound({
      level: '5',
      hands: { north, east, south, west },
      firstLead: 'north',
    });
    // 北领出 S7 + 红桃 5 → 对子 7
    const lead = round.play('north', [north[0], north[1]]);
    expect(lead.kind).toBe('pair');
    expect(lead.value).toBe(7);
    expect(lead.wildAssignments[0]).toMatchObject({ asRank: '7', asSuit: null });
    // 东用对 8 压过，南用对 9 压过
    expect(round.play('east', [east[0], east[1]]).value).toBe(8);
    expect(round.play('south', [south[0], south[1]]).value).toBe(9);
    // 西只有对 3，压不过 → Pass；北只剩 S2 → Pass；东只剩 D4 → Pass → 墩结束，南领出
    round.pass('west');
    round.pass('north');
    round.pass('east');
    expect(round.currentTurn).toBe('south');
    expect(round.lastValidMove).toBeNull();
  });
});

describe('级数推进与贡牌', () => {
  it('advanceLevel：按升级数推进；打 A 需搭档非末游（升级数 ≥ 2）才算过 A', () => {
    expect(advanceLevel('2', 1)).toEqual({ level: '3', passedA: false });
    expect(advanceLevel('2', 3)).toEqual({ level: '5', passedA: false });
    expect(advanceLevel('10', 2)).toEqual({ level: 'Q', passedA: false });
    expect(advanceLevel('K', 1)).toEqual({ level: 'A', passedA: false });
    // 打 A：一四名（+1，搭档末游）不能过 A → 留在 A；一三名/双下（+2/+3）才过 A
    expect(advanceLevel('A', 1)).toEqual({ level: 'A', passedA: false });
    expect(advanceLevel('A', 2)).toEqual({ level: 'A', passedA: true });
    expect(advanceLevel('A', 3)).toEqual({ level: 'A', passedA: true });
    // 在 Q 或 K 升级抵达 / 跨过 A 都停在 A 且未过 A，必须实打一局打 A 并达成「搭档非末游」才算过 A
    expect(advanceLevel('Q', 3)).toEqual({ level: 'A', passedA: false });
    expect(advanceLevel('K', 3)).toEqual({ level: 'A', passedA: false });
  });

  it('过 A 规则：在 K 升级跨过 A 只停在 A 且未过 A；本局打 A 并获胜才算过 A', () => {
    const deal = (level: Level) => {
      const north = cards('LJ');
      const east = cards('S3', 'S4');
      const south = cards('BJ');
      const west = cards('S5', 'S6');
      const round = new GameRound({
        level,
        roundNumber: 1,
        hands: { north, east, south, west },
        firstLead: 'north',
      });
      round.play('north', [north[0]]);
      round.pass('east');
      round.play('south', [south[0]]);
      return round.result!;
    };

    const fromKing = deal('K');
    expect(fromKing.nextLevel).toBe('A');
    expect(fromKing.passedA).toBe(false);

    const atAce = deal('A');
    expect(atAce.nextLevel).toBe('A');
    expect(atAce.passedA).toBe(true);
  });

  it('selectTributeCard：取除红桃级牌外牌面最大的牌', () => {
    expect(selectTributeCard(cards('S3', 'SA', 'H5', 'SK'), '5')!.rank).toBe('A');
    // 打 5 时级牌 5 牌面最大，且逢人配不能被选中
    expect(selectTributeCard(cards('S3', 'S5', 'H5', 'S4'), '5')!.rank).toBe('5');
    expect(selectTributeCard(cards('S3', 'BJ', 'LJ'), '5')!.rank).toBe('bigJoker');
    expect(selectTributeCard(cards('S3', 'H5'), '5')!.rank).toBe('3');
    expect(selectTributeCard(cards('H5', 'H5'), '5')).toBeNull();
  });
});

describe('双队独立级数制：南北与东西各自维护当前级数', () => {
  it('南北打 3、东西打 2：东西双下升 3 级 → 东西 2→5，南北仍为 3，下一局全桌打 5', () => {
    const north = cards('S4', 'S5');
    const east = cards('S9');
    const south = cards('S6');
    const west = cards('S10');
    const round = new GameRound({
      level: '3',
      roundNumber: 4,
      hands: { north, east, south, west },
      firstLead: 'east',
      teamLevels: { northSouth: '3', eastWest: '2' },
    });
    expect(round.teamLevels).toEqual({ northSouth: '3', eastWest: '2' });

    round.play('east', [east[0]]); // 东出 9 走完，头游
    round.pass('south');
    round.play('west', [west[0]]); // 西出 10 压过并走完 → 东西双下
    expect(round.isFinished).toBe(true);

    const result = round.result!;
    expect(result.winningTeam).toBe('eastWest');
    expect(result.upgrade).toBe(3);
    expect(result.levelPlayed).toBe('3');
    // 关键回归：只按胜方（东西队）自己的级数 2 起算，2 + 3 = 5；南北队仍停留在 3
    expect(result.winnerLevelBefore).toBe('2');
    expect(result.nextLevel).toBe('5');
    expect(result.teamLevelsAfter).toEqual({ northSouth: '3', eastWest: '5' });
    expect(result.passedA).toBe(false);
    expect(formatLevelStatus(result.teamLevelsAfter, result.nextLevel)).toBe(
      '南北: 打3 | 东西: 打5 · 本局打 5',
    );

    // 下一局全桌主牌切换为胜方东西队的 5；之后南北若升级则按南北自己的级数推进
    const nextAdvance = applyRoundResultToLevels(result.teamLevelsAfter, {
      winningTeam: 'northSouth',
      upgrade: 2,
    });
    expect(nextAdvance.teamLevels).toEqual({ northSouth: '5', eastWest: '5' });
    expect(nextAdvance.activeLevel).toBe('5');
  });

  it('advanceTeamLevels：只推进胜方级数，败方不变；跨过 A 记为过 A', () => {
    const ewWin = advanceTeamLevels({ northSouth: '3', eastWest: '2' }, 'eastWest', 3);
    expect(ewWin.teamLevels).toEqual({ northSouth: '3', eastWest: '5' });
    expect(ewWin.activeLevel).toBe('5');
    expect(ewWin.passedA).toBe(false);

    const nsWin = advanceTeamLevels({ northSouth: 'K', eastWest: '5' }, 'northSouth', 2);
    expect(nsWin.teamLevels).toEqual({ northSouth: 'A', eastWest: '5' });
    expect(nsWin.activeLevel).toBe('A');
    // 从 K 升到 A 只是抵达 A，尚未真正过 A
    expect(nsWin.passedA).toBe(false);

    // 单贡模式（一四名）只升 1 级，同样只影响胜方
    // 打 A 时 +1（搭档末游）不能过 A → passedA=false，仍留在 A
    const oneUp = advanceTeamLevels({ northSouth: '5', eastWest: 'A' }, 'eastWest', 1);
    expect(oneUp.teamLevels).toEqual({ northSouth: '5', eastWest: 'A' });
    expect(oneUp.activeLevel).toBe('A');
    expect(oneUp.passedA).toBe(false);

    // 打 A 时 +2/+3（搭档非末游）才过 A
    const twoUp = advanceTeamLevels({ northSouth: '5', eastWest: 'A' }, 'eastWest', 2, 'A');
    expect(twoUp.passedA).toBe(true);
    const threeUp = advanceTeamLevels({ northSouth: '5', eastWest: 'A' }, 'eastWest', 3, 'A');
    expect(threeUp.passedA).toBe(true);

    // 跨队 A 局：本局打的是南北的 A（activeLevel=A，南北级数为 A，东西级数为 5），东西获胜
    // → 东西是打「对手的 A 局」，不算东西自己过 A（原实现只看 playedLevel 会误判为过 A）
    const crossTeam = advanceTeamLevels({ northSouth: 'A', eastWest: '5' }, 'eastWest', 3, 'A');
    expect(crossTeam.teamLevels).toEqual({ northSouth: 'A', eastWest: '8' });
    expect(crossTeam.activeLevel).toBe('8');
    expect(crossTeam.passedA).toBe(false);

    // 反过来：南北自己的 A 局，南北 +1（搭档末游）不过 A、+2 过 A
    expect(advanceTeamLevels({ northSouth: 'A', eastWest: '5' }, 'northSouth', 1, 'A').passedA).toBe(false);
    expect(advanceTeamLevels({ northSouth: 'A', eastWest: '5' }, 'northSouth', 2, 'A').passedA).toBe(true);
  });
});

function makeResult(
  overrides: Partial<RoundResult> & Pick<RoundResult, 'first' | 'second' | 'lastPlace'>,
): RoundResult {
  const winningTeam = overrides.winningTeam ?? teamOf(overrides.first);
  return {
    roundNumber: 1,
    levelPlayed: '2',
    third: null,
    fourth: null,
    finishingOrder: [overrides.first, overrides.second],
    winningTeam,
    upgrade: 3,
    isDoubleDown: true,
    winnerLevelBefore: '2',
    nextLevel: '5',
    teamLevelsAfter: {
      northSouth: winningTeam === 'northSouth' ? '5' : '2',
      eastWest: winningTeam === 'eastWest' ? '5' : '2',
    },
    passedA: false,
    tributeModeForNextRound: 'double',
    ...overrides,
  };
}

describe('续局：首轮领出人判定', () => {
  it('首局：明牌持有者先出；缺少明牌持有者时报错', () => {
    expect(determineFirstLead({ roundNumber: 1, level: '2', markedCardOwner: 'west' })).toBe('west');
    expect(() => determineFirstLead({ roundNumber: 1, level: '2' })).toThrow();
    expect(determineFirstLead({ roundNumber: 1, level: '5', markedCardOwner: 'east' })).toBe('east');
  });

  it('抗贡：上一局头游先出', () => {
    const previous = makeResult({ first: 'north', second: 'south', lastPlace: ['east', 'west'] });
    expect(
      determineFirstLead({
        roundNumber: 2,
        level: '5',
        previousResult: previous,
        tribute: { resisted: true, mode: 'double', offerings: [] },
      }),
    ).toBe('north');
    // 缺省进贡信息视为无进贡（头游先出）
    expect(determineFirstLead({ roundNumber: 2, level: '5', previousResult: previous })).toBe('north');
  });

  it('单贡：进贡者（末游）先出', () => {
    const previous = makeResult({
      first: 'north',
      second: 'east',
      third: 'south',
      fourth: 'west',
      finishingOrder: ['north', 'east', 'south'],
      lastPlace: ['west'],
      isDoubleDown: false,
      upgrade: 2,
      tributeModeForNextRound: 'single',
    });
    const lead = determineFirstLead({
      roundNumber: 2,
      level: '5',
      previousResult: previous,
      tribute: {
        resisted: false,
        mode: 'single',
        offerings: [{ from: 'west', card: parseCard('SA') }],
      },
    });
    expect(lead).toBe('west');
  });

  it('双贡：进贡牌面大者先出；点数相同则头游下家先出', () => {
    const previous = makeResult({ first: 'north', second: 'south', lastPlace: ['east', 'west'] });

    // 东进贡大王，西进贡 A → 东先出
    expect(
      determineFirstLead({
        roundNumber: 2,
        level: '3',
        previousResult: previous,
        tribute: {
          resisted: false,
          mode: 'double',
          offerings: [
            { from: 'east', card: parseCard('BJ') },
            { from: 'west', card: parseCard('SA') },
          ],
        },
      }),
    ).toBe('east');

    // 西进贡小王，东进贡 A → 西先出
    expect(
      determineFirstLead({
        roundNumber: 2,
        level: '3',
        previousResult: previous,
        tribute: {
          resisted: false,
          mode: 'double',
          offerings: [
            { from: 'east', card: parseCard('SA') },
            { from: 'west', card: parseCard('LJ') },
          ],
        },
      }),
    ).toBe('west');

    // 两张进贡牌点数相同（都是 A）→ 头游（北）的下家（东）先出
    expect(
      determineFirstLead({
        roundNumber: 2,
        level: '3',
        previousResult: previous,
        tribute: {
          resisted: false,
          mode: 'double',
          offerings: [
            { from: 'west', card: parseCard('CA') },
            { from: 'east', card: parseCard('SA') },
          ],
        },
      }),
    ).toBe(nextSeat('north'));
  });

  it('进贡信息与上一局结果不匹配时报错', () => {
    const double = makeResult({ first: 'north', second: 'south', lastPlace: ['east', 'west'] });
    const single = makeResult({
      first: 'north',
      second: 'east',
      third: 'south',
      fourth: 'west',
      finishingOrder: ['north', 'east', 'south'],
      lastPlace: ['west'],
      isDoubleDown: false,
      upgrade: 2,
      tributeModeForNextRound: 'single',
    });

    // 双贡只有 1 条进贡记录
    expect(() =>
      determineFirstLead({
        roundNumber: 2,
        level: '5',
        previousResult: double,
        tribute: {
          resisted: false,
          mode: 'double',
          offerings: [{ from: 'east', card: parseCard('SA') }],
        },
      }),
    ).toThrow();
    // 单贡给了 2 条记录
    expect(() =>
      determineFirstLead({
        roundNumber: 2,
        level: '5',
        previousResult: single,
        tribute: {
          resisted: false,
          mode: 'single',
          offerings: [
            { from: 'west', card: parseCard('SA') },
            { from: 'east', card: parseCard('SK') },
          ],
        },
      }),
    ).toThrow();
    // 进贡者不是败方玩家
    expect(() =>
      determineFirstLead({
        roundNumber: 2,
        level: '5',
        previousResult: double,
        tribute: {
          resisted: false,
          mode: 'double',
          offerings: [
            { from: 'north', card: parseCard('SA') },
            { from: 'west', card: parseCard('SK') },
          ],
        },
      }),
    ).toThrow();
    // 单贡进贡者不是末游
    expect(() =>
      determineFirstLead({
        roundNumber: 2,
        level: '5',
        previousResult: single,
        tribute: {
          resisted: false,
          mode: 'single',
          offerings: [{ from: 'south', card: parseCard('SA') }],
        },
      }),
    ).toThrow();
  });
});

function roundHand(specs: string[], level: Level) {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试数据非法：${specs.join(' ')}`);
  return hand;
}

describe('事件日志格式化', () => {
  it('双下牌局的日志包含领出、Pass、名次、升级与下一局级数', () => {
    const north = cards('LJ');
    const east = cards('S3', 'S4');
    const south = cards('BJ');
    const west = cards('S5', 'S6');
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: { north, east, south, west },
      firstLead: 'north',
    });
    round.play('north', [north[0]]);
    round.pass('east');
    round.play('south', [south[0]]);

    const lines = round.events.map(formatRoundEvent);
    const text = renderRoundLog(round.events);
    expect(lines[0]).toContain('北 领出 单张 小王');
    expect(text).toContain('东 Pass');
    expect(text).toContain('成为头游');
    expect(text).toContain('成为二游');
    expect(text).toContain('头游 北、二游 南（双下），败方 东、西 并列末游');
    expect(text).toContain('南北队 升 3 级');
    expect(text).toContain('下一局打 5');
  });

  it('describeHand 覆盖各类牌型的可读描述', () => {
    const level: Level = '5';
    expect(describeHand(roundHand(['S5'], level))).toBe('单张 5');
    expect(describeHand(roundHand(['LJ'], level))).toBe('单张 小王');
    expect(describeHand(roundHand(['S7', 'C7'], level))).toBe('对子 7');
    expect(describeHand(roundHand(['S7', 'C7', 'D7'], level))).toBe('三张 7');
    expect(describeHand(roundHand(['S7', 'C7', 'D7', 'S8', 'C8'], level))).toBe('三带二 带 7');
    expect(describeHand(roundHand(['S3', 'H4', 'C5', 'D6', 'S7'], level))).toBe('顺子 顶 7');
    expect(describeHand(roundHand(['S3', 'C3', 'S4', 'C4', 'S5', 'C5'], level))).toBe('连对 顶 5');
    expect(describeHand(roundHand(['S3', 'C3', 'D3', 'S4', 'C4', 'D4'], level))).toBe('钢板 顶 4');
    expect(describeHand(roundHand(['S7', 'C7', 'D7', 'H7'], level))).toBe('4 张炸 7');
    expect(describeHand(roundHand(['S3', 'S4', 'S5', 'S6', 'S7'], level))).toBe('同花顺 顶 7');
    expect(describeHand(roundHand(['LJ', 'LJ', 'BJ', 'BJ'], level))).toBe('天王炸');
  });

  it('renderRoundLog 每行对应一条事件，座位列表完整', () => {
    const north = cards('LJ');
    const east = cards('S3');
    const south = cards('S4');
    const west = cards('S5');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'north',
    });
    round.play('north', [north[0]]);
    const lines = renderRoundLog(round.events).split('\n');
    expect(lines).toHaveLength(round.events.length);
    expect(SEATS).toHaveLength(4);
  });
});

describe('GameRound.clone（反事实分叉）', () => {
  it('克隆未结束对局的完整状态，分叉后独立继续且结算一致', () => {
    const north = cards('S3');
    const east = cards('S4');
    const south = cards('S5');
    const west = cards('S6');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'north',
    });
    round.play('north', [north[0]]); // 北出完，进入接风相关状态
    round.pass('east');
    const clone = round.clone();
    expect(clone.currentTurn).toBe(round.currentTurn);
    expect(clone.lastValidMove?.kind).toBe(round.lastValidMove?.kind);
    expect(clone.consecutivePasses).toBe(round.consecutivePasses);
    expect(clone.finishedOrder).toEqual(round.finishedOrder);

    // 两局各自继续相同动作：南、西全 Pass → 南接风领出并出完 → 南北双下
    round.pass('south');
    round.pass('west');
    clone.pass('south');
    clone.pass('west');
    expect(round.currentTurn).toBe('south');
    expect(clone.currentTurn).toBe('south');
    round.play('south', [south[0]]);
    clone.play('south', [south[0]]);
    expect(clone.result).toEqual(round.result);
    expect(round.result?.winningTeam).toBe('northSouth');
    expect(round.result?.upgrade).toBe(3);
  });
});

