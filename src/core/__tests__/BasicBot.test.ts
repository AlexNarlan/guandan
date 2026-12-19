import { describe, expect, it } from 'vitest';
import { BOMB_TIER } from '../types';
import type { Level } from '../types';
import { evaluate } from '../CardEvaluator';
import { formatCards } from '../Deck';
import { GameRound } from '../GameRound';
import { BasicBot, decideBasicBot } from '../BasicBot';
import type { BotContext } from '../BasicBot';
import { cards } from './helpers';

function lastPlayOf(specs: string[], level: Level) {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试数据非法：${specs.join(' ')}`);
  return hand;
}

function context(handSpecs: string[], level: Level, lastPlaySpecs: string[] | null): BotContext {
  return {
    hand: cards(...handSpecs),
    level,
    lastPlay: lastPlaySpecs ? lastPlayOf(lastPlaySpecs, level) : null,
  };
}

describe('BasicBot 领出', () => {
  it('打出手里最小的单张', () => {
    const decision = decideBasicBot(context(['SA', 'S3', 'S9'], '2', null));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') expect(formatCards(decision.cards)).toBe('♠3');
  });

  it('最小点数有对子时优先出对子', () => {
    const decision = decideBasicBot(context(['S3', 'C3', 'S9', 'SK'], '2', null));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      expect(decision.cards).toHaveLength(2);
      expect(decision.cards.every((card) => card.rank === '3')).toBe(true);
    }
  });

  it('对子点数更大时仍出最小单张', () => {
    const decision = decideBasicBot(context(['S3', 'S9', 'C9'], '2', null));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      expect(decision.cards).toHaveLength(1);
      expect(decision.cards[0].rank).toBe('3');
    }
  });

  it('同点数同等条件下不浪费逢人配', () => {
    const decision = decideBasicBot(context(['S3', 'H5'], '5', null));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') expect(formatCards(decision.cards)).toBe('♠3');
  });

  it('手里只剩对子时直接出对子', () => {
    const decision = decideBasicBot(context(['S3', 'C3'], '2', null));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      expect(decision.cards).toHaveLength(2);
      expect(decision.cards.every((card) => card.rank === '3')).toBe(true);
    }
  });

  it('级牌单张按 15 参与比较，不是最小牌', () => {
    // 打 5 时 S5（级牌，值 15）与 A 都大于普通牌，最小的单张是 S3
    const decision = decideBasicBot(context(['S5', 'SA', 'S3'], '5', null));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') expect(formatCards(decision.cards)).toBe('♠3');
  });
});

describe('BasicBot 跟牌（非炸弹）', () => {
  it('用能压过的最小单张', () => {
    const decision = decideBasicBot(context(['S3', 'S9', 'SK', 'SJ'], '2', ['S7']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') expect(formatCards(decision.cards)).toBe('♠9');
  });

  it('手里没有能压过的牌则 Pass', () => {
    const decision = decideBasicBot(context(['S3', 'S9', 'SK'], '2', ['SA']));
    expect(decision).toEqual({ type: 'pass' });
  });

  it('级牌单张可以压过 A（按值 15 比较）', () => {
    const decision = decideBasicBot(context(['S5', 'LJ'], '5', ['SK']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') expect(formatCards(decision.cards)).toBe('♠5');
  });

  it('王对子可以压过对 A', () => {
    const decision = decideBasicBot(context(['LJ', 'LJ', 'S3'], '2', ['SA', 'CA']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('pair');
      expect(hand.value).toBe(16);
    }
  });

  it('跟对子：优先出自然对子，其次才用逢人配补齐', () => {
    // 手里既有对 8 也有单 9 + 逢人配：最小能压过对 6 的是自然对 8，不消耗逢人配
    const decision = decideBasicBot(context(['S8', 'C8', 'S9', 'H5'], '5', ['S6', 'C6']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '5')!;
      expect(hand.kind).toBe('pair');
      expect(hand.value).toBe(8);
      expect(hand.wildAssignments).toHaveLength(0);
    }
  });

  it('跟对子：没有自然大对子时用逢人配补成对子', () => {
    const decision = decideBasicBot(context(['S8', 'H5', 'S3', 'C9'], '5', ['S6', 'C6']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '5')!;
      expect(hand.kind).toBe('pair');
      expect(hand.value).toBe(8);
      expect(hand.wildAssignments).toHaveLength(1);
      expect(hand.wildAssignments[0].asRank).toBe('8');
    }
  });

  it('跟三张：用更大的最小三张', () => {
    const decision = decideBasicBot(context(['S6', 'S6', 'C6', 'S9'], '2', ['S5', 'C5', 'D5']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('triple');
      expect(hand.value).toBe(6);
    }
  });

  it('跟三带二：只比较三张的点数', () => {
    const decision = decideBasicBot(
      context(['S8', 'C8', 'D8', 'S4', 'S4', 'SK'], '2', ['S7', 'C7', 'D7', 'S3', 'C3']),
    );
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('fullHouse');
      expect(hand.value).toBe(8);
    }
  });

  it('跟顺子：用能压过的最小顺子', () => {
    const decision = decideBasicBot(
      context(['S4', 'C5', 'D6', 'S7', 'S8', 'SK'], '2', ['S3', 'H4', 'C5', 'D6', 'S7']),
    );
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('straight');
      expect(hand.value).toBe(8);
    }
  });

  it('跟顺子：用逢人配补成能压过的最小顺子', () => {
    const decision = decideBasicBot(
      context(['S4', 'C5', 'D6', 'S7', 'H2', 'S3'], '2', ['S3', 'H4', 'C5', 'D6', 'S7']),
    );
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('straight');
      expect(hand.value).toBe(8);
      expect(hand.wildAssignments).toHaveLength(1);
      expect(hand.wildAssignments[0].asRank).toBe('8');
    }
  });

  it('跟连对：可用逢人配补齐', () => {
    const decision = decideBasicBot(
      context(['S4', 'C4', 'S5', 'C5', 'S6', 'H2', 'SK'], '2', ['S3', 'C3', 'S4', 'C4', 'S5', 'C5']),
    );
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('consecutivePairs');
      expect(hand.value).toBe(6);
    }
  });

  it('牌型不同不能跟：对子压不了顺子', () => {
    const decision = decideBasicBot(
      context(['S9', 'C9', 'SJ'], '2', ['S3', 'H4', 'C5', 'D6', 'S7']),
    );
    expect(decision).toEqual({ type: 'pass' });
  });
});

describe('BasicBot 跟牌（炸弹策略）', () => {
  it('同牌型压不了时不浪费炸弹，选择 Pass', () => {
    // 对 A 压不过；手里有 4 张 3 的炸弹，但打完还剩 1 张，不划算 → Pass
    const decision = decideBasicBot(context(['S3', 'C3', 'D3', 'H3', 'S5'], '5', ['SA', 'CA']));
    expect(decision).toEqual({ type: 'pass' });
  });

  it('炸弹能一手走完时直接打出', () => {
    const decision = decideBasicBot(context(['S3', 'C3', 'D3', 'H3'], '5', ['SA', 'CA']));
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '5')!;
      expect(hand.kind).toBe('bomb');
      expect(hand.bombTier).toBe(BOMB_TIER.FOUR);
      expect(hand.value).toBe(3);
    }
  });

  it('上一手是炸弹时，用能压过的最小炸弹', () => {
    const decision = decideBasicBot(
      context(
        ['S9', 'C9', 'D9', 'H9', 'S10', 'S10', 'C10', 'C10', 'D10'],
        '2',
        ['S7', 'C7', 'D7', 'H7'],
      ),
    );
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('bomb');
      expect(hand.bombTier).toBe(BOMB_TIER.FOUR);
      expect(hand.value).toBe(9);
    }
  });

  it('跟普通顺子时，不会把 ♠10♠J♠Q♠K♥2 这类同花顺牌组当普通顺子打出', () => {
    // 打 2 时 ♥2 是逢人配；这 5 张最强解释是 10JQKA 同花顺，不能降级成普通顺子跟进
    const decision = decideBasicBot(
      context(['S10', 'SJ', 'SQ', 'SK', 'H2', 'C3'], '2', ['S3', 'H4', 'C5', 'D6', 'S7']),
    );
    // 既没有普通顺子候选，也没有能一次走完的炸弹 → 只能 Pass
    expect(decision).toEqual({ type: 'pass' });
  });

  it('上一手是炸弹但压不过时 Pass', () => {
    const decision = decideBasicBot(
      context(['S3', 'C3', 'D3', 'S4', 'C4', 'D4', 'H4', 'S5'], '2', ['SA', 'SA', 'CA', 'CA']),
    );
    expect(decision).toEqual({ type: 'pass' });
  });

  it('同花顺炸弹可以压过 5 张炸', () => {
    const decision = decideBasicBot(
      context(['S3', 'S4', 'S5', 'S6', 'S7', 'SK'], '2', ['S8', 'S8', 'C8', 'C8', 'D8']),
    );
    expect(decision.type).toBe('play');
    if (decision.type === 'play') {
      const hand = evaluate(decision.cards, '2')!;
      expect(hand.kind).toBe('straightFlush');
    }
  });
});

describe('BasicBot 与 GameRound 集成', () => {
  it('takeTurn 能自动完成自己的回合（出牌与 Pass）', () => {
    const north = cards('LJ');
    const east = cards('S3', 'S4');
    const south = cards('S5', 'S6');
    const west = cards('S7', 'S8');
    const round = new GameRound({
      level: '2',
      hands: { north, east, south, west },
      firstLead: 'north',
    });
    const bot = new BasicBot();

    // 北领出小王并出完 → 头游
    const first = bot.takeTurn(round);
    expect(first.type).toBe('play');
    expect(round.finishedOrder).toEqual(['north']);
    expect(round.currentTurn).toBe('east');

    // 东压不过小王 → Pass
    const second = bot.takeTurn(round);
    expect(second).toEqual({ type: 'pass' });
    expect(round.currentTurn).toBe('south');

    // decide 不修改牌局
    const beforeTurn = round.currentTurn;
    const beforeEvents = round.events.length;
    bot.decide(round);
    expect(round.currentTurn).toBe(beforeTurn);
    expect(round.events.length).toBe(beforeEvents);
  });

  it('用逢人配补成对子压过桌面并一手走完', () => {
    // 打 5：北领出对 6；东手里 S7 + 红桃 5 可组成对 7，压过对 6 且一手走完
    const north = cards('S6', 'C6', 'S9');
    const east = cards('S7', 'H5');
    const south = cards('S3', 'S4');
    const west = cards('S8', 'S9');
    const round = new GameRound({
      level: '5',
      hands: { north, east, south, west },
      firstLead: 'north',
    });
    const bot = new BasicBot();

    const northDecision = bot.takeTurn(round);
    expect(northDecision.type).toBe('play');
    if (northDecision.type === 'play') {
      const led = evaluate(northDecision.cards, '5')!;
      expect(led.kind).toBe('pair');
      expect(led.value).toBe(6);
    }
    expect(round.currentTurn).toBe('east');

    const eastDecision = bot.takeTurn(round);
    expect(eastDecision.type).toBe('play');
    expect(round.handSizeOf('east')).toBe(0);
    expect(round.finishedOrder).toEqual(['east']);
    const played = round.lastValidMove!;
    expect(played.kind).toBe('pair');
    expect(played.value).toBe(7);
    expect(played.wildAssignments.map((assignment) => assignment.asRank)).toEqual(['7']);
  });
});
