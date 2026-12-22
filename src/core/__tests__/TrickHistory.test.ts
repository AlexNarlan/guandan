import { describe, expect, it } from 'vitest';
import { GameRound } from '../GameRound';
import { lastCompletedTrick, trickSeatEntries } from '../TrickHistory';
import { cards } from './helpers';

describe('TrickHistory：上一轮（已结束牌墩）出牌记录', () => {
  it('首墩进行中（尚无 trickEnd）返回 null', () => {
    const north = cards('S3', 'S4');
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: {
        north,
        east: cards('C3', 'C4'),
        south: cards('D3', 'D4'),
        west: cards('H3', 'H4'),
      },
      firstLead: 'north',
    });
    round.play('north', [north[0]]);
    expect(lastCompletedTrick(round.events)).toBeNull();
  });

  it('汇总最近一墩的赢牌、各家出牌 / 不出，并在下一墩结束后滚动为最新一墩', () => {
    const north = cards('S3', 'S4');
    const east = cards('C3', 'C4');
    const south = cards('D3', 'D4');
    const west = cards('H3', 'H4');
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    // 第一墩：北 单张 3 → 东 不出 → 南 单张 4 → 西 / 北 / 东 依次不出 → 南 赢墩继续领出
    round.play('north', [north[0]]);
    round.pass('east');
    round.play('south', [south[1]]);
    round.pass('west');
    round.pass('north');
    round.pass('east');
    expect(round.currentTurn).toBe('south');

    const firstTrick = lastCompletedTrick(round.events);
    expect(firstTrick).not.toBeNull();
    expect(firstTrick?.leader).toBe('south');
    expect(firstTrick?.jiefeng).toBe(false);
    expect(firstTrick?.winningPlay?.seat).toBe('south');
    expect(firstTrick?.winningPlay?.hand.kind).toBe('single');
    expect(firstTrick?.winningPlay?.cards.map((card) => card.id)).toEqual([south[1].id]);
    expect(firstTrick?.passes).toEqual(['east', 'west', 'north']);

    const firstEntries = trickSeatEntries(firstTrick!);
    expect(firstEntries.map((entry) => entry.seat)).toEqual(['north', 'east', 'south', 'west']);
    expect(firstEntries[0].play?.seat).toBe('north');
    expect(firstEntries[1].passed).toBe(true);
    expect(firstEntries[1].play).toBeNull();
    expect(firstEntries[2].play?.seat).toBe('south');
    expect(firstEntries[3].passed).toBe(true);

    // 第二墩：南 单张 3（出完）→ 西 单张 4 → 北 / 东 依次不出 → 西 赢墩领出
    round.play('south', [south[0]]);
    round.play('west', [west[1]]);
    round.pass('north');
    round.pass('east');
    expect(round.currentTurn).toBe('west');

    const secondTrick = lastCompletedTrick(round.events);
    expect(secondTrick?.winningPlay?.seat).toBe('west');
    expect(secondTrick?.leader).toBe('west');
    expect(secondTrick?.plays.map((play) => play.seat)).toEqual(['south', 'west']);
    expect(secondTrick?.passes).toEqual(['north', 'east']);
  });

  it('最后一手出完牌后其余人全 Pass：标记接风并记录对家接手领出', () => {
    const north = cards('S3');
    const east = cards('C4', 'C5');
    const south = cards('D5', 'D6');
    const west = cards('H6', 'H7');
    const round = new GameRound({
      level: '2',
      roundNumber: 1,
      hands: { north, east, south, west },
      firstLead: 'north',
    });

    round.play('north', [north[0]]);
    round.pass('east');
    round.pass('south');
    round.pass('west');

    const trick = lastCompletedTrick(round.events);
    expect(trick).not.toBeNull();
    expect(trick?.winningPlay?.seat).toBe('north');
    expect(trick?.jiefeng).toBe(true);
    expect(trick?.leader).toBe('south');
  });
});
