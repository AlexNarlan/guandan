import { describe, expect, it } from 'vitest';
import { GameRound } from '../GameRound';
import {
  buildRoundExport,
  collectRoundExport,
  formatExportTimestamp,
  formatRoundExportJson,
  formatRoundExportText,
  roundExportFileName,
} from '../RoundExport';
import type { RoundExportData } from '../RoundExport';
import { cards } from './helpers';

const EXPORTED_AT = new Date(2026, 11, 22, 10, 30, 0);

/** 双下提前结束的一局：北 单张 3 出完（头游）→ 东 不出 → 南 单张 5 出完（二游，同队双下） */
function finishedDoubleDownRound(): GameRound {
  const north = cards('S3');
  const east = cards('C4', 'C5');
  const south = cards('D5');
  const west = cards('H6', 'H7');
  const round = new GameRound({
    level: '2',
    roundNumber: 1,
    hands: { north, east, south, west },
    firstLead: 'north',
    teamLevels: { northSouth: '2', eastWest: '2' },
  });
  round.play('north', [north[0]]);
  round.pass('east');
  round.play('south', [south[0]]);
  return round;
}

describe('RoundExport：牌局出牌记录导出（文本 + JSON）', () => {
  it('文件名与时间戳格式', () => {
    expect(roundExportFileName(1)).toBe('guandan-round-1.txt');
    expect(roundExportFileName(12)).toBe('guandan-round-12.txt');
    expect(formatExportTimestamp(EXPORTED_AT)).toBe('2026-12-22 10:30:00');
  });

  it('collectRoundExport：四家座位、事件流水与结算结果完整入档', () => {
    const round = finishedDoubleDownRound();
    expect(round.result?.isDoubleDown).toBe(true);

    const data = collectRoundExport({
      roundNumber: 1,
      level: '2',
      teamLevels: { northSouth: '2', eastWest: '2' },
      events: round.events,
      result: round.result,
      handCounts: {
        north: round.handSizeOf('north'),
        east: round.handSizeOf('east'),
        south: round.handSizeOf('south'),
        west: round.handSizeOf('west'),
      },
      exportedAt: EXPORTED_AT,
    });

    expect(data.format).toBe('guandan-round-export');
    expect(data.exportedAt).toBe('2026-12-22 10:30:00');
    expect(data.roundNumber).toBe(1);
    expect(data.level).toBe('2');

    // 四家座位：北 / 东 / 南 / 西，南家为「你」，其余为 AI
    expect(data.seats.map((seat) => seat.label)).toEqual(['北', '东', '南', '西']);
    expect(data.seats.map((seat) => seat.player)).toEqual(['AI', 'AI', '你', 'AI']);
    expect(data.seats.map((seat) => seat.team)).toEqual([
      '南北队',
      '东西队',
      '南北队',
      '东西队',
    ]);
    expect(data.seats.map((seat) => seat.remaining)).toEqual([0, 2, 0, 2]);

    // 事件流水：出牌（牌面 + 牌型 + 剩余张数 + 领出标记）/ Pass / 完牌 / 结算
    expect(data.events.length).toBe(round.events.length);
    const firstPlay = data.events[0];
    expect(firstPlay.type).toBe('play');
    expect(firstPlay.seat).toBe('北');
    expect(firstPlay.player).toBe('AI');
    expect(firstPlay.pattern).toBe('单张 3');
    expect(firstPlay.cards).toBe('♠3');
    expect(firstPlay.leading).toBe(true);
    expect(firstPlay.remaining).toBe(0);
    expect(firstPlay.text).toContain('领出');

    const passEvent = data.events.find((event) => event.type === 'pass');
    expect(passEvent?.seat).toBe('东');
    expect(passEvent?.text).toContain('Pass');

    const finishes = data.events.filter((event) => event.type === 'finish');
    expect(finishes.map((event) => event.positionLabel)).toEqual(['头游', '二游']);

    const lastEvent = data.events[data.events.length - 1];
    expect(lastEvent.type).toBe('roundEnd');
    expect(lastEvent.text).toContain('本局结束');

    expect(data.result?.winningTeam).toBe('northSouth');
    expect(data.result?.upgrade).toBe(3);
    expect(data.result?.nextLevel).toBe('5');
  });

  it('导出文本：表头信息 + 可读流水账 + 结算说明，文件尾部附带可解析的完整 JSON', () => {
    const round = finishedDoubleDownRound();
    const input = {
      roundNumber: 1,
      level: '2' as const,
      teamLevels: { northSouth: '2' as const, eastWest: '2' as const },
      events: round.events,
      result: round.result,
      handCounts: { north: 0, east: 2, south: 0, west: 2 },
      exportedAt: EXPORTED_AT,
    };

    const text = formatRoundExportText(input);
    expect(text).toContain('掼蛋对局记录 · 第 1 局');
    expect(text).toContain('局数：第 1 局');
    expect(text).toContain('当前级牌：打 2（逢人配：♥2）');
    expect(text).toContain('队伍级数：南北队 打 2 / 东西队 打 2');
    expect(text).toContain('四家座位：北（AI · 南北队 · 余 0 张）');
    expect(text).toContain('南（你 · 南北队 · 余 0 张）');
    expect(text).toContain('【出牌流水账】');
    expect(text).toContain('#1 北 领出 单张 3 [♠3]（余 0 张）');
    expect(text).toContain('Pass');
    expect(text).toContain('【名次与结算】');
    expect(text).toContain('头游：北（AI）');
    expect(text).toContain('二游：南（你）');
    expect(text).toContain('末游（并列）：东（AI）');
    expect(text).toContain('南北队 升 3 级（2 → 5），下一局打 5');
    expect(text).toContain('下一局双贡');
    expect(text).toContain('【机器可读 JSON】');

    // 尾部 JSON 必须可被程序解析，且与导出数据完全一致
    const markerIndex = text.indexOf('【机器可读 JSON】');
    const jsonText = text.slice(text.indexOf('{', markerIndex));
    const parsed = JSON.parse(jsonText) as RoundExportData;
    expect(parsed.roundNumber).toBe(1);
    expect(parsed.events.length).toBe(round.events.length);
    expect(parsed.result?.isDoubleDown).toBe(true);
    expect(parsed.seats).toHaveLength(4);
    expect(parsed.events[0].cards).toBe('♠3');
  });

  it('进行中的局：输出当前余牌而不是结算，并标注尚未产生出牌记录', () => {
    const north = cards('S3', 'S4');
    const round = new GameRound({
      level: '5',
      roundNumber: 2,
      hands: {
        north,
        east: cards('C4', 'C5'),
        south: cards('D6', 'D7'),
        west: cards('H8', 'H9'),
      },
      firstLead: 'north',
      teamLevels: { northSouth: '5', eastWest: '3' },
    });

    const text = formatRoundExportText({
      roundNumber: 2,
      level: '5',
      teamLevels: { northSouth: '5', eastWest: '3' },
      events: round.events,
      result: round.result,
      handCounts: { north: 2, east: 2, south: 2, west: 2 },
      exportedAt: EXPORTED_AT,
    });

    expect(text).toContain('（本局尚未产生出牌记录）');
    expect(text).toContain('本局进行中：北 余 2 张 / 东 余 2 张 / 南 余 2 张 / 西 余 2 张');
    expect(text).toContain('当前级牌：打 5（逢人配：♥5）');
  });

  it('buildRoundExport：文件名 / 文本 / 纯 JSON 三件套口径一致', () => {
    const round = finishedDoubleDownRound();
    const input = {
      roundNumber: 1,
      level: '2' as const,
      teamLevels: { northSouth: '2' as const, eastWest: '2' as const },
      events: round.events,
      result: round.result,
      exportedAt: EXPORTED_AT,
    };
    const bundle = buildRoundExport(input);

    expect(bundle.fileName).toBe('guandan-round-1.txt');
    expect(bundle.text).toContain(bundle.json.trim());

    const markerIndex = bundle.text.indexOf('【机器可读 JSON】');
    const embedded = JSON.parse(bundle.text.slice(bundle.text.indexOf('{', markerIndex)));
    const standalone = JSON.parse(bundle.json);
    expect(embedded).toEqual(standalone);
    expect(formatRoundExportJson(input)).toBe(bundle.json);
  });
});
