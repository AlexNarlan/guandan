/**
 * 牌局出牌记录导出（文本 + 机器可读 JSON）
 *
 * 从当前 GameRound 的事件日志与结算结果中汇总完整出牌流水：
 * - 局数、当前级牌、逢人配、四家座位（北 / 东 / 南 / 西）、玩家身份与余牌张数；
 * - 每一次出牌（出牌人、具体牌面、牌型描述、剩余张数、是否领出）、Pass、
 *   墩结束 / 接风、名次结算与升级信息；
 * - 导出为清晰格式化的 .txt（文件尾部附带完整机器可读 JSON），方便随时拷出复盘分析。
 */

import { SEATS, formatCards, seatLabel, teamLabel, teamOf } from './Deck';
import type { Seat } from './Deck';
import { describeHand, formatRoundEvent } from './GameRound';
import type { RoundEvent, RoundResult, TeamLevels } from './GameRound';
import type { Level } from './types';

export interface RoundExportInput {
  readonly roundNumber: number;
  /** 本局实际所打的级牌 */
  readonly level: Level;
  /** 南北队 / 东西队各自当前的级数 */
  readonly teamLevels: TeamLevels;
  /** 局内事件日志（GameRound.events） */
  readonly events: readonly RoundEvent[];
  /** 本局结算结果；进行中为 null */
  readonly result: RoundResult | null;
  /** 四个座位当前余牌张数（进行中的局面同样写入导出记录） */
  readonly handCounts?: Partial<Record<Seat, number>>;
  /** 导出时间；缺省取当前时间（测试可注入固定时间以获得确定性输出） */
  readonly exportedAt?: Date;
}

/** 导出记录中的座位信息 */
export interface RoundExportSeat {
  readonly seat: Seat;
  /** 方位汉字：北 / 东 / 南 / 西 */
  readonly label: string;
  /** 玩家身份：AI / 你 */
  readonly player: string;
  /** 所属队伍：南北队 / 东西队 */
  readonly team: string;
  /** 当前余牌张数；未知为 null */
  readonly remaining: number | null;
}

/** 导出记录中的单条事件（机器可读字段 + 一行可读摘要） */
export interface RoundExportEventRecord {
  readonly seq: number;
  readonly type: RoundEvent['type'];
  /** 人类可读的一行摘要 */
  readonly text: string;
  /** 出牌 / Pass / 完牌的座位方位汉字 */
  readonly seat: string | null;
  /** 该座位的玩家身份：AI / 你 */
  readonly player: string | null;
  /** 出牌：牌型描述（如「4 张炸 6」） */
  readonly pattern: string | null;
  /** 出牌：具体牌面（如「♠6 ♥6 ♣6 ♦6」） */
  readonly cards: string | null;
  /** 出牌：该手出完后剩余张数 */
  readonly remaining: number | null;
  /** 出牌：是否本墩领出 */
  readonly leading: boolean | null;
  /** 墩结束：赢家方位 / 下一手领出者方位 / 是否接风 */
  readonly winner: string | null;
  readonly leader: string | null;
  readonly jiefeng: boolean | null;
  /** 名次：第几名（1 头游 ~ 4 末游）与名次名称 */
  readonly position: number | null;
  readonly positionLabel: string | null;
}

/** 尾部机器可读 JSON 的完整结构 */
export interface RoundExportData {
  readonly format: 'guandan-round-export';
  readonly version: 1;
  readonly exportedAt: string;
  readonly roundNumber: number;
  readonly level: Level;
  readonly teamLevels: TeamLevels;
  readonly seats: readonly RoundExportSeat[];
  readonly events: readonly RoundExportEventRecord[];
  readonly result: RoundResult | null;
}

export interface RoundExportBundle {
  readonly fileName: string;
  /** 完整 .txt 文本（清晰流水账 + 尾部机器可读 JSON） */
  readonly text: string;
  /** 纯 JSON 文本 */
  readonly json: string;
}

const POSITION_LABELS = ['头游', '二游', '三游', '末游'] as const;

/** 座位对应的玩家身份：南家为人类（你），其余三家为 AI */
export function playerOfSeat(seat: Seat): string {
  return seat === 'south' ? '你' : 'AI';
}

function pad2(value: number): string {
  return String(value).padStart(2, '0');
}

/** 导出时间戳（本地时间，形如 2026-12-22 10:30:00） */
export function formatExportTimestamp(date: Date): string {
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())} ${pad2(
    date.getHours(),
  )}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
}

function positionLabel(position: number): string {
  return POSITION_LABELS[position - 1] ?? `第 ${position} 名`;
}

function toEventRecord(event: RoundEvent): RoundExportEventRecord {
  const base: RoundExportEventRecord = {
    seq: event.seq,
    type: event.type,
    text: formatRoundEvent(event),
    seat: null,
    player: null,
    pattern: null,
    cards: null,
    remaining: null,
    leading: null,
    winner: null,
    leader: null,
    jiefeng: null,
    position: null,
    positionLabel: null,
  };

  switch (event.type) {
    case 'play':
      return {
        ...base,
        seat: seatLabel(event.player),
        player: playerOfSeat(event.player),
        pattern: describeHand(event.hand),
        cards: formatCards(event.cards),
        remaining: event.remaining,
        leading: event.leading,
      };
    case 'pass':
      return { ...base, seat: seatLabel(event.player), player: playerOfSeat(event.player) };
    case 'trickEnd':
      return {
        ...base,
        winner: seatLabel(event.winner),
        leader: seatLabel(event.leader),
        jiefeng: event.jiefeng,
      };
    case 'finish':
      return {
        ...base,
        seat: seatLabel(event.player),
        player: playerOfSeat(event.player),
        position: event.position,
        positionLabel: positionLabel(event.position),
      };
    case 'roundEnd':
      return base;
  }
}

/** 收集导出数据（纯函数，可直接序列化为 JSON） */
export function collectRoundExport(input: RoundExportInput): RoundExportData {
  const seats: RoundExportSeat[] = SEATS.map((seat) => ({
    seat,
    label: seatLabel(seat),
    player: playerOfSeat(seat),
    team: teamLabel(teamOf(seat)),
    remaining: input.handCounts?.[seat] ?? null,
  }));

  return {
    format: 'guandan-round-export',
    version: 1,
    exportedAt: formatExportTimestamp(input.exportedAt ?? new Date()),
    roundNumber: input.roundNumber,
    level: input.level,
    teamLevels: input.teamLevels,
    seats,
    events: input.events.map(toEventRecord),
    result: input.result,
  };
}

/** 本局结算说明（名次 / 升级 / 进贡），供文本导出使用 */
function resultLines(result: RoundResult): string[] {
  const lines: string[] = [];
  const placements: Array<[string, Seat]> = result.isDoubleDown
    ? [
        ['头游', result.first],
        ['二游', result.second],
        ...result.lastPlace.map((seat): [string, Seat] => ['末游（并列）', seat]),
      ]
    : [
        ['头游', result.first],
        ['二游', result.second],
        ['三游', result.third ?? result.second],
        ['末游', result.fourth ?? result.first],
      ];

  for (const [label, seat] of placements) {
    lines.push(`${label}：${seatLabel(seat)}（${playerOfSeat(seat)}）`);
  }
  lines.push(
    `完牌顺序：${result.finishingOrder
      .map((seat) => `${seatLabel(seat)}（${playerOfSeat(seat)}）`)
      .join(' → ')}`,
  );
  lines.push(
    `${teamLabel(result.winningTeam)} 升 ${result.upgrade} 级（${result.winnerLevelBefore} → ${
      result.nextLevel
    }），下一局打 ${result.nextLevel}`,
  );
  lines.push(
    result.passedA
      ? '成功过 A · 赢得整场大胜利！'
      : result.isDoubleDown
        ? `下一局双贡：败方 ${result.lastPlace.map(seatLabel).join('、')} 各向头游、二游进贡最大牌`
        : `下一局单贡：末游 ${seatLabel(result.lastPlace[0])} 向头游 ${seatLabel(result.first)} 进贡最大牌`,
  );
  return lines;
}

/** 导出文件名（如 guandan-round-1.txt） */
export function roundExportFileName(roundNumber: number): string {
  return `guandan-round-${roundNumber}.txt`;
}

/** 把导出数据渲染为清晰格式化的文本（含尾部机器可读 JSON） */
export function renderRoundExportText(data: RoundExportData): string {
  const heavy = '='.repeat(60);
  const light = '-'.repeat(60);
  const lines: string[] = [];

  lines.push(heavy);
  lines.push(`掼蛋对局记录 · 第 ${data.roundNumber} 局`);
  lines.push(heavy);
  lines.push(`导出时间：${data.exportedAt}`);
  lines.push(`局数：第 ${data.roundNumber} 局`);
  lines.push(`当前级牌：打 ${data.level}（逢人配：♥${data.level}）`);
  lines.push(
    `队伍级数：南北队 打 ${data.teamLevels.northSouth} / 东西队 打 ${data.teamLevels.eastWest}`,
  );
  lines.push(
    `四家座位：${data.seats
      .map(
        (seat) =>
          `${seat.label}（${seat.player} · ${seat.team}${
            seat.remaining !== null ? ` · 余 ${seat.remaining} 张` : ''
          }）`,
      )
      .join(' / ')}`,
  );
  lines.push(light);
  lines.push('【出牌流水账】');
  if (data.events.length === 0) {
    lines.push('（本局尚未产生出牌记录）');
  } else {
    for (const event of data.events) lines.push(event.text);
  }
  lines.push(light);
  lines.push('【名次与结算】');
  if (data.result) {
    lines.push(...resultLines(data.result));
  } else {
    const remaining = data.seats
      .filter((seat) => seat.remaining !== null)
      .map((seat) => `${seat.label} 余 ${seat.remaining} 张`)
      .join(' / ');
    lines.push(`本局进行中${remaining ? `：${remaining}` : ''}`);
  }
  lines.push(heavy);
  lines.push('【机器可读 JSON】（完整事件与结算数据，便于程序复盘）');
  lines.push(JSON.stringify(data, null, 2));
  lines.push('');

  return lines.join('\n');
}

/** 导出为 .txt 文本内容 */
export function formatRoundExportText(input: RoundExportInput): string {
  return renderRoundExportText(collectRoundExport(input));
}

/** 导出为纯 JSON 文本 */
export function formatRoundExportJson(input: RoundExportInput): string {
  return `${JSON.stringify(collectRoundExport(input), null, 2)}\n`;
}

/** 生成完整导出包（文件名 + 文本 + JSON） */
export function buildRoundExport(input: RoundExportInput): RoundExportBundle {
  const data = collectRoundExport(input);
  return {
    fileName: roundExportFileName(data.roundNumber),
    text: renderRoundExportText(data),
    json: `${JSON.stringify(data, null, 2)}\n`,
  };
}
