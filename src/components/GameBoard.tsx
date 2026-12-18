import type { ReactNode } from 'react';
import type { Card, EvaluatedHand, Level } from '../core/types';
import type { Seat } from '../core/Deck';
import { seatLabel, teamLabel, teamOf } from '../core/Deck';
import { describeHand, formatLevelStatus } from '../core/GameRound';
import type { TeamLevels } from '../core/GameRound';
import type { TributeExchange } from '../core/TributeManager';
import { AI_DIFFICULTIES, AI_DIFFICULTY_LABELS } from '../core/ai/types';
import type { AIDifficulty } from '../core/ai/types';
import { CardComponent } from './CardComponent';
import { CardCounter } from './CardCounter';

/** 进贡 / 还贡桌面展示数据 */
export interface TributeShowcaseData {
  readonly exchanges: readonly TributeExchange[];
  readonly resisted: boolean;
  readonly firstLead: Seat;
  readonly roundNumber: number;
  readonly summary: string;
}

/** 某个座次当前展示的行为（出牌 / 不出 / 空闲） */
export type SeatAction =
  | { readonly kind: 'idle' }
  | { readonly kind: 'pass' }
  | { readonly kind: 'play'; readonly cards: readonly Card[]; readonly hand: EvaluatedHand };

export interface GameBoardProps {
  /** 本局实际所打的级牌 */
  level: Level;
  /** 南北队 / 东西队各自当前的级数（双队独立级数制） */
  teamLevels: TeamLevels;
  roundNumber: number;
  currentTurn: Seat;
  /** 桌面当前最大牌型（Last Valid Move）；null 表示本墩尚未有人出牌 */
  lastPlay: EvaluatedHand | null;
  lastMoveBy: Seat | null;
  activities: Record<Seat, SeatAction>;
  handCounts: Record<Seat, number>;
  finishedOrder: readonly Seat[];
  banner: string;
  /** 音效开关状态与切换回调 */
  soundOn: boolean;
  onToggleSound: () => void;
  /** AI 难度（初级 / 中级 / 高级），支持随时切换并在后续出牌中生效 */
  difficulty: AIDifficulty;
  onDifficultyChange: (difficulty: AIDifficulty) => void;
  /** 可切换的推荐理牌方案数量（1 ~ 5） */
  planCount: number;
  onPlanCountChange: (count: number) => void;
  /** 进贡 / 还贡桌面展示（非 null 时在牌桌中央展示交接牌面并等待 2.5~3 秒） */
  showcase: TributeShowcaseData | null;
  onSkipShowcase: () => void;
  /** 已打出的明牌（供合规记牌器统计） */
  playedCards: readonly Card[];
  /** 人类玩家当前手牌（供合规记牌器统计） */
  myHand: readonly Card[];
  /** 底部人类玩家手牌区（PlayerHand） */
  children: ReactNode;
}

const SEAT_NAMES: Record<Seat, string> = {
  north: '北家 · AI',
  east: '东家 · AI',
  south: '南家 · 你',
  west: '西家 · AI',
};

/** 出牌人指示箭头（指向牌桌中央） */
const SEAT_ARROWS: Record<Seat, string> = { north: '▼', east: '◀', south: '▲', west: '▶' };

const SEAT_RING: readonly Seat[] = ['north', 'east', 'west', 'south'];
const POSITION_LABELS = ['头游', '二游', '三游', '末游'];

interface SeatPanelProps {
  seat: Seat;
  level: Level;
  active: boolean;
  activity: SeatAction;
  handCount: number;
  finishedPosition: number | null;
}

function SeatPanel({ seat, level, active, activity, handCount, finishedPosition }: SeatPanelProps) {
  const isHuman = seat === 'south';
  const isThinking = active && activity.kind === 'idle' && !isHuman;
  return (
    <div
      className={[
        'seat',
        `seat--${seat}`,
        active ? 'seat--active' : '',
        finishedPosition !== null ? 'seat--finished' : '',
      ]
        .filter(Boolean)
        .join(' ')}
    >
      <div className="seat__head">
        <span className="seat__avatar">{seatLabel(seat)}</span>
        <div className="seat__info">
          <div className="seat__name">{SEAT_NAMES[seat]}</div>
          <div className="seat__meta">
            {teamLabel(teamOf(seat))} · 余 {handCount} 张
            {finishedPosition !== null ? ` · ${POSITION_LABELS[finishedPosition]}` : ''}
          </div>
        </div>
      </div>
      <div className="seat__activity">
        {activity.kind === 'play' ? (
          <>
            <div className="seat__activity-cards">
              {activity.cards.map((card) => (
                <CardComponent key={card.id} card={card} level={level} size="sm" />
              ))}
            </div>
            <span className="seat__activity-label">{describeHand(activity.hand)}</span>
          </>
        ) : activity.kind === 'pass' ? (
          <span className="pill pill--pass">不出</span>
        ) : isThinking ? (
          <span className="pill pill--thinking">思考中…</span>
        ) : null}
      </div>
      {active ? (
        <span className="seat__pointer" aria-hidden="true">
          {SEAT_ARROWS[seat]}
        </span>
      ) : null}
    </div>
  );
}

/**
 * 牌桌：深绿色拟真桌面 + 四个座次（北 / 东 / 西为 AI，南为人类）+ 中央牌型展示区
 */
export function GameBoard({
  level,
  teamLevels,
  roundNumber,
  currentTurn,
  lastPlay,
  lastMoveBy,
  activities,
  handCounts,
  finishedOrder,
  banner,
  soundOn,
  onToggleSound,
  difficulty,
  onDifficultyChange,
  planCount,
  onPlanCountChange,
  showcase,
  onSkipShowcase,
  playedCards,
  myHand,
  children,
}: GameBoardProps) {
  const levelStatus = formatLevelStatus(teamLevels, level);
  return (
    <div className="table-wrap">
      <header className="topbar">
        <div className="topbar__brand">
          <span className="topbar__logo">♠</span> 掼蛋 · 单机对战
        </div>
        <div className="topbar__banner" title={banner}>
          {banner}
        </div>
        <div className="topbar__levels" title={levelStatus} aria-label={levelStatus}>
          <span className="topbar__level topbar__level--ns">
            南北: 打{teamLevels.northSouth}
          </span>
          <span className="topbar__level-sep" aria-hidden="true">
            |
          </span>
          <span className="topbar__level topbar__level--ew">
            东西: 打{teamLevels.eastWest}
          </span>
          <span className="topbar__level-sep" aria-hidden="true">
            ·
          </span>
          <span className="topbar__level topbar__level--active">本局打 {level}</span>
        </div>
        <label className="topbar__difficulty">
          <span className="topbar__difficulty-label">AI 难度</span>
          <select
            className="topbar__difficulty-select"
            value={difficulty}
            aria-label="AI 难度"
            onChange={(event) => onDifficultyChange(event.target.value as AIDifficulty)}
          >
            {AI_DIFFICULTIES.map((item) => (
              <option key={item} value={item}>
                {AI_DIFFICULTY_LABELS[item]}
              </option>
            ))}
          </select>
        </label>
        <label className="topbar__difficulty">
          <span className="topbar__difficulty-label">理牌方案</span>
          <select
            className="topbar__difficulty-select"
            value={planCount}
            aria-label="可切换的推荐理牌方案数量"
            onChange={(event) => onPlanCountChange(Number(event.target.value))}
          >
            {[1, 2, 3, 4, 5].map((count) => (
              <option key={count} value={count}>
                {count} 套
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="topbar__sound"
          onClick={onToggleSound}
          title={soundOn ? '点击静音' : '开启音效'}
          aria-label={soundOn ? '音效开启，点击静音' : '音效已静音，点击开启'}
          aria-pressed={soundOn}
        >
          <span aria-hidden="true">{soundOn ? '🔊' : '🔇'}</span>
          <span className="topbar__sound-text">{soundOn ? '音效' : '静音'}</span>
        </button>
      </header>

      <div className="table-felt">
        <CardCounter level={level} playedCards={playedCards} myHand={myHand} />
        {SEAT_RING.map((seat) => (
          <SeatPanel
            key={seat}
            seat={seat}
            level={level}
            active={currentTurn === seat}
            activity={activities[seat]}
            handCount={handCounts[seat]}
            finishedPosition={finishedOrder.indexOf(seat) === -1 ? null : finishedOrder.indexOf(seat)}
          />
        ))}

        <div className="table-center">
          <div className="table-center__meta">
            <span className="chip chip--level">
              第 {roundNumber} 局 · 本局打 {level}
            </span>
            <span className="chip chip--wild">逢人配 ♥{level}</span>
          </div>

          {showcase ? (
            <div className="tribute-showcase" role="region" aria-label="进贡与还贡展示">
              <div className="tribute-showcase__title">
                {showcase.resisted
                  ? '抗贡成功'
                  : `第 ${showcase.roundNumber} 局 · 进贡 / 还贡交接`}
              </div>
              {showcase.exchanges.length > 0 ? (
                <ul className="tribute-showcase__rows">
                  {showcase.exchanges.map((exchange, index) => (
                    <li
                      key={`${exchange.kind}-${exchange.from}-${exchange.to}-${exchange.card.id}-${index}`}
                      className={`tribute-showcase__row tribute-showcase__row--${exchange.kind}`}
                    >
                      <span className="tribute-showcase__seat">
                        {seatLabel(exchange.from)}
                      </span>
                      <span className="tribute-showcase__arrow" aria-hidden="true">
                        ➜
                      </span>
                      <span className="tribute-showcase__seat">
                        {seatLabel(exchange.to)}
                      </span>
                      <span className="tribute-showcase__kind">
                        {exchange.kind === 'tribute' ? '进贡' : '还贡'}
                      </span>
                      <CardComponent card={exchange.card} level={level} size="md" />
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="tribute-showcase__note">{showcase.summary}</div>
              )}
              <div className="tribute-showcase__footer">
                <span className="tribute-showcase__first-lead">
                  本局先出：<strong>{seatLabel(showcase.firstLead)}</strong>
                </span>
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={onSkipShowcase}
                >
                  立即开始
                </button>
              </div>
            </div>
          ) : (
            <div className="table-check">
              {lastPlay && lastMoveBy ? (
                <>
                  <div className="table-check__title">
                    {seatLabel(lastMoveBy)} 的 {describeHand(lastPlay)}
                  </div>
                  <div className="table-check__cards">
                    {lastPlay.cards.map((card) => (
                      <CardComponent key={card.id} card={card} level={level} size="md" />
                    ))}
                  </div>
                </>
              ) : (
                <div className="table-check__empty">
                  {currentTurn === 'south'
                    ? '轮到你领出，请点击手牌选择'
                    : `等待 ${seatLabel(currentTurn)} 领出`}
                </div>
              )}
            </div>
          )}

          <div className="table-center__turn">
            当前出牌人：<strong>{seatLabel(currentTurn)}</strong>
            <span className="table-center__turn-sub">
              {currentTurn === 'south' ? '（你）' : '（AI）'}
            </span>
          </div>

          {finishedOrder.length > 0 ? (
            <div className="table-center__ranks">
              {finishedOrder.map((seat, index) => (
                <span key={seat} className="chip chip--rank">
                  {POSITION_LABELS[index]}：{seatLabel(seat)}
                </span>
              ))}
            </div>
          ) : null}
        </div>
      </div>

      <section className="hand-dock">{children}</section>
    </div>
  );
}
