import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import type { Card, EvaluatedHand, Level } from '../core/types';
import type { Seat } from '../core/Deck';
import { seatLabel, sortHand } from '../core/Deck';
import { describeHand, formatLevelStatus } from '../core/GameRound';
import type { TeamLevels } from '../core/GameRound';
import { trickSeatEntries, trickSeatEntryOf } from '../core/TrickHistory';
import type { TrickSeatEntry, TrickSummary } from '../core/TrickHistory';
import type { TributeExchange } from '../core/TributeManager';
import { AI_TIER_LABELS, AI_TIER_OPTIONS } from '../core/ai_v2/difficulty';
import type { AiTier } from '../core/ai_v2/difficulty';
import { decomposeHand, decomposeHandVariants } from '../core/ai/HandDecomposer';
import type { HandDecomposition } from '../core/ai/HandDecomposer';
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
  /** 上一轮（最近一墩已结束）出牌摘要：与当前轮并存展示，避免新墩开始后忘记上一轮谁赢的 */
  previousTrick: TrickSummary | null;
  activities: Record<Seat, SeatAction>;
  handCounts: Record<Seat, number>;
  finishedOrder: readonly Seat[];
  banner: string;
  /** 音效开关状态与切换回调 */
  soundOn: boolean;
  onToggleSound: () => void;
  /** AI 难度（简单 / 普通 / 困难 / 大师 DanZero），支持随时切换并在后续出牌中生效 */
  difficulty: AiTier;
  onDifficultyChange: (difficulty: AiTier) => void;
  /** 难度档补充说明（例如大师档 DanZero 权重加载状态）；null 时不展示 */
  difficultyNote?: string | null;
  /** 新大师 WorkerPool 并发核数（1/2/4；设置面板“并发数”与测速共用并持久化） */
  searchCores?: 1 | 2 | 4;
  onSearchCoresChange?: (cores: 1 | 2 | 4) => void;
  /** 测速与性能体检面板入口（可折叠收纳在设置菜单内的独立测速节点；不改变 AI 决策） */
  benchmark?: ReactNode;
  /** 可切换的推荐理牌方案数量（1 ~ 5） */
  planCount: number;
  onPlanCountChange: (count: number) => void;
  /** 智能选牌开关（收进左上角设置面板） */
  smartSelect: boolean;
  onToggleSmartSelect: () => void;
  /** 重新开始新一牌局（回到第 1 局、双方打 2） */
  onRestart: () => void;
  /** 【📥 导出对局记录】：把当前局完整出牌流水导出为 .txt（尾部附机器可读 JSON） */
  onExportRound: () => void;
  /** 进贡 / 还贡桌面展示（非 null 时在牌桌中央展示交接牌面并等待 2.5~3 秒） */
  showcase: TributeShowcaseData | null;
  onSkipShowcase: () => void;
  /**
   * 还贡选牌的紧凑悬浮面板：渲染在桌面中央区域，
   * 不遮挡底部 PlayerHand 手牌区与【智能理牌 / 策略切换 / 锁定】工具栏。
   */
  tributePanel?: ReactNode;
  /** 已打出的明牌（供合规记牌器统计） */
  playedCards: readonly Card[];
  /** 人类玩家当前手牌（供合规记牌器统计） */
  myHand: readonly Card[];
  /** 监控模式（AI 明牌调试台）：纯前端观察层，不改动 AIPlayerObservation 与 AI 决策 */
  monitorMode: boolean;
  onToggleMonitorMode: () => void;
  /** 监控 / 观战期间的暂停状态：冻结 AI 出牌定时器 */
  paused: boolean;
  onTogglePause: () => void;
  /** 需要正面亮出的座位手牌（监控模式或人类出完牌后的自动观战）；null 表示不展示 */
  revealedHands: Partial<Record<Seat, readonly Card[]>> | null;
  /** 人类玩家已出完牌、本局尚未结束（自动观战态） */
  spectating: boolean;
  /** 底部人类玩家手牌区（PlayerHand） */
  children: ReactNode;
}

/** 出牌人指示箭头（指向牌桌中央） */
const SEAT_ARROWS: Record<Seat, string> = { north: '▼', east: '◀', south: '▲', west: '▶' };

/** 牌桌内的三家（南家信息与操作按钮合并到手牌工具条，不再占用牌桌下方座位格） */
const FELT_SEATS: readonly Seat[] = ['north', 'east', 'west'];
const POSITION_LABELS = ['头游', '二游', '三游', '末游'];

/** 明牌查看视角：按大小 / 手数最少（HandDecomposer 最优拆牌）/ 炸弹优先 */
type MonitorViewMode = 'size' | 'minimal' | 'bomb';
const MONITOR_VIEW_MODES: readonly MonitorViewMode[] = ['size', 'minimal', 'bomb'];
const MONITOR_VIEW_LABELS: Record<MonitorViewMode, string> = {
  size: '按大小',
  minimal: '手数最少',
  bomb: '炸弹优先',
};

interface MonitorGroup {
  readonly key: string;
  readonly label: string | null;
  readonly cards: readonly Card[];
}

/** 依据查看视角构建牌组（仅用于 UI 明牌展示，不参与任何 AI 决策） */
function buildMonitorGroups(
  cards: readonly Card[],
  level: Level,
  mode: MonitorViewMode,
): MonitorGroup[] {
  if (cards.length === 0) return [];
  const flat = (): MonitorGroup[] => {
    const sorted = sortHand(cards, level);
    return [
      {
        key: `size:${sorted.map((card) => card.id).join(',')}`,
        label: null,
        cards: sorted,
      },
    ];
  };
  if (mode === 'size') return flat();

  let plan: HandDecomposition | null = null;
  if (mode === 'minimal') {
    plan = decomposeHand(cards, level);
  } else {
    const variants = decomposeHandVariants(cards, level, 5);
    plan =
      variants.find((variant) => variant.label.includes('炸弹')) ??
      variants[0] ??
      decomposeHand(cards, level);
  }
  if (!plan || plan.groups.length === 0) return flat();
  return plan.groups.map((group, index) => ({
    key: `${mode}:${index}:${group.cards.map((card) => card.id).join(',')}`,
    label: group.label,
    cards: group.cards,
  }));
}

interface SeatRevealProps {
  seat: Seat;
  cards: readonly Card[];
  level: Level;
  viewMode: MonitorViewMode;
  onCycleView: () => void;
}

/** 座位明牌展示：紧凑迷你牌面 + 可切换的 HandDecomposer 理牌视角 */
function SeatReveal({ seat, cards, level, viewMode, onCycleView }: SeatRevealProps) {
  const groups = useMemo(
    () => buildMonitorGroups(cards, level, viewMode),
    [cards, level, viewMode],
  );
  if (cards.length === 0) return null;
  return (
    <div className="seat__monitor" aria-label={`${seatLabel(seat)}家明牌`}>
      <div className="seat__monitor-head">
        <span className="seat__monitor-tag">明牌 · {cards.length} 张</span>
        <button
          type="button"
          className="seat__monitor-sort"
          onClick={onCycleView}
          title="切换该玩家手牌查看视角（按大小 / 手数最少 / 炸弹优先）；仅前端观察，不改变 AI 决策"
        >
          理牌 · {MONITOR_VIEW_LABELS[viewMode]}
        </button>
      </div>
      <div className="seat__monitor-groups">
        {groups.map((group) => (
          <div className="seat__monitor-group" key={group.key}>
            <div className="seat__monitor-cards">
              {group.cards.map((card) => (
                <CardComponent
                  key={card.id}
                  card={card}
                  level={level}
                  size="sm"
                  className="card--mini"
                />
              ))}
            </div>
            {group.label ? (
              <span className="seat__monitor-group-label">{group.label}</span>
            ) : null}
          </div>
        ))}
      </div>
    </div>
  );
}

interface SeatPanelProps {
  seat: Seat;
  level: Level;
  active: boolean;
  activity: SeatAction;
  /** 上一轮（已结束牌墩）该座位的出牌 / 不出记录；无则 null */
  previousEntry: TrickSeatEntry | null;
  handCount: number;
  finishedPosition: number | null;
  revealedCards?: readonly Card[];
  viewMode: MonitorViewMode;
  onCycleView: () => void;
}

function SeatPanel({
  seat,
  level,
  active,
  activity,
  previousEntry,
  handCount,
  finishedPosition,
  revealedCards,
  viewMode,
  onCycleView,
}: SeatPanelProps) {
  const isHuman = seat === 'south';
  const isThinking = active && activity.kind === 'idle' && !isHuman;
  const hasReveal = revealedCards !== undefined && revealedCards.length > 0;
  return (
    <div
      className={[
        'seat',
        `seat--${seat}`,
        active ? 'seat--active' : '',
        finishedPosition !== null ? 'seat--finished' : '',
        hasReveal ? 'seat--revealed' : '',
      ]
        .filter(Boolean)
        .join(' ')}
    >
      <div className="seat__head">
        <span className="seat__line">
          <span className="seat__badge">{seatLabel(seat)}</span>
          {isHuman ? '你' : 'AI'} · 余 {handCount} 张
          {finishedPosition !== null ? ` · ${POSITION_LABELS[finishedPosition]}` : ''}
        </span>
      </div>
      <div
        className={`seat__previous${previousEntry ? '' : ' seat__previous--empty'}`}
        aria-label={previousEntry ? `${seatLabel(seat)} 上一轮出牌` : undefined}
        aria-hidden={previousEntry ? undefined : true}
      >
        {previousEntry ? (
          <>
            <span className="seat__previous-tag">上轮</span>
            {previousEntry.play ? (
              <>
                <span className="seat__previous-cards">
                  {previousEntry.play.cards.map((card) => (
                    <CardComponent
                      key={card.id}
                      card={card}
                      level={level}
                      size="sm"
                      className="card--mini"
                    />
                  ))}
                </span>
                <span className="seat__previous-label">
                  {describeHand(previousEntry.play.hand)}
                </span>
              </>
            ) : (
              <span className="seat__previous-pass">
                {previousEntry.passed ? '不出' : '未出牌'}
              </span>
            )}
          </>
        ) : null}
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
      {hasReveal && revealedCards ? (
        <SeatReveal
          seat={seat}
          cards={revealedCards}
          level={level}
          viewMode={viewMode}
          onCycleView={onCycleView}
        />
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
  previousTrick,
  activities,
  handCounts,
  finishedOrder,
  banner,
  soundOn,
  onToggleSound,
  difficulty,
  onDifficultyChange,
  difficultyNote,
  searchCores,
  onSearchCoresChange,
  benchmark,
  planCount,
  onPlanCountChange,
  smartSelect,
  onToggleSmartSelect,
  onRestart,
  onExportRound,
  showcase,
  onSkipShowcase,
  tributePanel,
  playedCards,
  myHand,
  monitorMode,
  onToggleMonitorMode,
  paused,
  onTogglePause,
  revealedHands,
  spectating,
  children,
}: GameBoardProps) {
  const levelStatus = formatLevelStatus(teamLevels, level);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [seatViews, setSeatViews] = useState<Record<Seat, MonitorViewMode>>({
    north: 'size',
    east: 'size',
    south: 'size',
    west: 'size',
  });
  const cycleSeatView = (seat: Seat): void => {
    setSeatViews((prev) => {
      const nextIndex = (MONITOR_VIEW_MODES.indexOf(prev[seat]) + 1) % MONITOR_VIEW_MODES.length;
      return { ...prev, [seat]: MONITOR_VIEW_MODES[nextIndex] };
    });
  };
  /** 上一轮（已结束牌墩）的赢牌与各家出牌 / 不出：与当前轮并存展示在半透明紧凑行中 */
  const previousWinningPlay = previousTrick?.winningPlay ?? null;
  const previousSeatLines = previousTrick ? trickSeatEntries(previousTrick) : [];
  return (
    <div className="table-wrap">
      {/* 左上角：菜单按钮 + 原中央两侧信息（队伍级数 / 局数与逢人配）横向收纳为紧凑胶囊徽章 */}
      <div className="table-topleft">
        {/* 菜单按钮与下拉面板共用同一锚点：面板绝对定位于按钮正下方，绝不遮挡按钮本身 */}
        <div className="menu-anchor">
          <button
            type="button"
            className="corner-btn corner-btn--menu"
            onClick={() => setSettingsOpen((open) => !open)}
            aria-expanded={settingsOpen}
            aria-label="掼蛋 · 菜单 / 设置"
            title="掼蛋 · 菜单 / 设置"
          >
            <span aria-hidden="true">⚙</span> 掼蛋 · 设置 <span aria-hidden="true">▾</span>
          </button>

      {settingsOpen ? (
        <div className="settings-panel" role="dialog" aria-label="设置">
          <div className="settings-panel__head">
            <span>菜单 · 设置</span>
            <button
              type="button"
              className="settings-panel__close"
              onClick={() => setSettingsOpen(false)}
              aria-label="收起设置"
            >
              ×
            </button>
          </div>
          <label className="settings-row">
            <span className="settings-row__label">AI 难度</span>
            <select
              className="settings-select"
              value={difficulty}
              aria-label="AI 难度"
              onChange={(event) => onDifficultyChange(event.target.value as AiTier)}
            >
              {AI_TIER_OPTIONS.map((item) => (
                <option key={item} value={item}>
                  {AI_TIER_LABELS[item]}
                </option>
              ))}
            </select>
          </label>
          {difficultyNote ? (
            <p className="settings-note" role="status">
              {difficultyNote}
            </p>
          ) : null}
          {difficulty === 'danzeroSearch' && searchCores !== undefined && onSearchCoresChange ? (
            <label className="settings-row">
              <span className="settings-row__label">并发数</span>
              <select
                className="settings-select"
                value={searchCores}
                aria-label="新大师并发核心数"
                title="新大师 WorkerPool 并发核数（1/2/4）；修改后自动重建 WorkerPool 并保存"
                onChange={(event) =>
                  onSearchCoresChange(Number(event.target.value) as 1 | 2 | 4)
                }
              >
                {[1, 2, 4].map((count) => (
                  <option key={count} value={count}>
                    {count} 核
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          <label className="settings-row">
            <span className="settings-row__label">理牌方案上限</span>
            <select
              className="settings-select"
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
          <div className="settings-row">
            <span className="settings-row__label">音效</span>
            <button
              type="button"
              className={`settings-toggle${soundOn ? ' is-on' : ''}`}
              onClick={onToggleSound}
              aria-pressed={soundOn}
              title={soundOn ? '点击静音' : '开启音效'}
            >
              {soundOn ? '🔊 开启' : '🔇 静音'}
            </button>
          </div>
          <div className="settings-row">
            <span className="settings-row__label">智能选牌</span>
            <button
              type="button"
              className={`settings-toggle${smartSelect ? ' is-on' : ''}`}
              onClick={onToggleSmartSelect}
              aria-pressed={smartSelect}
              title="智能选牌：桌面有牌且未选牌时，点击一张牌自动凑齐能管上的组合"
            >
              {smartSelect ? '✓ 开启' : '✕ 关闭'}
            </button>
          </div>
          <div className="settings-row">
            <span className="settings-row__label">监控模式（AI 明牌）</span>
            <button
              type="button"
              className={`settings-toggle${monitorMode ? ' is-on' : ''}`}
              onClick={onToggleMonitorMode}
              aria-pressed={monitorMode}
              title="监控模式：明牌展示三位 AI 的完整手牌，可逐家切换理牌视角并暂停 AI 出牌；仅前端观察层，绝不改动 AI 观测与决策"
            >
              {monitorMode ? '✓ 开启' : '✕ 关闭'}
            </button>
          </div>
          {benchmark ? (
            <div className="settings-divider" aria-hidden="true" />
          ) : null}
          {benchmark ? <div className="settings-benchmark">{benchmark}</div> : null}
          <button
            type="button"
            className="settings-export"
            onClick={onExportRound}
            title="导出当前局的完整出牌流水（文本明细 + 文件尾部机器可读 JSON），方便拷出复盘分析"
          >
            📥 导出对局记录
          </button>
          <button
            type="button"
            className="settings-restart"
            onClick={() => {
              setSettingsOpen(false);
              onRestart();
            }}
            title="重新开始新一牌局（回到第 1 局，双方打 2）"
          >
            ⟲ 重新开始
          </button>
        </div>
      ) : null}
        </div>
        <div className="table-topleft__badges" title={levelStatus} aria-label={levelStatus}>
          <div className="table-topleft__group">
            <span className="level-badge level-badge--ns">
              南北 打{teamLevels.northSouth}
            </span>
            <span className="level-badge level-badge--ew">
              东西 打{teamLevels.eastWest}
            </span>
          </div>
          <span className="table-topleft__spring" aria-hidden="true" />
          <div className="table-topleft__group">
            <span className="chip chip--level">
              第{roundNumber}局 · 打{level}
            </span>
            <span className="chip chip--wild">逢人配 ♥{level}</span>
          </div>
        </div>
      </div>

      <CardCounter level={level} playedCards={playedCards} myHand={myHand} />

      <div className="table-felt">
        {FELT_SEATS.map((seat) => {
          const cards = revealedHands?.[seat];
          return (
            <SeatPanel
              key={seat}
              seat={seat}
              level={level}
              active={currentTurn === seat}
              activity={activities[seat]}
              previousEntry={previousTrick ? trickSeatEntryOf(previousTrick, seat) : null}
              handCount={handCounts[seat]}
              finishedPosition={
                finishedOrder.indexOf(seat) === -1 ? null : finishedOrder.indexOf(seat)
              }
              revealedCards={cards && cards.length > 0 ? cards : undefined}
              viewMode={seatViews[seat]}
              onCycleView={() => cycleSeatView(seat)}
            />
          );
        })}

        <div className="table-center">
          <div className="table-center__stage">
          {!tributePanel && !showcase && (monitorMode || spectating) ? (
            <div className="table-center__controls" role="group" aria-label="监控 / 观战控制">
              <span className={`chip ${spectating ? 'chip--spectate' : 'chip--monitor'}`}>
                {spectating ? '观战中 · 已亮出余牌' : '监控模式 · AI 明牌'}
              </span>
              <button
                type="button"
                className={`btn btn--compact table-center__pause${paused ? ' is-paused' : ''}`}
                onClick={onTogglePause}
                aria-pressed={paused}
                title={paused ? '继续 AI 出牌' : '暂停 AI 出牌定时器，便于查看四家手牌与理牌方案'}
              >
                {paused ? '▶ 继续' : '⏸ 暂停'}
              </button>
            </div>
          ) : null}
          {tributePanel ? (
            tributePanel
          ) : showcase ? (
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
              <div
                className={`table-check__previous${
                  previousWinningPlay && previousTrick ? '' : ' table-check__previous--empty'
                }`}
                role={previousWinningPlay && previousTrick ? 'group' : undefined}
                aria-label={
                  previousWinningPlay && previousTrick
                    ? '上一轮（已结束牌墩）出牌记录'
                    : undefined
                }
                aria-hidden={previousWinningPlay && previousTrick ? undefined : true}
              >
                {previousWinningPlay && previousTrick ? (
                  <>
                    <div className="table-check__previous-head">
                      <span className="table-check__previous-tag">
                        上一轮：{seatLabel(previousWinningPlay.seat)}{' '}
                        {describeHand(previousWinningPlay.hand)}
                      </span>
                      {previousTrick.jiefeng ? (
                        <span className="table-check__previous-jiefeng">接风</span>
                      ) : null}
                      <span className="table-check__previous-cards">
                        {previousWinningPlay.cards.map((card) => (
                          <CardComponent
                            key={card.id}
                            card={card}
                            level={level}
                            size="sm"
                            className="card--mini"
                          />
                        ))}
                      </span>
                    </div>
                    <div className="table-check__previous-plays">
                      {previousSeatLines.map((entry) => (
                        <span
                          key={entry.seat}
                          className={`table-check__previous-seat${
                            entry.play === null ? ' table-check__previous-seat--pass' : ''
                          }`}
                        >
                          {seatLabel(entry.seat)}{' '}
                          {entry.play
                            ? describeHand(entry.play.hand)
                            : entry.passed
                              ? '不出'
                              : '未出牌'}
                        </span>
                      ))}
                    </div>
                  </>
                ) : null}
              </div>
              <div className="table-check__current">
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
            </div>
          )}

          </div>
        </div>

        {/* 状态区独占牌桌网格底行：中间行内的舞台与东/西两家共享同一垂直中心线（十字对称） */}
        <div className="table-center__status">
          {tributePanel ? null : (
            <div className="table-center__turn">
              当前出牌：<strong>{seatLabel(currentTurn)}</strong>
              <span className="table-center__turn-sub">
                {currentTurn === 'south' ? '（你）' : '（AI）'}
              </span>
            </div>
          )}

          {!tributePanel && finishedOrder.length > 0 ? (
            <div className="table-center__ranks">
              {finishedOrder.map((seat, index) => (
                <span key={seat} className="chip chip--rank">
                  {POSITION_LABELS[index]}：{seatLabel(seat)}
                </span>
              ))}
            </div>
          ) : null}

          <div className="table-center__banner" title={banner}>
            {banner}
          </div>
        </div>
      </div>

      <section className="hand-dock">{children}</section>
    </div>
  );
}
