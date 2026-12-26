import { useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react';
import type { Card, Level } from '../core/types';
import { seatLabel } from '../core/Deck';
import { groupCardsKey } from '../core/PatternSorter';
import type { HandGroup } from '../core/PatternSorter';
import {
  BASE_HAND_CARD_HEIGHT,
  BASE_HAND_CARD_WIDTH,
  computeHandLayout,
} from '../utils/handLayout';
import { CardComponent } from './CardComponent';

export interface PlayerHandProps {
  /** 按当前理牌顺序排列的手牌 */
  cards: readonly Card[];
  level: Level;
  /** 已被选中的牌 id 集合 */
  selectedIds: ReadonlySet<string>;
  /** 是否轮到人类玩家操作（未轮到时手牌不可点击） */
  isMyTurn: boolean;
  canPlay: boolean;
  canPass: boolean;
  /** 轮到人类行动时可点击【提示】 */
  canHint: boolean;
  /** 选牌提示（牌型 / 是否可出） */
  hint: string;
  hintTone: 'info' | 'ok' | 'warn';
  /** 人类已出完牌、本局尚未结束的自动观战态（仅影响空手牌文案） */
  spectating?: boolean;
  /**
   * 南家最近两轮出牌摘要（文本）：
   * - previousTurn：上一轮（已结束牌墩）该座位的出牌 / 不出；
   * - currentTurn：本轮当前动作（出牌 / 不出）。
   * 二者均缺省（undefined）时不展示；null 表示该轮暂无记录（展示「—」）。
   */
  previousTurn?: string | null;
  currentTurn?: string | null;
  /** 理牌按钮文字（显示当前策略名 / 方案序号） */
  sortLabel: string;
  /** 智能理牌分组视图（当前推荐方案）；缺省时按 cards 顺序平铺 */
  groups?: readonly HandGroup[];
  /**
   * 还贡选牌态：仅这些牌 id 合规可点击（金色高亮），其余牌置灰变暗防误触；
   * 缺省表示普通出牌态，不做合规限制。
   */
  eligibleIds?: ReadonlySet<string>;
  /** 已锁定的牌组标识集合（groupCardsKey）；锁定组固定在左侧，切换方案时保持不动 */
  lockedGroupKeys?: ReadonlySet<string>;
  /** 点击牌组标签一键全选整组 */
  onSelectGroup?: (cards: readonly Card[]) => void;
  /** 点击牌组锁头图标：锁定 / 解锁该牌组 */
  onToggleLockGroup?: (group: HandGroup) => void;
  /**
   * 划牌多选：划过多张牌时按区间精准切换选中状态
   * （select = true 整段选中 / false 整段取消选中；baseSelectedIds 为起划前的选中快照）
   */
  onRangeSelect?: (
    cardIds: readonly string[],
    select: boolean,
    baseSelectedIds: ReadonlySet<string>,
  ) => void;
  onToggleCard: (cardId: string) => void;
  onPlay: () => void;
  onPass: () => void;
  /** 取消当前选中的牌（按钮位于【出牌】左侧） */
  onCancel: () => void;
  canCancel: boolean;
  onSort: () => void;
  onHint: () => void;
}

/** 尚未测量到容器宽度时的兜底可用宽度 */
const FALLBACK_CONTAINER_WIDTH = 1120;
/** 手机横屏等矮屏下的手牌最大显示宽度（等比缩小牌高，保证一屏完整呈现） */
const COMPACT_HAND_CARD_WIDTH = 66;

/** 划牌多选进行中的状态（挂在 ref 上，不触发额外渲染） */
interface DragSelectState {
  readonly pointerId: number;
  readonly startIdx: number;
  currentIdx: number;
  readonly startSelected: boolean;
  /** 起划瞬间的选中快照：用于精确还原区间之外的选中状态 */
  readonly baseSelected: ReadonlySet<string>;
  /** 是否已划到另一张牌（>= 2 张才算划牌，否则按轻点处理） */
  moved: boolean;
}

/** 从事件目标向上查找牌槽上的 data-card-index */
function cardIndexFromTarget(target: EventTarget | Element | null): number | null {
  if (!(target instanceof Element)) return null;
  const slot = target.closest<HTMLElement>('[data-card-index]');
  if (!slot) return null;
  const raw = slot.dataset.cardIndex;
  if (raw === undefined) return null;
  const index = Number(raw);
  return Number.isInteger(index) && index >= 0 ? index : null;
}

/**
 * 底部玩家手牌区：
 * - 顶部贴紧一条紧凑横向工具条：你 · 余牌张数 + 选牌提示 + 【智能理牌】【提示】【不出】【出牌】
 *   （【智能理牌】在最左侧，【提示】在其右侧，按钮间距放宽防误触）
 * - 手牌横向紧凑叠放（CSS 负边距），点击选中 / 取消多选，选中的牌向上浮起
 * - 智能理牌分组视图按分组展示，组间仅保留约 3 倍单牌步长的自然堆叠边界，
 *   省下的横向宽度让给牌面尺寸，并在组下方标注极简标签（点击标签一键全选整组）；
 *   标签旁有紧凑锁头按钮：锁定后该组固定排在最左，切换方案时保持不动
 * - 支持电脑鼠标左键拖拽 / iPhone 触屏滑动横向划过多张牌连续选中或取消选中
 *   （Pointer Events + elementFromPoint 读取 data-card-index；轻点仍走原有的单点 / 智能选牌逻辑）
 * - 使用 ResizeObserver 按容器实际可用宽度自适应计算牌宽 / 露出步长 / 分组间距，
 *   保证 27 张牌 + 所有分组标签 100% 完整呈现在屏幕内，绝不出现横向滚动条
 */
export function PlayerHand({
  cards,
  level,
  selectedIds,
  isMyTurn,
  canPlay,
  canPass,
  canHint,
  hint,
  hintTone,
  spectating = false,
  previousTurn,
  currentTurn,
  sortLabel,
  groups,
  eligibleIds,
  lockedGroupKeys,
  onSelectGroup,
  onToggleLockGroup,
  onRangeSelect,
  onToggleCard,
  onPlay,
  onPass,
  onCancel,
  canCancel,
  onSort,
  onHint,
}: PlayerHandProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [containerWidth, setContainerWidth] = useState(0);
  const [compactViewport, setCompactViewport] = useState(
    () =>
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(max-height: 560px)').matches,
  );

  /** 当前展示顺序下的扁平牌序列（与 data-card-index 一一对应） */
  const orderedCards = useMemo(() => {
    if (groups && groups.length > 0) return groups.flatMap((group) => [...group.cards]);
    return [...cards];
  }, [cards, groups]);
  const cardIndexById = useMemo(() => {
    const map = new Map<string, number>();
    orderedCards.forEach((card, index) => map.set(card.id, index));
    return map;
  }, [orderedCards]);

  // 划牌多选期间（原生 window 监听器内）需要始终读取最新的牌序 / 选中状态 / 回调
  const orderedCardsRef = useRef(orderedCards);
  const selectedIdsRef = useRef(selectedIds);
  const isMyTurnRef = useRef(isMyTurn);
  const onRangeSelectRef = useRef(onRangeSelect);
  useEffect(() => {
    orderedCardsRef.current = orderedCards;
    selectedIdsRef.current = selectedIds;
    isMyTurnRef.current = isMyTurn;
    onRangeSelectRef.current = onRangeSelect;
  }, [orderedCards, selectedIds, isMyTurn, onRangeSelect]);

  const [dragging, setDragging] = useState(false);
  const dragRef = useRef<DragSelectState | null>(null);
  const cleanupDragRef = useRef<(() => void) | null>(null);
  /** 划牌结束后抑制紧随其后的 click，避免误触发单点 / 智能选牌 */
  const suppressClickRef = useRef(false);

  useEffect(() => {
    return () => {
      cleanupDragRef.current?.();
      cleanupDragRef.current = null;
      dragRef.current = null;
    };
  }, []);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const update = () => setContainerWidth(element.clientWidth);
    update();
    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(update);
      observer.observe(element);
      return () => observer.disconnect();
    }
    window.addEventListener('resize', update);
    return () => window.removeEventListener('resize', update);
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
    const query = window.matchMedia('(max-height: 560px)');
    const update = () => setCompactViewport(query.matches);
    update();
    query.addEventListener?.('change', update);
    return () => query.removeEventListener?.('change', update);
  }, []);

  const groupCount = groups && groups.length > 0 ? groups.length : 1;
  const layout = useMemo(
    () =>
      computeHandLayout(
        Math.max(120, (containerWidth || FALLBACK_CONTAINER_WIDTH) - 8),
        cards.length,
        groupCount,
        compactViewport ? COMPACT_HAND_CARD_WIDTH : undefined,
      ),
    [containerWidth, cards.length, groupCount, compactViewport],
  );

  const cardStyle = {
    '--card-w': `${BASE_HAND_CARD_WIDTH}px`,
    '--card-h': `${BASE_HAND_CARD_HEIGHT}px`,
  } as CSSProperties;
  const trackStyle = {
    '--slot-overlap': `${layout.overlap}px`,
    '--group-gap': `${layout.gap}px`,
    // 牌组下方按钮（牌型标签/锁头）整体放大 30%，更易点按
    '--group-label-font': layout.cardWidth < 44 ? '10.4px' : layout.cardWidth < 60 ? '11.7px' : '13px',
    '--group-label-pad': layout.cardWidth < 44 ? '4px' : '8px',
    width: `${layout.totalWidth}px`,
  } as CSSProperties;

  /**
   * 依据指针坐标定位牌序号：
   * 优先 document.elementFromPoint(e.clientX, e.clientY) 命中牌槽并读取 data-card-index；
   * 若命中不到（手指略微滑出牌面纵向范围 / 浏览器返回非牌面元素），按牌槽横坐标兜底。
   */
  function cardIndexAtPoint(clientX: number, clientY: number): number | null {
    if (typeof document === 'undefined') return null;
    const hit = document.elementFromPoint(clientX, clientY);
    const fromHit = cardIndexFromTarget(hit);
    if (fromHit !== null && fromHit < orderedCardsRef.current.length) return fromHit;
    const container = containerRef.current;
    if (!container) return null;
    const bounds = container.getBoundingClientRect();
    if (clientY < bounds.top - 56 || clientY > bounds.bottom + 56) return null;
    const slots = container.querySelectorAll<HTMLElement>('[data-card-index]');
    let picked: number | null = null;
    let pickedLeft = -Infinity;
    slots.forEach((slot) => {
      const rect = slot.getBoundingClientRect();
      if (clientX < rect.left || rect.left < pickedLeft) return;
      const index = Number(slot.dataset.cardIndex);
      if (!Number.isInteger(index) || index < 0) return;
      picked = index;
      pickedLeft = rect.left;
    });
    return picked;
  }

  function applyRangeSelection(drag: DragSelectState, index: number): void {
    const handler = onRangeSelectRef.current;
    if (!handler) return;
    // 划回起点：恢复起划前的选中状态，仍按轻点流程处理
    if (index === drag.startIdx) {
      drag.moved = false;
      handler([], !drag.startSelected, drag.baseSelected);
      return;
    }
    drag.moved = true;
    const lo = Math.min(drag.startIdx, index);
    const hi = Math.max(drag.startIdx, index);
    const ids: string[] = [];
    for (let i = lo; i <= hi; i += 1) {
      const card = orderedCardsRef.current[i];
      if (card) ids.push(card.id);
    }
    handler(ids, !drag.startSelected, drag.baseSelected);
  }

  function handlePointerDown(event: ReactPointerEvent<HTMLDivElement>): void {
    if (!isMyTurnRef.current || !onRangeSelectRef.current) return;
    // 仅响应鼠标左键 / 触屏 / 触控笔主按钮
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    suppressClickRef.current = false;
    const index = cardIndexFromTarget(event.target);
    if (index === null || index >= orderedCardsRef.current.length) return;
    const card = orderedCardsRef.current[index];
    if (!card) return;

    cleanupDragRef.current?.();
    const drag: DragSelectState = {
      pointerId: event.pointerId,
      startIdx: index,
      currentIdx: index,
      startSelected: selectedIdsRef.current.has(card.id),
      baseSelected: selectedIdsRef.current,
      moved: false,
    };
    dragRef.current = drag;

    const handleMove = (moveEvent: PointerEvent): void => {
      const active = dragRef.current;
      if (!active || moveEvent.pointerId !== active.pointerId) return;
      const nextIndex = cardIndexAtPoint(moveEvent.clientX, moveEvent.clientY);
      if (nextIndex === null || nextIndex >= orderedCardsRef.current.length) return;
      if (nextIndex === active.currentIdx) return;
      // 真正划过到另一张牌时才进入拖拽视觉态（避免轻点按下时牌面抖动）
      setDragging(true);
      active.currentIdx = nextIndex;
      applyRangeSelection(active, nextIndex);
    };

    const handleEnd = (endEvent: PointerEvent): void => {
      const active = dragRef.current;
      if (!active || endEvent.pointerId !== active.pointerId) return;
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleEnd);
      window.removeEventListener('pointercancel', handleEnd);
      cleanupDragRef.current = null;
      dragRef.current = null;
      setDragging(false);
      if (active.moved) {
        suppressClickRef.current = true;
        // click 在 pointerup 之后同步派发，下一个宏任务再解除抑制
        window.setTimeout(() => {
          suppressClickRef.current = false;
        }, 80);
      }
    };

    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleEnd);
    window.addEventListener('pointercancel', handleEnd);
    cleanupDragRef.current = () => {
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleEnd);
      window.removeEventListener('pointercancel', handleEnd);
    };
  }

  const renderCard = (card: Card) => {
    const cardIndex = cardIndexById.get(card.id) ?? 0;
    // 还贡选牌态：合规牌金色高亮可点，不合规牌置灰变暗防误触
    const eligible = eligibleIds === undefined || eligibleIds.has(card.id);
    const eligibilityClass =
      eligibleIds === undefined ? undefined : eligible ? 'card--eligible' : 'card--ineligible';
    return (
      <div
        key={card.id}
        className="player-hand__slot"
        data-card-index={cardIndex}
        style={{ width: `${layout.cardWidth}px`, height: `${layout.cardHeight}px` }}
      >
        <div
          className="player-hand__card-scale"
          style={{
            width: `${BASE_HAND_CARD_WIDTH}px`,
            height: `${BASE_HAND_CARD_HEIGHT}px`,
            transform: `scale(${layout.scale})`,
          }}
        >
          <CardComponent
            card={card}
            level={level}
            size="lg"
            selected={selectedIds.has(card.id)}
            style={cardStyle}
            className={eligibilityClass}
            onClick={
              isMyTurn && eligible
                ? (clicked) => {
                    if (suppressClickRef.current) {
                      suppressClickRef.current = false;
                      return;
                    }
                    onToggleCard(clicked.id);
                  }
                : undefined
            }
          />
        </div>
      </div>
    );
  };

  return (
    <div className="player-hand">
      <div className="player-hand__bar">
        <span className="player-hand__you" title="南家（你）· 当前手牌张数">
          <span className="seat__badge">{seatLabel('south')}</span>你 · 余{' '}
          <strong>{cards.length}</strong> 张
        </span>
        {previousTurn !== undefined || currentTurn !== undefined ? (
          <span className="player-hand__turns" aria-label="南家最近两轮出牌记录">
            <span
              className="player-hand__turn player-hand__turn--previous"
              title="上一轮（已结束牌墩）的出牌记录"
            >
              上轮：{previousTurn ?? '—'}
            </span>
            <span
              className="player-hand__turn player-hand__turn--current"
              title="当前轮的出牌记录"
            >
              本轮：{currentTurn ?? '—'}
            </span>
          </span>
        ) : null}
        <span className={`player-hand__hint player-hand__hint--${hintTone}`}>{hint}</span>
        <div className="player-hand__actions">
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onSort}
            title="智能理牌：按大小排序 → 各策略方案循环切换（按钮上显示当前策略名与方案序号）"
          >
            {sortLabel}
          </button>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onHint}
            disabled={!canHint}
            title="智能提示：优先推荐孤立单张 / 对子或低代价组合，不为了出单张拆散同花顺 / 炸弹 / 钢板 / 三连对（连续点击可切换）"
          >
            提示
          </button>
          <button type="button" className="btn btn--ghost" onClick={onPass} disabled={!canPass}>
            不出
          </button>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onCancel}
            disabled={!canCancel}
            title="取消当前选中的牌"
          >
            取消
          </button>
          <button type="button" className="btn btn--primary" onClick={onPlay} disabled={!canPlay}>
            出牌
          </button>
        </div>
      </div>
      <div
        ref={containerRef}
        className={`player-hand__cards${dragging ? ' player-hand__cards--dragging' : ''}`}
        role="group"
        aria-label="我的手牌"
        onPointerDown={handlePointerDown}
      >
        {cards.length === 0 ? (
          <div className="player-hand__empty">
            {spectating
              ? '你已出完牌 · 自动观战：已亮出剩余玩家手牌（AI 之间仍保持盲打隔离）'
              : '手牌已出完，等待其他玩家行动…'}
          </div>
        ) : groups && groups.length > 0 ? (
          <div className="player-hand__track player-hand__track--groups" style={trackStyle}>
            {groups.map((group, index) => {
              const groupKey = groupCardsKey(group.cards);
              const locked = lockedGroupKeys?.has(groupKey) ?? false;
              return (
                <div
                  key={`${group.kind}-${index}-${groupKey}`}
                  className={`player-hand__group${locked ? ' player-hand__group--locked' : ''}`}
                >
                  <div className="player-hand__group-cards">{group.cards.map(renderCard)}</div>
                  <div className="player-hand__group-tags">
                    {group.cards.length > 1 ? (
                      <button
                        type="button"
                        className="player-hand__group-label"
                        onClick={() => onSelectGroup?.(group.cards)}
                        disabled={!isMyTurn || !onSelectGroup}
                        title={isMyTurn ? `点击全选整组（${group.label}）` : group.label}
                      >
                        {group.label}
                      </button>
                    ) : null}
                    {onToggleLockGroup ? (
                      <button
                        type="button"
                        className={`player-hand__group-lock${locked ? ' is-locked' : ''}`}
                        onClick={() => onToggleLockGroup(group)}
                        title={
                          locked
                            ? `解锁该牌组（${group.label}）：恢复参与整体智能理牌`
                            : `锁定该牌组（${group.label}）：切换理牌方案时保持不动`
                        }
                        aria-pressed={locked}
                        aria-label={locked ? `解锁牌组 ${group.label}` : `锁定牌组 ${group.label}`}
                      >
                        {locked ? '🔒' : '🔓'}
                      </button>
                    ) : null}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="player-hand__track" style={trackStyle}>
            {cards.map(renderCard)}
          </div>
        )}
      </div>
    </div>
  );
}
