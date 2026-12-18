import { useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import type { Card, Level } from '../core/types';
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
  /** 理牌按钮文字（显示当前排序模式 / 方案序号） */
  sortLabel: string;
  /** 智能理牌分组视图（当前推荐方案）；缺省时按 cards 顺序平铺 */
  groups?: readonly HandGroup[];
  /** 智能选牌：开启后桌面有牌且未选牌时，点击一张牌自动凑齐能管上的组合 */
  smartSelect?: boolean;
  onToggleSmartSelect?: () => void;
  /** 点击牌组标签一键全选整组 */
  onSelectGroup?: (cards: readonly Card[]) => void;
  onToggleCard: (cardId: string) => void;
  onPlay: () => void;
  onPass: () => void;
  onSort: () => void;
  onHint: () => void;
}

/** 尚未测量到容器宽度时的兜底可用宽度 */
const FALLBACK_CONTAINER_WIDTH = 1120;

/**
 * 底部玩家手牌区：
 * - 手牌横向紧凑叠放（CSS 负边距），点击选中 / 取消多选，选中的牌向上浮起 20px
 * - 智能理牌分组视图按分组展示，组间留白并在组下方标注极简标签（点击标签一键全选整组）
 * - 使用 ResizeObserver 按容器实际可用宽度自适应计算牌宽 / 露出步长 / 分组间距，
 *   保证 27 张牌 + 所有分组标签 100% 完整呈现在屏幕内，绝不出现横向滚动条
 * - 交互按钮：【提示】【理牌】【智能选牌开关】【不出】【出牌】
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
  sortLabel,
  groups,
  smartSelect = true,
  onToggleSmartSelect,
  onSelectGroup,
  onToggleCard,
  onPlay,
  onPass,
  onSort,
  onHint,
}: PlayerHandProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [containerWidth, setContainerWidth] = useState(0);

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

  const groupCount = groups && groups.length > 0 ? groups.length : 1;
  const layout = useMemo(
    () =>
      computeHandLayout(
        Math.max(120, (containerWidth || FALLBACK_CONTAINER_WIDTH) - 8),
        cards.length,
        groupCount,
      ),
    [containerWidth, cards.length, groupCount],
  );

  const cardStyle = {
    '--card-w': `${BASE_HAND_CARD_WIDTH}px`,
    '--card-h': `${BASE_HAND_CARD_HEIGHT}px`,
  } as CSSProperties;
  const trackStyle = {
    '--slot-overlap': `${layout.overlap}px`,
    '--group-gap': `${layout.gap}px`,
    '--group-label-font': layout.cardWidth < 44 ? '8px' : layout.cardWidth < 60 ? '9px' : '10px',
    '--group-label-pad': layout.cardWidth < 44 ? '3px' : '6px',
    width: `${layout.totalWidth}px`,
  } as CSSProperties;

  const renderCard = (card: Card) => (
    <div
      key={card.id}
      className="player-hand__slot"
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
          onClick={isMyTurn ? (clicked) => onToggleCard(clicked.id) : undefined}
        />
      </div>
    </div>
  );

  return (
    <div className="player-hand">
      <div
        ref={containerRef}
        className="player-hand__cards"
        role="group"
        aria-label="我的手牌"
      >
        {cards.length === 0 ? (
          <div className="player-hand__empty">手牌已出完，等待其他玩家行动…</div>
        ) : groups && groups.length > 0 ? (
          <div className="player-hand__track player-hand__track--groups" style={trackStyle}>
            {groups.map((group, index) => (
              <div key={`${group.kind}-${index}`} className="player-hand__group">
                <div className="player-hand__group-cards">{group.cards.map(renderCard)}</div>
                <button
                  type="button"
                  className="player-hand__group-label"
                  onClick={() => onSelectGroup?.(group.cards)}
                  disabled={!isMyTurn || !onSelectGroup}
                  title={isMyTurn ? `点击全选整组（${group.label}）` : group.label}
                >
                  {group.label}
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="player-hand__track" style={trackStyle}>
            {cards.map(renderCard)}
          </div>
        )}
      </div>
      <div className="player-hand__bar">
        <span className="player-hand__you">
          南家 · 你（南北队）· 余 {cards.length} 张
        </span>
        <span className={`player-hand__hint player-hand__hint--${hintTone}`}>{hint}</span>
        <div className="player-hand__actions">
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onHint}
            disabled={!canHint}
            title="智能提示：优先推荐孤立单张 / 对子或低代价组合，不为了出单张拆散同花顺 / 炸弹 / 钢板 / 三连对（连续点击可切换）"
          >
            提示
          </button>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onSort}
            title="智能理牌：按大小排序 → 推荐方案 1/N → 方案 2/N … 循环切换"
          >
            {sortLabel}
          </button>
          {onToggleSmartSelect ? (
            <button
              type="button"
              className={`btn btn--ghost btn--toggle${smartSelect ? ' is-on' : ''}`}
              onClick={onToggleSmartSelect}
              aria-pressed={smartSelect}
              title="智能选牌：桌面有牌且未选牌时，点击一张牌自动凑齐能管上的组合（自动避开同花顺 / 炸弹里的牌）；关闭则为纯手动点选"
            >
              智能选牌 {smartSelect ? '开' : '关'}
            </button>
          ) : null}
          <button type="button" className="btn btn--ghost" onClick={onPass} disabled={!canPass}>
            不出
          </button>
          <button type="button" className="btn btn--primary" onClick={onPlay} disabled={!canPlay}>
            出牌
          </button>
        </div>
      </div>
    </div>
  );
}
