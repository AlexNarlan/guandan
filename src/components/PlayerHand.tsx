import type { CSSProperties } from 'react';
import type { Card, Level } from '../core/types';
import type { HandGroup } from '../core/PatternSorter';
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
  /** 理牌按钮文字（显示当前排序模式） */
  sortLabel: string;
  /** 按牌型理顺模式下的分组视图；缺省时按 cards 顺序平铺 */
  groups?: readonly HandGroup[];
  onToggleCard: (cardId: string) => void;
  onPlay: () => void;
  onPass: () => void;
  onSort: () => void;
  onHint: () => void;
}

/** 大手牌（lg）单张宽度，与 App.css 的 .card--lg 一致 */
const LARGE_CARD_WIDTH = 92;
/** 常规叠放时每张牌露出的宽度 */
const PREFERRED_STEP = 52;
/** 手牌轨道期望能完整容纳的最大宽度（1440 宽桌面下约 1166px 可用） */
const MAX_TRACK_WIDTH = 1040;

/**
 * 根据手牌张数动态计算叠放步长（负的 margin-left）：
 * 牌少时保持舒适的 52px 露出宽度，牌多时收窄步长，保证 27 张牌在桌面视口中完整可见。
 */
function computeSlotOverlap(cardCount: number): number {
  if (cardCount <= 1) return 0;
  const fitStep = Math.floor((MAX_TRACK_WIDTH - LARGE_CARD_WIDTH) / (cardCount - 1));
  const step = Math.max(26, Math.min(PREFERRED_STEP, fitStep));
  return step - LARGE_CARD_WIDTH;
}

/**
 * 底部玩家手牌区：
 * - 手牌横向紧凑叠放（CSS 负边距），点击选中 / 取消多选，选中的牌向上浮起 20px
 * - 按牌型理顺模式下按分组展示，不同组之间留出明显间距并在组下方标注极简标签
 * - 交互按钮：【提示】【理牌】【不出】【出牌】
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
  onToggleCard,
  onPlay,
  onPass,
  onSort,
  onHint,
}: PlayerHandProps) {
  const overlap = computeSlotOverlap(cards.length);
  const renderCard = (card: Card) => (
    <div key={card.id} className="player-hand__slot">
      <CardComponent
        card={card}
        level={level}
        size="lg"
        selected={selectedIds.has(card.id)}
        onClick={isMyTurn ? (clicked) => onToggleCard(clicked.id) : undefined}
      />
    </div>
  );

  return (
    <div className="player-hand">
      <div className="player-hand__cards" role="group" aria-label="我的手牌">
        {cards.length === 0 ? (
          <div className="player-hand__empty">手牌已出完，等待其他玩家行动…</div>
        ) : groups && groups.length > 0 ? (
          <div
            className="player-hand__track player-hand__track--groups"
            style={{ '--slot-overlap': `${overlap}px` } as CSSProperties}
          >
            {groups.map((group, index) => (
              <div key={`${group.kind}-${index}`} className="player-hand__group">
                <div className="player-hand__group-cards">{group.cards.map(renderCard)}</div>
                <span className="player-hand__group-label">{group.label}</span>
              </div>
            ))}
          </div>
        ) : (
          <div
            className="player-hand__track"
            style={{ '--slot-overlap': `${overlap}px` } as CSSProperties}
          >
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
            title="检索能大过桌面的合法出牌方案（连续点击可切换）"
          >
            提示
          </button>
          <button type="button" className="btn btn--ghost" onClick={onSort} title="切换理牌方式">
            {sortLabel}
          </button>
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
