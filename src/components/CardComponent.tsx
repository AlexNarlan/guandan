import type { CSSProperties } from 'react';
import type { Card, Level, Suit } from '../core/types';
import { isJokerRank, isWildCard } from '../core/CardEvaluator';
import { formatCard } from '../core/Deck';

export type CardSize = 'sm' | 'md' | 'lg';

export interface CardComponentProps {
  card: Card;
  /** 当前级数：用于识别红桃级牌（逢人配）并显示金色皇冠徽章 */
  level: Level;
  selected?: boolean;
  size?: CardSize;
  faceDown?: boolean;
  onClick?: (card: Card) => void;
  className?: string;
  /** 额外的内联样式（如覆盖 --card-w / --card-h 做自适应缩放） */
  style?: CSSProperties;
}

const SUIT_SYMBOL: Record<Suit, string> = {
  spades: '♠',
  hearts: '♥',
  clubs: '♣',
  diamonds: '♦',
};

/**
 * 单张扑克牌：
 * - 红黑花色清晰（红桃 / 方块 / 大王为红色，黑桃 / 梅花 / 小王为黑色）
 * - 当前级牌的红桃（逢人配）带高亮金边 + 紧贴左下角边缘的“纯黑圆底 + 亮金皇冠”徽章，
 *   徽章尽量不侵入牌面中央，露出更多点数与花色，也不遮挡右侧相邻牌的点花色
 * - 选中时向上浮起 20px 并加投影（样式见 App.css 的 .card--selected）
 */
export function CardComponent({
  card,
  level,
  selected = false,
  size = 'md',
  faceDown = false,
  onClick,
  className = '',
  style,
}: CardComponentProps) {
  if (faceDown) {
    return (
      <div
        className={`card card--${size} card--back ${className}`.trim()}
        style={style}
        aria-hidden="true"
      />
    );
  }

  const wild = isWildCard(card, level);
  const joker = isJokerRank(card.rank);
  const isRed = joker
    ? card.rank === 'bigJoker'
    : card.suit === 'hearts' || card.suit === 'diamonds';
  const suitSymbol = joker ? '' : card.suit ? SUIT_SYMBOL[card.suit] : '';
  const rankText = joker ? (card.rank === 'bigJoker' ? '大王' : '小王') : card.rank;
  const label = `${formatCard(card)}${wild ? '（逢人配）' : ''}`;

  const classes = [
    'card',
    `card--${size}`,
    isRed ? 'card--red' : 'card--black',
    wild ? 'card--wild' : '',
    selected ? 'card--selected' : '',
    onClick ? 'card--clickable' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ');

  const content = (
    <>
      <span className="card__corner card__corner--top">
        <span className="card__rank">{rankText}</span>
        {joker ? null : <span className="card__suit">{suitSymbol}</span>}
      </span>
      {joker ? (
        <span className="card__center card__center--joker">{rankText}</span>
      ) : (
        <span className="card__center">{suitSymbol}</span>
      )}
      {joker ? null : (
        <span className="card__corner card__corner--bottom">
          <span className="card__rank">{rankText}</span>
          <span className="card__suit">{suitSymbol}</span>
        </span>
      )}
      {wild ? (
        <span className="card__crown" aria-hidden="true">
          ♛
        </span>
      ) : null}
    </>
  );

  if (!onClick) {
    return (
      <div className={classes} style={style} title={label} aria-label={label}>
        {content}
      </div>
    );
  }

  return (
    <button
      type="button"
      className={classes}
      style={style}
      onClick={() => onClick(card)}
      title={label}
      aria-label={label}
      aria-pressed={selected}
    >
      {content}
    </button>
  );
}
