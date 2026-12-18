import { useState } from 'react';
import type { Card, Level, Rank } from '../core/types';
import { computeRemainingCards } from '../core/CardCounter';

export interface CardCounterProps {
  level: Level;
  /** 牌桌上已打出的明牌 */
  playedCards: readonly Card[];
  /** 人类玩家自己的手牌 */
  myHand: readonly Card[];
}

const RANK_TEXT: Partial<Record<Rank, string>> = {
  smallJoker: '小王',
  bigJoker: '大王',
};

function rankText(rank: Rank): string {
  return RANK_TEXT[rank] ?? rank;
}

/** 手机横屏等矮屏默认折叠记牌器，避免开局面板占用牌桌空间 */
function initialOpen(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return true;
  return !window.matchMedia('(max-height: 560px)').matches;
}

/**
 * 合规【记牌器】浮窗（固定在页面右上角，可折叠）：
 * - 仅根据“已打出的明牌 + 我的的手牌”做减法统计外面未知的剩余张数；
 * - 展开后为紧凑 3 列 × 5 行网格（如 大王/小王/A/K/Q 一列），控制浮层宽高，
 *   不遮挡东家头像与中央出牌舞台；
 * - 重点高亮大王、小王、A、K 与当前级牌。
 */
export function CardCounter({ level, playedCards, myHand }: CardCounterProps) {
  const [open, setOpen] = useState(initialOpen);
  const rows = computeRemainingCards(playedCards, myHand, level);
  const remainingTotal = rows.reduce((sum, row) => sum + row.remaining, 0);

  return (
    <aside className={`card-counter ${open ? '' : 'card-counter--collapsed'}`.trim()}>
      <button
        type="button"
        className="card-counter__toggle"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        title={`仅统计已打出的明牌 + 你的手牌（严禁作弊）：外面未知剩余 ${remainingTotal} 张`}
      >
        <span className="card-counter__icon" aria-hidden="true">
          🧮
        </span>
        记牌器
        <span className="card-counter__total" title="外面未知剩余总张数（= 108 − 已出明牌 − 你的手牌）">
          外面剩 {remainingTotal}
        </span>
        <span className="card-counter__caret" aria-hidden="true">
          {open ? '▾' : '▸'}
        </span>
      </button>
      {open ? (
        <ul className="card-counter__list" aria-label="外面未知的剩余牌张数">
          {rows.map((row) => (
            <li
              key={row.rank}
              className={[
                'card-counter__item',
                row.highlighted ? 'card-counter__item--highlight' : '',
                row.remaining === 0 ? 'card-counter__item--empty' : '',
              ]
                .filter(Boolean)
                .join(' ')}
              title={`${rankText(row.rank)}：共 ${row.total} 张，已见 ${row.seen} 张，剩余 ${row.remaining} 张`}
            >
              <span className="card-counter__rank">
                {rankText(row.rank)}
                {row.rank === level ? <em className="card-counter__level-tag">级</em> : null}
              </span>
              <span className="card-counter__count">{row.remaining}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </aside>
  );
}
