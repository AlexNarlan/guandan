import type { CSSProperties } from 'react';
import { formatCard, seatLabel, sortHand } from '../core/Deck';
import { describeExchanges, incomingTributeOf } from '../core/TributeFlow';
import type { TributeFlowState } from '../core/TributeFlow';
import { isReturnableCard } from '../core/TributeManager';
import { CardComponent } from './CardComponent';

export interface TributeDialogProps {
  flow: TributeFlowState;
  onSelect: (cardId: string) => void;
  onConfirm: () => void;
  onStartRound: () => void;
}

/** 弹窗内手牌最大宽度与单张 md 牌宽 */
const MAX_HAND_WIDTH = 760;
const CARD_WIDTH = 74;

function handOverlap(count: number): number {
  if (count <= 1) return 0;
  const step = Math.max(18, Math.min(46, Math.floor((MAX_HAND_WIDTH - CARD_WIDTH) / (count - 1))));
  return step - CARD_WIDTH;
}

/**
 * 进贡交互弹窗：
 * - return   ：人类还贡，高亮显示全部合法可选牌，点击选中后确认还出；
 * - priority ：人类作为双贡进贡大牌者，在两位赢家的还牌中优先挑选一张；
 * - summary  ：展示进贡 / 还贡明细（含全 AI 流程），等待“开始本局”。
 */
export function TributeDialog({ flow, onSelect, onConfirm, onStartRound }: TributeDialogProps) {
  const { stage, context, level } = flow;
  const selectedCard = flow.options.find((card) => card.id === flow.selectedId) ?? null;

  if (stage === 'return') {
    const incoming = incomingTributeOf(flow);
    const hand = sortHand(context.hands[flow.humanSeat], level);
    const optionIds = new Set(flow.options.map((card) => card.id));
    const fallback =
      flow.options.length > 0 && flow.options.every((card) => !isReturnableCard(card, level));
    const overlap = handOverlap(hand.length);
    return (
      <div className="overlay" role="dialog" aria-modal="true" aria-label="还贡">
        <div className="tribute-panel">
          <h2 className="tribute-panel__title">还贡 · 请选择一张牌还出</h2>
          <p className="tribute-panel__desc">
            {incoming
              ? `${seatLabel(incoming.from)} 向你进贡了 ${formatCard(incoming.card)}。`
              : ''}
            {fallback
              ? '你的手牌没有 ≤10 的可还牌，已放开最小牌（逢人配除外）可选，请点击高亮手牌。'
              : '请从高亮的手牌中选择一张点数不大于 10、且非逢人配的牌还出。'}
          </p>
          <div
            className="tribute-hand"
            style={{ '--tribute-overlap': `${overlap}px` } as CSSProperties}
          >
            {hand.map((card) => {
              const eligible = optionIds.has(card.id);
              return (
                <div key={card.id} className="tribute-hand__slot">
                  <CardComponent
                    card={card}
                    level={level}
                    size="md"
                    selected={flow.selectedId === card.id}
                    className={eligible ? 'card--eligible' : 'card--ineligible'}
                    onClick={eligible ? (clicked) => onSelect(clicked.id) : undefined}
                  />
                </div>
              );
            })}
          </div>
          <div className="tribute-panel__summary-line">
            合法可选 {flow.options.length} 张 · 已选：
            {selectedCard ? formatCard(selectedCard) : '未选择'}
          </div>
          <div className="tribute-panel__actions">
            <button
              type="button"
              className="btn btn--primary"
              disabled={!selectedCard}
              onClick={onConfirm}
            >
              确认还贡
            </button>
          </div>
        </div>
      </div>
    );
  }

  if (stage === 'priority') {
    return (
      <div className="overlay" role="dialog" aria-modal="true" aria-label="双贡优先挑选">
        <div className="tribute-panel">
          <h2 className="tribute-panel__title">双贡 · 优先挑选还贡牌</h2>
          <p className="tribute-panel__desc">
            你是进贡大牌者，享有优先挑选权：两位赢家分别还出一张牌，点击选择你想要的一张，另一张自动归进贡小牌者。
          </p>
          <div className="tribute-options">
            {flow.options.map((card, index) => {
              const source = flow.optionSources[index];
              return (
                <div key={card.id} className="tribute-option">
                  <CardComponent
                    card={card}
                    level={level}
                    size="md"
                    selected={flow.selectedId === card.id}
                    className="card--eligible"
                    onClick={(clicked) => onSelect(clicked.id)}
                  />
                  <span className="tribute-option__source">
                    {source ? `${seatLabel(source)} 的还牌` : '还牌'}
                  </span>
                </div>
              );
            })}
          </div>
          <div className="tribute-panel__summary-line">
            已选：{selectedCard ? formatCard(selectedCard) : '未选择'}
          </div>
          <div className="tribute-panel__actions">
            <button
              type="button"
              className="btn btn--primary"
              disabled={!selectedCard}
              onClick={onConfirm}
            >
              优先挑选{selectedCard ? `（${formatCard(selectedCard)}）` : ''}
            </button>
          </div>
        </div>
      </div>
    );
  }

  // summary：展示进贡 / 还贡明细
  const settlement = flow.settlement;
  const lines = settlement ? describeExchanges(settlement) : [];
  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-label="进贡明细">
      <div className="tribute-panel">
        <h2 className="tribute-panel__title">
          {context.resisted
            ? '抗贡成功'
            : context.mode === 'double'
              ? '双贡明细'
              : '单贡明细'}
        </h2>
        <p className="tribute-panel__desc">{settlement?.summary ?? ''}</p>
        {lines.length > 0 ? (
          <ul className="tribute-exchanges">
            {lines.map((line, index) => (
              <li key={index} className="tribute-exchange">
                {line}
              </li>
            ))}
          </ul>
        ) : null}
        {settlement ? (
          <div className="tribute-panel__first-lead">
            本局先出：<strong>{seatLabel(settlement.firstLead)}</strong>
          </div>
        ) : null}
        <div className="tribute-panel__actions">
          <button type="button" className="btn btn--primary" onClick={onStartRound}>
            开始第 {flow.roundNumber} 局
          </button>
        </div>
      </div>
    </div>
  );
}