import { formatCard, seatLabel } from '../core/Deck';
import { describeExchanges, incomingTributeOf } from '../core/TributeFlow';
import type { TributeFlowState } from '../core/TributeFlow';
import { isReturnableCard } from '../core/TributeManager';

export interface TributeDialogProps {
  flow: TributeFlowState;
  onConfirm: () => void;
  onStartRound: () => void;
}

/**
 * 进贡交互面板（标准规则）：
 * - return   ：人类还贡——紧凑悬浮在桌面中央，直接对照底部【智能理牌】后的手牌
 *              （高亮可选牌 / 置灰不可选牌），在下方手牌中点选后点【确认还贡】；
 * - summary  ：展示进贡 / 还贡明细（含全 AI 流程），等待“开始本局”（全屏遮罩弹窗）。
 *
 * 标准双贡还牌一一对应（头游→大贡者、二游→小贡者），不再有“大贡者优先挑牌”交互。
 * return 阶段不使用全屏遮罩，底部 PlayerHand 手牌区与
 * 【智能理牌 / 策略切换 / 锁定】工具栏始终保持可见、可交互。
 */
export function TributeDialog({ flow, onConfirm, onStartRound }: TributeDialogProps) {
  const { stage, context, level } = flow;
  const selectedCard = flow.options.find((card) => card.id === flow.selectedId) ?? null;

  if (stage === 'return') {
    const incoming = incomingTributeOf(flow);
    const fallback =
      flow.options.length > 0 && flow.options.every((card) => !isReturnableCard(card, level));
    return (
      <div className="tribute-center tribute-center--return" role="dialog" aria-label="还贡">
        <div className="tribute-center__head">
          <span className="tribute-center__title">还贡 · 请选一张牌还出</span>
          <span className="tribute-center__selected">
            已选：<strong>{selectedCard ? formatCard(selectedCard) : '未选择'}</strong>
          </span>
        </div>
        <p className="tribute-center__desc">
          {incoming ? `${seatLabel(incoming.from)} 进贡 ${formatCard(incoming.card)}。` : ''}
          {fallback
            ? '没有 ≤10 的可还牌，已放开最小牌（逢人配除外）。'
            : '在下方高亮手牌（≤10 且非逢人配）中点选，可随时点【智能理牌】对照牌型；置灰牌不可还。'}
        </p>
        <div className="tribute-center__actions">
          <span className="tribute-center__count">合法可选 {flow.options.length} 张</span>
          <button
            type="button"
            className="btn btn--primary btn--compact"
            disabled={!selectedCard}
            onClick={onConfirm}
          >
            确认还贡
          </button>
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