/**
 * 手牌自适应排版计算（纯函数，供 PlayerHand 与单元测试复用）
 *
 * 目标：无论平铺还是智能理牌分组视图，27 张牌 + 所有分组标签都 100% 完整呈现在
 * 容器实际可用宽度内，绝不出现横向滚动条：
 * 1. 先按舒适宽度（卡牌 92px、露出步长 ≤52px、分组间距 6~18px）尝试；
 * 2. 放不下时先收窄重叠步长（更紧凑叠放）；
 * 3. 步长收到下限后按比例缩小卡牌显示宽度（整体等比缩放牌面）；
 * 4. 最后兜底整体等比缩放，保证总宽度永不超过容器宽度。
 */

/** 大号手牌基准尺寸，与 App.css 的 .card--lg 一致 */
export const BASE_HAND_CARD_WIDTH = 92;
export const BASE_HAND_CARD_HEIGHT = 130;

/** 常规叠放时每张牌偏好的露出宽度 */
export const PREFERRED_STEP = 52;
/** 最小露出宽度（再小就优先缩牌面宽度而不是继续压扁） */
export const MIN_STEP = 16;
/** 极端情况下允许的最小牌面宽度 */
export const MIN_CARD_WIDTH = 24;

export interface HandLayout {
  /** 每张牌的显示宽度（已包含缩放） */
  readonly cardWidth: number;
  /** 每张牌的显示高度（已包含缩放） */
  readonly cardHeight: number;
  /** 相邻两张牌露出的宽度 */
  readonly step: number;
  /** 牌组之间的间距 */
  readonly gap: number;
  /** 牌面缩放比例（相对 92 × 130） */
  readonly scale: number;
  /** 相邻牌的负 margin-left（= step - cardWidth） */
  readonly overlap: number;
  /** 整个手牌轨道占用的总宽度 */
  readonly totalWidth: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function makeLayout(
  cardWidth: number,
  step: number,
  gap: number,
  groupCount: number,
  totalCards: number,
  availableWidth: number,
): HandLayout {
  let cw = Math.max(8, cardWidth);
  let st = Math.max(3, Math.min(cw, step));
  let gp = Math.max(0, gap);
  let total = groupCount * cw + (totalCards - groupCount) * st + (groupCount - 1) * gp;

  // 兜底：整数取整后仍超出容器时，整体等比缩小，绝不产生横向滚动
  if (total > availableWidth) {
    const factor = availableWidth / total;
    cw = Math.max(8, Math.floor(cw * factor));
    st = Math.max(3, Math.floor(st * factor));
    gp = gp > 0 ? Math.max(2, Math.floor(gp * factor)) : 0;
    total = groupCount * cw + (totalCards - groupCount) * st + (groupCount - 1) * gp;
    if (total > availableWidth) {
      const excess = total - availableWidth;
      cw = Math.max(8, cw - Math.ceil(excess / groupCount) - 1);
      st = Math.min(st, cw);
      total = groupCount * cw + (totalCards - groupCount) * st + (groupCount - 1) * gp;
    }
  }

  const scale = cw / BASE_HAND_CARD_WIDTH;
  return {
    cardWidth: cw,
    cardHeight: Math.round(BASE_HAND_CARD_HEIGHT * scale),
    step: st,
    gap: gp,
    scale,
    overlap: st - cw,
    totalWidth: total,
  };
}

/**
 * 根据容器实际可用宽度、手牌总张数与分组数计算自适应排版参数。
 * @param availableWidth 容器实际可用宽度（px）
 * @param totalCards 手牌总张数（如 27）
 * @param groupCount 分组数量；平铺视图传 1
 * @param maxCardWidth 允许的最大牌面宽度；矮屏（手机横屏）可传更小值以压缩牌高
 */
export function computeHandLayout(
  availableWidth: number,
  totalCards: number,
  groupCount: number,
  maxCardWidth: number = BASE_HAND_CARD_WIDTH,
): HandLayout {
  const width = Math.max(120, Math.floor(availableWidth));
  const n = Math.max(0, Math.floor(totalCards));
  const maxWidth = clamp(Math.floor(maxCardWidth), MIN_CARD_WIDTH, BASE_HAND_CARD_WIDTH);
  if (n === 0) {
    return {
      cardWidth: maxWidth,
      cardHeight: Math.round(BASE_HAND_CARD_HEIGHT * (maxWidth / BASE_HAND_CARD_WIDTH)),
      step: maxWidth,
      gap: 0,
      scale: maxWidth / BASE_HAND_CARD_WIDTH,
      overlap: 0,
      totalWidth: 0,
    };
  }
  const g = clamp(Math.floor(groupCount) || 1, 1, n);
  let gap = g > 1 ? clamp(Math.round(width * 0.015), 6, 18) : 0;

  // 每张牌独立成组（或只有 1 张牌）：按组数均分宽度
  if (n <= g) {
    let cardWidth = Math.floor((width - (g - 1) * gap) / g);
    if (cardWidth < MIN_CARD_WIDTH) {
      gap = g > 1 ? 4 : 0;
      cardWidth = Math.floor((width - (g - 1) * gap) / g);
    }
    cardWidth = clamp(cardWidth, 8, maxWidth);
    return makeLayout(cardWidth, cardWidth, gap, g, n, width);
  }

  let cardWidth = maxWidth;
  let step = Math.floor((width - (g - 1) * gap - g * cardWidth) / (n - g));

  if (step > PREFERRED_STEP) {
    // 牌不多：保持舒适露出宽度，整体居中显示
    step = PREFERRED_STEP;
  } else if (step < MIN_STEP) {
    // 放不下：先把露出步长收到下限，再按比例缩小牌面宽度
    step = MIN_STEP;
    cardWidth = Math.floor((width - (g - 1) * gap - (n - g) * step) / g);
    if (cardWidth < MIN_CARD_WIDTH + 12) {
      // 更窄的屏幕：进一步收窄露出宽度以保住牌面可读性
      step = 12;
      cardWidth = Math.floor((width - (g - 1) * gap - (n - g) * step) / g);
    }
    if (cardWidth < MIN_CARD_WIDTH && g > 1) {
      gap = 4;
      cardWidth = Math.floor((width - (g - 1) * gap - (n - g) * step) / g);
    }
  }

  cardWidth = clamp(cardWidth, MIN_CARD_WIDTH, maxWidth);
  step = clamp(step, 4, cardWidth);
  return makeLayout(cardWidth, step, gap, g, n, width);
}
