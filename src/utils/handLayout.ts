/**
 * 手牌自适应排版计算（纯函数，供 PlayerHand 与单元测试复用）
 *
 * 目标：无论平铺还是智能理牌分组视图，27 张牌 + 所有分组标签都 100% 完整呈现在
 * 容器实际可用宽度内，绝不出现横向滚动条；并把省下来的横向宽度优先让给牌面尺寸（scale）：
 * 1. 分组视图的「组间边界推进」按组内单牌步长的 GROUP_STEP_MULTIPLIER（3）倍计：
 *    组间自然适度堆叠（gap = 3×step − cardWidth，可为负），不再留出巨大空隙；
 * 2. 先尝试最大牌宽；宽度有富余时把露出步长放宽到 PREFERRED_STEP 为止；
 * 3. 宽度紧张时优先保住牌面宽度，只把露出步长压到 COMPACT_STEP_FLOOR；
 * 4. 极窄屏再按比例缩小牌面宽度 / 兜底等比缩放，保证总宽永不超过容器宽度。
 */

/** 大号手牌基准尺寸，与 App.css 的 .card--lg 一致 */
export const BASE_HAND_CARD_WIDTH = 92;
export const BASE_HAND_CARD_HEIGHT = 130;

/** 常规叠放时每张牌偏好的露出宽度 */
export const PREFERRED_STEP = 52;
/** 最小露出宽度（牌面宽度与步长同时紧张时优先保住牌面宽度） */
export const MIN_STEP = 16;
/** 宽度紧张时仍可接受的最小露出步长（低于此值才考虑缩小牌面宽度） */
const COMPACT_STEP_FLOOR = 10;
/** 极窄屏兜底的最小露出步长 */
const MIN_STEP_FLOOR = 4;
/** 极端情况下允许的最小牌面宽度 */
export const MIN_CARD_WIDTH = 24;
/** 组间边界推进 = GROUP_STEP_MULTIPLIER × 组内单牌步长（约 3 倍，允许组间自然堆叠） */
export const GROUP_STEP_MULTIPLIER = 3;

export interface HandLayout {
  /** 每张牌的显示宽度（已包含缩放） */
  readonly cardWidth: number;
  /** 每张牌的显示高度（已包含缩放） */
  readonly cardHeight: number;
  /** 相邻两张牌露出的宽度 */
  readonly step: number;
  /** 牌组之间的间距（= 3×step − cardWidth；负值表示组间自然堆叠） */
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

/** 组间间距：组间边界推进固定为组内 step 的 GROUP_STEP_MULTIPLIER 倍（可产生组间堆叠） */
function groupGapFor(cardWidth: number, step: number, groupCount: number): number {
  return groupCount > 1 ? GROUP_STEP_MULTIPLIER * step - cardWidth : 0;
}

/** 总宽 = 首张牌 + 各步长推进（组内 step、组间 3×step），与分组渲染的 CSS 边距严格等价 */
function layoutTotal(
  cardWidth: number,
  step: number,
  groupCount: number,
  totalCards: number,
): { gap: number; total: number } {
  const gap = groupGapFor(cardWidth, step, groupCount);
  const total =
    groupCount * cardWidth + (totalCards - groupCount) * step + (groupCount - 1) * gap;
  return { gap, total };
}

function makeLayout(
  cardWidth: number,
  step: number,
  groupCount: number,
  totalCards: number,
  availableWidth: number,
): HandLayout {
  let cw = Math.max(8, Math.floor(cardWidth));
  let st = Math.max(3, Math.min(cw, Math.floor(step)));
  let { gap, total } = layoutTotal(cw, st, groupCount, totalCards);

  // 兜底：整数取整后仍超出容器时整体等比缩小，绝不产生横向滚动
  if (total > availableWidth) {
    const factor = availableWidth / total;
    cw = Math.max(8, Math.floor(cw * factor));
    st = Math.max(3, Math.min(cw, Math.floor(st * factor)));
    ({ gap, total } = layoutTotal(cw, st, groupCount, totalCards));
    if (total > availableWidth) {
      const stepUnits = totalCards - groupCount + (groupCount - 1) * GROUP_STEP_MULTIPLIER;
      if (stepUnits > 0) {
        st = Math.max(3, Math.min(cw, Math.floor((availableWidth - cw) / stepUnits)));
        ({ gap, total } = layoutTotal(cw, st, groupCount, totalCards));
      }
      if (total > availableWidth) {
        cw = Math.max(8, cw - (total - availableWidth));
        st = Math.min(st, cw);
        ({ gap, total } = layoutTotal(cw, st, groupCount, totalCards));
      }
    }
  }

  const scale = cw / BASE_HAND_CARD_WIDTH;
  return {
    cardWidth: cw,
    cardHeight: Math.round(BASE_HAND_CARD_HEIGHT * scale),
    step: st,
    gap,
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
  // 总「步长单位」：组内相邻 (n-g) 个 step + 组间 (g-1) 个 3×step
  const stepUnits = n - g + (g - 1) * GROUP_STEP_MULTIPLIER;

  let cardWidth = maxWidth;
  let step: number;
  if (stepUnits <= 0) {
    // 单张手牌：直接按最大牌宽铺放
    step = cardWidth;
  } else {
    const comfortableStep = Math.floor((width - cardWidth) / stepUnits);
    if (comfortableStep >= MIN_STEP) {
      // 宽度富余：牌面保持最大，露出步长最多放宽到 PREFERRED_STEP（整体居中显示）
      step = Math.min(comfortableStep, PREFERRED_STEP);
    } else if (comfortableStep >= COMPACT_STEP_FLOOR) {
      // 宽度紧张：优先保住牌面尺寸（scale），只收窄露出步长
      step = comfortableStep;
    } else {
      // 极窄屏：退到紧凑步长下限并适度缩小牌面宽度
      step = COMPACT_STEP_FLOOR;
      cardWidth = clamp(width - step * stepUnits, MIN_CARD_WIDTH, maxWidth);
      if (width - step * stepUnits < MIN_CARD_WIDTH) {
        step = MIN_STEP_FLOOR;
        cardWidth = clamp(width - step * stepUnits, MIN_CARD_WIDTH, maxWidth);
      }
    }
  }

  cardWidth = clamp(cardWidth, 8, maxWidth);
  step = clamp(step, 3, cardWidth);
  return makeLayout(cardWidth, step, g, n, width);
}
