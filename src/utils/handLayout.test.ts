import { describe, expect, it } from 'vitest';
import {
  BASE_HAND_CARD_HEIGHT,
  BASE_HAND_CARD_WIDTH,
  computeHandLayout,
  PREFERRED_STEP,
} from './handLayout';

describe('computeHandLayout：手牌自适应排版（分组视图不横向溢出）', () => {
  const widths = [1440, 1200, 1000, 844, 667, 390];
  const groupCounts = [1, 2, 3, 5, 8, 10];

  for (const width of widths) {
    for (const groups of groupCounts) {
      it(`容器 ${width}px · ${groups} 组（27 张牌）总宽 100% 落在容器内`, () => {
        const layout = computeHandLayout(width, 27, groups);
        expect(layout.totalWidth).toBeLessThanOrEqual(width);
        expect(layout.cardWidth).toBeGreaterThan(0);
        expect(layout.cardHeight).toBeGreaterThan(0);
        expect(layout.step).toBeLessThanOrEqual(layout.cardWidth);
        expect(layout.overlap).toBe(layout.step - layout.cardWidth);
        expect(layout.scale).toBeCloseTo(layout.cardWidth / BASE_HAND_CARD_WIDTH, 5);
      });
    }
  }

  it('桌面宽屏分组视图保持较大牌面（无需大幅缩放）', () => {
    const desktop = computeHandLayout(1166, 27, 8);
    expect(desktop.totalWidth).toBeLessThanOrEqual(1166);
    expect(desktop.cardWidth).toBeGreaterThanOrEqual(70);
    expect(desktop.scale).toBeGreaterThanOrEqual(0.75);
    expect(desktop.cardWidth).toBeLessThanOrEqual(BASE_HAND_CARD_WIDTH);
  });

  it('手机横屏（844px）8 组也能完整容纳且不出现横向滚动', () => {
    const landscape = computeHandLayout(836, 27, 8);
    expect(landscape.totalWidth).toBeLessThanOrEqual(836);
    expect(landscape.cardWidth).toBeGreaterThanOrEqual(40);
  });

  it('牌少时保持偏好露出步长并居中铺开', () => {
    const layout = computeHandLayout(1200, 5, 1);
    expect(layout.cardWidth).toBe(BASE_HAND_CARD_WIDTH);
    expect(layout.step).toBe(PREFERRED_STEP);
    expect(layout.totalWidth).toBeLessThanOrEqual(1200);
  });

  it('空手牌返回零宽布局', () => {
    const empty = computeHandLayout(1000, 0, 1);
    expect(empty.totalWidth).toBe(0);
    expect(empty.overlap).toBe(0);
  });

  it('手机横屏矮屏可限制最大牌宽以压缩牌高，仍保持总宽不溢出', () => {
    const compact = computeHandLayout(844, 27, 8, 66);
    expect(compact.cardWidth).toBeLessThanOrEqual(66);
    expect(compact.cardWidth).toBeGreaterThanOrEqual(40);
    expect(compact.cardHeight).toBeLessThanOrEqual(
      Math.round((BASE_HAND_CARD_HEIGHT * 66) / BASE_HAND_CARD_WIDTH),
    );
    expect(compact.totalWidth).toBeLessThanOrEqual(844);
    expect(compact.overlap).toBe(compact.step - compact.cardWidth);
  });
});
