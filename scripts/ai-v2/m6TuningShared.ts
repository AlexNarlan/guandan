/** M6 调参 / 保留集 / 难度档基准共用的默认常量与格式化工具 */

export const M6_DEFAULTS = Object.freeze({
  /** 调参随机种子（同种子跑两次结果完全一致） */
  seed: 18705,
  /** 局部搜索轮数（工程约束：8~10 轮） */
  rounds: 8,
  /** 每轮评估副牌数（工程约束：100~120 副；useSearch=false） */
  deals: 110,
  /** 调参牌基础种子（与保留集、难度档基准的牌不重叠） */
  tuneDealSeedBase: 20260701,
  /** 保留集副牌数（工程约束：400 副） */
  holdoutDeals: 400,
  /** 保留集牌基础种子（未参与调参） */
  holdoutDealSeedBase: 20260913,
  /** 三档互打验收每场副牌数（工程约束：400 副） */
  difficultyDeals: 400,
  /** 三档互打验收牌基础种子 */
  difficultyDealSeedBase: 20261111,
  /** 接受候选的最小平均净升级分优势 */
  minImprovement: 0.05,
});

export function formatParams(params: Readonly<Record<string, number>>): string {
  return JSON.stringify(params);
}
