/**
 * MatchEquity — 整场（打过 A）视角的权益表（动态规划精确解）
 *
 * 背景（Phase 7 调参 / 审计补充意见）：
 *   单局净升级分只在「离 A 还远」时近似等价于整场胜率。层级不同时并不等价：
 *   - 双方都在 K（打我方级牌）时，赢 +1/+2/+3 都只是把「我方级数」封顶到 A → 整场胜率完全相同；
 *   - 打我方 A 时，+1（一四名，搭档末游）**不能过 A**（留在 A 重打），+2/+3（搭档非末游）才是 100%。
 *   → rollout 改判层的终局收益应改为「打完这局后的整场胜率」（本表查找），而不是 ±1/2/3。
 *
 * 状态：(我方级数, 对方级数, 本局是否打我方级牌 activeIsMine)。共 13×13×2 = 338 个状态。
 * 规则（与 `GameRound.advanceTeamLevels` 一致）：
 *   - 胜方只推进**自己**的级数（+upgrade，封顶到 A）；败方不变；下一局 active = 胜方的新级数；
 *   - 过 A 条件（三个缺一不可）：本局所打级数 = A、胜方自己是 A、搭档非末游（upgrade ≥ 2）；
 *   - 无「三次不过降级」（当前引擎规则）；若将来加入，需要把失败计数并入状态。
 * 转移概率：
 *   - P(我方胜) = roundWinRate（默认 0.5，双方实力相当）；
 *   - 胜方升级数分布 upgradeDistribution（条件于胜；默认 {1:0.66, 2:0.18, 3:0.16}，由审计表反推标定：
 *     可复现审计「2 对 2 → 53.5/57.1/60.6；K 对 K 同值 62.5；A 对 K → 62.5/100/100」）；
 *   - 败局对手升级数分布缺省同 upgradeDistribution（对称假设）。
 */

import { NORMAL_RANKS } from '../types';
import type { Level } from '../types';

export type MatchSide = 'me' | 'opp';

/** 胜局升级数条件分布（+1/+2/+3，和 = 1） */
export interface UpgradeDistribution {
  readonly 1: number;
  readonly 2: number;
  readonly 3: number;
}

export interface MatchEquityOptions {
  /** 每局我方胜率（双方实力相当 = 0.5） */
  readonly roundWinRate?: number;
  /** 胜局时升级数条件分布；缺省 `DEFAULT_UPGRADE_DISTRIBUTION`（审计表标定值） */
  readonly upgradeDistribution?: UpgradeDistribution;
  /** 败局时对手升级数条件分布；缺省同 `upgradeDistribution`（对称假设） */
  readonly lossUpgradeDistribution?: UpgradeDistribution;
  /**
   * 打 A 是否要求「搭档非末游」（upgrade ≥ 2）才过 A。默认 true（标准规则 / 审计口径）。
   * false 时退化为「打 A 任意获胜即过 A」（旧引擎行为，仅用于对照）。
   */
  readonly passARequiresNonLastPartner?: boolean;
}

/** 整场权益表默认升级分布（由审计表反推：53.5/57.1/60.7 与 A vs K=62.7%，拟合误差 < 0.003） */
export const DEFAULT_UPGRADE_DISTRIBUTION: UpgradeDistribution = Object.freeze({
  1: 0.66,
  2: 0.18,
  3: 0.16,
});

export interface MatchEquityState {
  /** 我方当前级数 */
  readonly myLevel: Level;
  /** 对方当前级数 */
  readonly oppLevel: Level;
  /** 本局是否打我方级牌（active level 属于我方） */
  readonly activeIsMine: boolean;
}

export interface MatchEquityAfterRound {
  /** 本局直接决出整场胜负时给出胜方；否则 null */
  readonly matchWinner: MatchSide | null;
  /** 本局结束后的新状态（matchWinner 非空时仍给出，便于查看） */
  readonly next: MatchEquityState;
  /** 本局结束后的整场胜率（matchWinner 非空时为 1 / 0） */
  readonly equity: number;
}

const R = NORMAL_RANKS.length;
const A_INDEX = R - 1;

function levelIndex(level: Level): number {
  const index = NORMAL_RANKS.indexOf(level);
  if (index < 0) throw new Error(`MatchEquity: 未知级牌 ${String(level)}`);
  return index;
}

function clampIndex(index: number): number {
  return Math.min(index, A_INDEX);
}

function stateIndex(myIdx: number, oppIdx: number, activeIsMine: boolean): number {
  return (myIdx * R + oppIdx) * 2 + (activeIsMine ? 1 : 0);
}

interface Transition {
  readonly matchWinner: MatchSide | null;
  readonly next: MatchEquityState;
}

/** 单步状态转移（与 `advanceTeamLevels` 规则一致） */
function transitionOf(
  state: MatchEquityState,
  winner: MatchSide,
  upgrade: 1 | 2 | 3,
  strict: boolean,
): Transition {
  const myIdx = levelIndex(state.myLevel);
  const oppIdx = levelIndex(state.oppLevel);
  const activeIdx = state.activeIsMine ? myIdx : oppIdx;
  const playedIsA = activeIdx === A_INDEX;
  const passThreshold = strict ? 2 : 1;
  if (winner === 'me') {
    const passed = playedIsA && myIdx === A_INDEX && upgrade >= passThreshold;
    const nextMy = clampIndex(myIdx + upgrade);
    const next: MatchEquityState = {
      myLevel: NORMAL_RANKS[nextMy],
      oppLevel: state.oppLevel,
      activeIsMine: true,
    };
    return { matchWinner: passed ? 'me' : null, next };
  }
  const passed = playedIsA && oppIdx === A_INDEX && upgrade >= passThreshold;
  const nextOpp = clampIndex(oppIdx + upgrade);
  const next: MatchEquityState = {
    myLevel: state.myLevel,
    oppLevel: NORMAL_RANKS[nextOpp],
    activeIsMine: false,
  };
  return { matchWinner: passed ? 'opp' : null, next };
}

/** 小型稠密线性方程组求解（部分主元高斯-约当；N=338） */
function solveLinear(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const M = new Float64Array(n * (n + 1));
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) M[i * (n + 1) + j] = A[i * n + j];
    M[i * (n + 1) + n] = b[i];
  }
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    let best = Math.abs(M[col * (n + 1) + col]);
    for (let row = col + 1; row < n; row += 1) {
      const v = Math.abs(M[row * (n + 1) + col]);
      if (v > best) {
        best = v;
        pivot = row;
      }
    }
    if (best < 1e-12) throw new Error('MatchEquity: 线性方程组奇异');
    if (pivot !== col) {
      for (let j = col; j <= n; j += 1) {
        const tmp = M[col * (n + 1) + j];
        M[col * (n + 1) + j] = M[pivot * (n + 1) + j];
        M[pivot * (n + 1) + j] = tmp;
      }
    }
    const diag = M[col * (n + 1) + col];
    for (let j = col; j <= n; j += 1) M[col * (n + 1) + j] /= diag;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = M[row * (n + 1) + col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j += 1) M[row * (n + 1) + j] -= factor * M[col * (n + 1) + j];
    }
  }
  const x = new Float64Array(n);
  for (let i = 0; i < n; i += 1) x[i] = M[i * (n + 1) + n];
  return x;
}

/** 整场权益表：`value(state)` = 该状态下我方（myLevel 所属队伍）的整场胜率（0..1） */
export class MatchEquityTable {
  private readonly winRate: number;
  private readonly winDist: UpgradeDistribution;
  private readonly lossDist: UpgradeDistribution;
  private readonly strictA: boolean;
  private readonly values: Float64Array;

  constructor(options: MatchEquityOptions = {}) {
    const winRate = options.roundWinRate ?? 0.5;
    if (!(winRate > 0 && winRate < 1)) throw new Error('MatchEquity: roundWinRate 必须在 (0,1)');
    const dist = options.upgradeDistribution ?? DEFAULT_UPGRADE_DISTRIBUTION;
    const loss = options.lossUpgradeDistribution ?? dist;
    if (Math.abs(dist[1] + dist[2] + dist[3] - 1) > 1e-9) {
      throw new Error('MatchEquity: upgradeDistribution 必须归一化（和为 1）');
    }
    if (Math.abs(loss[1] + loss[2] + loss[3] - 1) > 1e-9) {
      throw new Error('MatchEquity: lossUpgradeDistribution 必须归一化（和为 1）');
    }
    this.winRate = winRate;
    this.winDist = dist;
    this.lossDist = loss;
    this.strictA = options.passARequiresNonLastPartner ?? true;
    this.values = this.solve();
  }

  /** 当前状态下的整场胜率（我方视角，0..1） */
  value(state: MatchEquityState): number {
    return this.values[
      stateIndex(levelIndex(state.myLevel), levelIndex(state.oppLevel), state.activeIsMine)
    ];
  }

  /**
   * 本局结果后的新状态与权益（供 rollout 终局查表）：
   *   winner: 本局胜方（'me' = 我方）；upgrade: 胜方升级数（1/2/3）
   */
  afterRound(state: MatchEquityState, winner: MatchSide, upgrade: 1 | 2 | 3): MatchEquityAfterRound {
    const t = transitionOf(state, winner, upgrade, this.strictA);
    if (t.matchWinner !== null) {
      return { matchWinner: t.matchWinner, next: t.next, equity: t.matchWinner === 'me' ? 1 : 0 };
    }
    return { matchWinner: null, next: t.next, equity: this.value(t.next) };
  }

  /**
   * 状态摆幅（整场权益杠杆）：本局「赢或输」带来的期望权益变化量
   * `Σ P(outcome) · |afterRound(...).equity − value(state)|`；
   * 可用于按局面重要度分配算力（打 A 局通常明显大于开局 2:2）。
   */
  swing(state: MatchEquityState): number {
    const base = this.value(state);
    let sum = 0;
    for (const k of [1, 2, 3] as const) {
      sum += this.winRate * this.winDist[k] * Math.abs(this.afterRound(state, 'me', k).equity - base);
      sum += (1 - this.winRate) * this.lossDist[k] * Math.abs(this.afterRound(state, 'opp', k).equity - base);
    }
    return sum;
  }

  private solve(): Float64Array {
    const n = R * R * 2;
    const A = new Float64Array(n * n);
    const b = new Float64Array(n);
    for (let mi = 0; mi < R; mi += 1) {
      for (let oi = 0; oi < R; oi += 1) {
        for (const activeIsMine of [true, false]) {
          const s = stateIndex(mi, oi, activeIsMine);
          const state: MatchEquityState = {
            myLevel: NORMAL_RANKS[mi],
            oppLevel: NORMAL_RANKS[oi],
            activeIsMine,
          };
          A[s * n + s] = 1;
          for (const k of [1, 2, 3] as const) {
            // 我方胜
            const pWin = this.winRate * this.winDist[k];
            const tWin = transitionOf(state, 'me', k, this.strictA);
            if (tWin.matchWinner !== 'me') {
              const ns = stateIndex(
                levelIndex(tWin.next.myLevel),
                levelIndex(tWin.next.oppLevel),
                tWin.next.activeIsMine,
              );
              A[s * n + ns] -= pWin;
            } else {
              b[s] += pWin;
            }
            // 对手胜（对手过 A 时我方整场胜率 = 0，无贡献）
            const pLoss = (1 - this.winRate) * this.lossDist[k];
            const tLoss = transitionOf(state, 'opp', k, this.strictA);
            if (tLoss.matchWinner !== 'opp') {
              const ns = stateIndex(
                levelIndex(tLoss.next.myLevel),
                levelIndex(tLoss.next.oppLevel),
                tLoss.next.activeIsMine,
              );
              A[s * n + ns] -= pLoss;
            }
          }
        }
      }
    }
    return solveLinear(A, b, n);
  }
}

/** 便捷入口：按默认（审计标定）参数构建权益表 */
export function createMatchEquityTable(options?: MatchEquityOptions): MatchEquityTable {
  return new MatchEquityTable(options);
}

/** 默认算力参考状态：开局 2:2、打我方的级牌（swing ≈ 0.053） */
export const MATCH_EQUITY_REFERENCE_STATE: MatchEquityState = {
  myLevel: '2',
  oppLevel: '2',
  activeIsMine: true,
};

/**
 * 按局面分配算力的缩放因子：`clamp(swing(state) / swing(reference), 1, maxFactor)`。
 * 典型值：2:2→1；K:K→≈2.39；A:K / K:A→≈2.39；A:A→≈3.20（默认 maxFactor=2.5 → 封顶 2.5）；
 * 一边倒（A:2）→1（swing 小于开局）。
 */
export function swingFactor(
  table: Pick<MatchEquityTable, 'swing'>,
  state: MatchEquityState,
  options?: {
    readonly referenceState?: MatchEquityState;
    readonly maxFactor?: number;
  },
): number {
  const reference = table.swing(options?.referenceState ?? MATCH_EQUITY_REFERENCE_STATE);
  if (!(reference > 0)) return 1;
  const ratio = table.swing(state) / reference;
  const maxFactor = options?.maxFactor ?? 2.5;
  if (!(ratio > 1)) return 1;
  return Math.min(Math.max(1, maxFactor), ratio);
}

/**
 * 单局 episode 的即时权益奖励（相对状态视角，零和、γ=1 用）：
 * `reward = V(打完后) − V(打之前)`。
 * PPO/DMC 单局制训练建议直接用它作奖励（比整场结束才给胜负信号方差小，且与过 A 目标一致）。
 */
export function roundEquityReward(
  table: Pick<MatchEquityTable, 'value' | 'afterRound'>,
  state: MatchEquityState,
  winner: MatchSide,
  upgrade: 1 | 2 | 3,
): number {
  return table.afterRound(state, winner, upgrade).equity - table.value(state);
}

/** 从搜索/Agent 的 Observation 推导权益表状态（观察者视角）；无 teamLevels 时返回 null */
export function matchEquityStateOf(observation: {
  readonly level: Level;
  readonly teamLevels?: {
    readonly northSouth: Level;
    readonly eastWest: Level;
    readonly selfTeam: 'northSouth' | 'eastWest';
  } | null;
}): MatchEquityState | null {
  const tl = observation.teamLevels;
  if (!tl || !tl.selfTeam) return null;
  const myLevel = tl.selfTeam === 'northSouth' ? tl.northSouth : tl.eastWest;
  const oppLevel = tl.selfTeam === 'northSouth' ? tl.eastWest : tl.northSouth;
  return { myLevel, oppLevel, activeIsMine: observation.level === myLevel };
}
