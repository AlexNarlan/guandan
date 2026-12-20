import { describe, expect, it } from 'vitest';
import { cards } from '../../__tests__/helpers';
import { evaluate } from '../../CardEvaluator';
import { comboFromHand } from '../adapter';
import { Belief } from '../belief';
import { DEFAULT_AI_CONFIG } from '../config';
import type { AIConfig } from '../config';
import type { Combo, Level } from '../types';

/** 用引擎判定一组牌并转成 Combo（非法则抛错） */
function combo(specs: string[], level: Level): Combo {
  const hand = evaluate(cards(...specs), level);
  if (!hand) throw new Error(`测试牌组不合法：${specs.join(' ')}`);
  return comboFromHand(hand, level);
}

/** 用给定的 unseen 集合构造 Belief（count 任意，不影响 nBeat / pWin） */
function beliefWithUnseen(
  unseenSpecs: string[],
  level: Level,
  config: AIConfig = DEFAULT_AI_CONFIG,
): Belief {
  return Belief.fromSnapshot(
    {
      level,
      unseen: cards(...unseenSpecs),
      count: { 0: 0, 1: 0, 2: 0, 3: 0 },
    },
    config,
  );
}

describe('nBeat / pWin / isMaster 手算核对（规格 2.1 ~ 2.3）', () => {
  it('大王单张：已无更大同类型组合 → nBeat=0、pWin=1、isMaster', () => {
    // 大王单张有效点数 17，unseen 里没有比 17 更大的单张 → nBeat=0
    // pWin = γ^0 = 0.75^0 = 1；1 ≥ 0.5 → isMaster
    const belief = beliefWithUnseen(['S3', 'C4', 'D5'], '2');
    const bigJoker = combo(['BJ'], '2');
    expect(belief.nBeat(bigJoker)).toBe(0);
    expect(belief.pWin(bigJoker)).toBe(1);
    expect(belief.isMaster(bigJoker)).toBe(true);
  });

  it('大王未现时小王单张：nBeat=1、pWin=0.75', () => {
    // 小王单张有效点数 16；能压过它的同类型单张只有大王（17）
    // unseen 里有 1 张大王 → nBeat=1；pWin = 0.75^1 = 0.75 ≥ 0.5 → isMaster
    const belief = beliefWithUnseen(['S3', 'BJ'], '2');
    const smallJoker = combo(['LJ'], '2');
    expect(belief.nBeat(smallJoker)).toBe(1);
    expect(belief.pWin(smallJoker)).toBeCloseTo(0.75, 10);
    expect(belief.isMaster(smallJoker)).toBe(true);
  });

  it('两张王都未现时级牌单张：nBeat=2、pWin=0.5625', () => {
    // 级牌单张有效点数 15；能压过它的单张有 小王(16)、大王(17) 两种
    // unseen 两张王都在 → nBeat=2；pWin = 0.75^2 = 0.5625 ≥ 0.5 → isMaster
    const belief = beliefWithUnseen(['LJ', 'BJ', 'S3'], '2');
    const levelSingle = combo(['S2'], '2'); // 打 2 时 2 是级牌
    expect(belief.nBeat(levelSingle)).toBe(2);
    expect(belief.pWin(levelSingle)).toBeCloseTo(0.5625, 10);
    expect(belief.isMaster(levelSingle)).toBe(true);
  });

  it('nBeat 按组合键计数而非张数：两张大王作单张只算 1 种，作对子也只算 1 种', () => {
    // unseen 有 2 张大王（两副牌）。小王单张只可能被“大王单张”这一种组合压过：
    // 两张大王只是同一种组合的两份副本 → nBeat=1（不是 2）。
    const belief = beliefWithUnseen(['BJ', 'BJ'], '2');
    expect(belief.nBeat(combo(['LJ'], '2'))).toBe(1);

    // 对子 9 可被“大王对子”压过：需要 2 张大王 → 可凑出，且同一组合键只算 1 种。
    expect(belief.nBeat(combo(['S9', 'C9'], '2'))).toBe(1);
  });

  it('逢人配可补任意非王牌：unseen={红桃 5(配), 黑桃 7}、打 5 时，单张 6 的 nBeat=9', () => {
    // 打 5：红桃 5 是逢人配（wilds=1）；unseen 里自然牌只有一张黑桃 7。
    // 单张 6（有效点数 6）之上可逐个凑出的单张有效点数：
    //   7               ：黑桃 7 本身                    → 1 种
    //   8,9,10,J,Q,K,A  ：8..14 共 7 个，各用逢人配补 1 张 → 7 种
    //   15（级牌）       ：逢人配本身就是红桃 5（级牌）    → 1 种
    //   16/17（大小王）  ：逢人配不能替代                  → 0 种
    // 合计 1 + 7 + 1 = 9 → pWin = 0.75^9
    const level: Level = '5';
    const belief = beliefWithUnseen(['H5', 'S7'], level);
    const single6 = combo(['S6'], level);
    expect(belief.nBeat(single6)).toBe(9);
    expect(belief.pWin(single6)).toBeCloseTo(Math.pow(0.75, 9), 10);
  });

  it('逢人配不能替代大小王：只有逢人配时小王单张 nBeat=0', () => {
    // unseen 只有一张红桃 5（逢人配）。能压过小王(16)的只有大王(17)；
    // 逢人配不能当王 → nBeat=0 → pWin=1
    const level: Level = '5';
    const belief = beliefWithUnseen(['H5'], level);
    const smallJoker = combo(['LJ'], level);
    expect(belief.nBeat(smallJoker)).toBe(0);
    expect(belief.pWin(smallJoker)).toBe(1);
  });

  it('对子：unseen={黑桃 9, 红桃 5(配)} 时对子 8 的 nBeat=1', () => {
    // 打 5（wilds=1）。对子 8（有效点数 8）之上逐个点数核对（每个需 2 张）：
    //   9        ：自然 1 张 + 逢人配 1 张 = 2 ✓ → 1 种
    //   10..A    ：自然 0 张，缺口 2 > wilds 1 ✗
    //   15（级牌）：非红桃 5 的自然牌 0 张，缺口 2 > 1 ✗
    //   16/17    ：无王 ✗
    // 合计 nBeat=1
    const level: Level = '5';
    const belief = beliefWithUnseen(['S9', 'H5'], level);
    expect(belief.nBeat(combo(['S8', 'C8'], level))).toBe(1);

    // 换一组：unseen={黑桃 5, 红桃 5(配)}，对子 A(14) 之上只有级牌对子(15)：
    //   15：自然 1 张(黑桃 5) + 逢人配 1 张 = 2 ✓ → nBeat=1
    const levelBelief = beliefWithUnseen(['S5', 'H5'], level);
    expect(levelBelief.nBeat(combo(['SA', 'CA'], level))).toBe(1);
  });

  it('顺子：unseen={4,5,6,7, 红桃 2(配)}、打 2 时顺子 3-7 的 nBeat=1', () => {
    // 打 2（wilds=1，红桃 2 为逢人配）。桌面顺子 3-7（顶点 7）之上逐个终点核对：
    //   顶点 8 ：需要 4,5,6,7,8 —— 缺 8，缺口 1 ≤ wilds 1 ✓ → 1 种
    //   顶点 9 ：需要 5,6,7,8,9 —— 缺 8、9，缺口 2 > 1 ✗
    //   顶点 10 及以上缺口更大 ✗
    // 合计 nBeat=1
    const belief = beliefWithUnseen(['S4', 'C5', 'D6', 'S7', 'H2'], '2');
    const straight37 = combo(['S3', 'C4', 'D5', 'S6', 'C7'], '2');
    expect(straight37.type).toBe('straight');
    expect(belief.nBeat(straight37)).toBe(1);
  });

  it('三带二：unseen={三张 4, 一对 5} 时三带二（三张 3）的 nBeat=1', () => {
    // 三带二按三张的有效点数比较。三张 3 之上逐个三张点数核对：
    //   三张 4：natural 4 = 3 ✓，对子可用 5 的一对 ✓ → 1 种
    //   三张 5：natural 5 = 2，缺口 1 > wilds 0 ✗
    // 合计 nBeat=1（同三张点数不同对子共用同一组合键，只算 1 种）
    const belief = beliefWithUnseen(['S4', 'C4', 'D4', 'S5', 'C5'], '2');
    const fullHouse3 = combo(['S3', 'C3', 'D3', 'S6', 'C6'], '2');
    expect(fullHouse3.type).toBe('fullHouse');
    expect(belief.nBeat(fullHouse3)).toBe(1);
  });

  it('钢板：unseen={555,666} 时钢板 3-4（顶点 4）的 nBeat=1', () => {
    // 钢板（两连三张）按序列最大自然点数比较。顶点 4 之上逐个终点核对：
    //   顶点 5：需要三张 4 + 三张 5 —— 4 没有 ✗
    //   顶点 6：需要三张 5 + 三张 6 —— 都有 ✓ → 1 种
    //   顶点 7：需要三张 6 + 三张 7 —— 7 没有 ✗
    // 合计 nBeat=1
    const belief = beliefWithUnseen(['S5', 'C5', 'D5', 'S6', 'C6', 'D6'], '2');
    const plate34 = combo(['S3', 'C3', 'D3', 'S4', 'C4', 'D4'], '2');
    expect(plate34.type).toBe('steelPlate');
    expect(belief.nBeat(plate34)).toBe(1);
  });

  it('非炸弹的 nBeat 不把炸弹计入（炸弹风险由 pOppBomb 单独处理）', () => {
    // unseen 有 4 张 10。单张 9(9) 之上同类型单张只有 10 一种（4 张副本只算 1 种）→ nBeat=1；
    // 这 4 张 10 同时还是个炸弹，但炸弹不计入 nBeat。
    const belief = beliefWithUnseen(['S10', 'C10', 'D10', 'H10'], '2');
    expect(belief.nBeat(combo(['S9'], '2'))).toBe(1);
  });
});

describe('炸弹类 nBeat / pWin（规格 2.2 炸弹公式）', () => {
  it('4 张炸 9：unseen 只有 4 张 10 → nBeat=1，pWin = 0.95 × 0.75', () => {
    // 能压过 4 炸 9 的更大炸弹：同级（4 张炸）且点数更大 → 4 炸 10（unseen 4 张 10）✓ = 1 种
    // 更高档（5 炸 / 同花顺 / …）unseen 凑不出；天王炸缺王
    // pWin = 0.95 × 0.75^1 = 0.7125 ≥ 0.5 → isMaster
    const belief = beliefWithUnseen(['S10', 'C10', 'D10', 'H10'], '2');
    const bomb9 = combo(['S9', 'C9', 'D9', 'H9'], '2');
    expect(bomb9.type).toBe('bomb');
    expect(belief.nBeat(bomb9)).toBe(1);
    expect(belief.pWin(bomb9)).toBeCloseTo(0.7125, 10);
    expect(belief.isMaster(bomb9)).toBe(true);
  });

  it('5 张炸 9：unseen 只有 4 张 10 → nBeat=0，pWin = 0.95', () => {
    // 4 炸 10 的炸弹等级低于 5 炸，压不过；5 炸 10 需要 5 张 10，unseen 只有 4 张 ✗
    // → nBeat=0 → pWin = 0.95 × 0.75^0 = 0.95
    const belief = beliefWithUnseen(['S10', 'C10', 'D10', 'H10'], '2');
    const bomb5of9 = combo(['S9', 'C9', 'D9', 'H9', 'S9'], '2');
    expect(bomb5of9.type).toBe('bomb');
    expect(bomb5of9.size).toBe(5);
    expect(belief.nBeat(bomb5of9)).toBe(0);
    expect(belief.pWin(bomb5of9)).toBeCloseTo(0.95, 10);
  });

  it('炸弹 + 逢人配：unseen={三张 10, 红桃 5(配)}、打 5 时 4 炸 9 的 nBeat=1', () => {
    // 打 5（wilds=1）。能压过 4 炸 9 的：
    //   4 炸 10：自然 3 张 + 逢人配 1 张 = 4 ✓ → 1 种
    //   4 炸 5（级牌）：自然（非红桃）0 张，缺口 4 > 1 ✗
    //   5 炸 10：需要 5 张，3 + 1 = 4 < 5 ✗
    //   同花顺：未见同花连牌 ✗；天王炸：无王 ✗
    // 合计 nBeat=1 → pWin = 0.95 × 0.75
    const level: Level = '5';
    const belief = beliefWithUnseen(['S10', 'C10', 'D10', 'H5'], level);
    const bomb9 = combo(['S9', 'C9', 'D9', 'H9'], level);
    expect(belief.nBeat(bomb9)).toBe(1);
    expect(belief.pWin(bomb9)).toBeCloseTo(0.95 * 0.75, 10);
  });

  it('天王炸：unseen 有 2 小王 + 2 大王时压过任意其他炸弹', () => {
    // unseen = 2 小王 + 2 大王：能凑出天王炸（炸弹序最高）→ 8 张炸的 nBeat=1（只有天王炸）
    const belief = beliefWithUnseen(['LJ', 'LJ', 'BJ', 'BJ'], '2');
    const bomb8 = combo(['S4', 'C4', 'D4', 'H4', 'S4', 'C4', 'D4', 'H4'], '2');
    expect(bomb8.type).toBe('bomb');
    expect(bomb8.size).toBe(8);
    expect(belief.nBeat(bomb8)).toBe(1);
    // 天王炸自身：没有更大的炸弹 → nBeat=0 → pWin = 0.95
    const jokerBomb = combo(['LJ', 'LJ', 'BJ', 'BJ'], '2');
    expect(jokerBomb.type).toBe('jokerBomb');
    expect(belief.nBeat(jokerBomb)).toBe(0);
    expect(belief.pWin(jokerBomb)).toBeCloseTo(0.95, 10);
  });
});

describe('AIConfig 参数生效（γ、master 阈值）', () => {
  it('γ 从 AIConfig 读取', () => {
    const config: AIConfig = { ...DEFAULT_AI_CONFIG, gamma: 0.5 };
    const belief = beliefWithUnseen(['LJ', 'BJ'], '2', config);
    // 级牌单张被两张王压 → nBeat=2 → pWin = 0.5^2 = 0.25
    expect(belief.pWin(combo(['S2'], '2'))).toBeCloseTo(0.25, 10);
  });

  it('master 阈值从 AIConfig 读取', () => {
    // 默认阈值 0.5：级牌单张 pWin=0.5625 → master
    expect(beliefWithUnseen(['LJ', 'BJ'], '2').isMaster(combo(['S2'], '2'))).toBe(true);
    // 阈值提到 0.6：0.5625 < 0.6 → 不是 master
    const strict: AIConfig = { ...DEFAULT_AI_CONFIG, masterThreshold: 0.6 };
    expect(beliefWithUnseen(['LJ', 'BJ'], '2', strict).isMaster(combo(['S2'], '2'))).toBe(false);
  });

  it('pWin 与 isMaster 的阈值边界：pWin=0.75^5≈0.237 < 0.5', () => {
    // unseen 有 10,J,Q,K,A 各一张：单张 9 之上有 5 种单张 → nBeat=5
    // pWin = 0.75^5 ≈ 0.2373 < 0.5 → 不是 master
    const belief = beliefWithUnseen(['S10', 'SJ', 'SQ', 'SK', 'SA'], '2');
    const single9 = combo(['S9'], '2');
    expect(belief.nBeat(single9)).toBe(5);
    expect(belief.pWin(single9)).toBeCloseTo(Math.pow(0.75, 5), 10);
    expect(belief.isMaster(single9)).toBe(false);
    // 单张 A(14) 之上：级牌(15) 无自然牌且无逢人配 → 0 种 → pWin=1 → master
    expect(belief.nBeat(combo(['SA'], '2'))).toBe(0);
    expect(belief.isMaster(combo(['SA'], '2'))).toBe(true);
  });
});

describe('pOppBomb（超几何分布，规格 2.4）', () => {
  const snapshot = (unseenSpecs: string[], count: Record<0 | 1 | 2 | 3, number>): Belief =>
    Belief.fromSnapshot({
      level: '2',
      unseen: cards(...unseenSpecs),
      count,
    });

  it('池子 6 张（4 张 7 + 2 张 3），座位 1 有 4 张未知 → 抽到 4 张 7 的概率 = 1/15', () => {
    // P(X_7 ≥ 4) = C(4,4)·C(2,0) / C(6,4) = 1 / 15
    // 3 只有 2 张（<4），不构成炸弹 → 合并后 pOppBomb(1) = 1/15
    const belief = snapshot(['S7', 'C7', 'D7', 'H7', 'S3', 'C3'], { 0: 0, 1: 4, 2: 0, 3: 0 });
    expect(belief.pOppBomb(1)).toBeCloseTo(1 / 15, 12);
    // 0 号位（自己）恒为 0；未知张数为 0 的座位也是 0
    expect(belief.pOppBomb(0)).toBe(0);
    expect(belief.pOppBomb(2)).toBe(0);
  });

  it('把池子 6 张全抽完 → 必含 4 张 7 → pOppBomb=1', () => {
    // draws = min(hidden=6, pool=6) = 6：4 张 7 全在手 → P(≥4)=1
    const belief = snapshot(['S7', 'C7', 'D7', 'H7', 'S3', 'C3'], { 0: 0, 1: 6, 2: 0, 3: 0 });
    expect(belief.pOppBomb(1)).toBeCloseTo(1, 12);
  });

  it('两个点数各 4 张（池子 8 张、座位 1 有 4 张）按独立近似合并：1 − (69/70)^2', () => {
    // P(4 张 7) = C(4,4)·C(4,0)/C(8,4) = 1/70；P(4 张 8) 同理 = 1/70
    // 合并（独立近似）：1 − (1 − 1/70)^2 = 139/4900 ≈ 0.028367
    // （精确值应为 2/70 = 1/35 ≈ 0.028571：4 张牌不可能同时凑齐 7 和 8，近似略低）
    const belief = snapshot(['S7', 'C7', 'D7', 'H7', 'S8', 'C8', 'D8', 'H8'], {
      0: 0,
      1: 4,
      2: 4,
      3: 0,
    });
    expect(belief.pOppBomb(1)).toBeCloseTo(139 / 4900, 10);
  });

  it('三家未知张数相同 → 三家 pOppBomb 相同，且落在 (0, 1)', () => {
    const belief = snapshot(
      ['S7', 'C7', 'D7', 'H7', 'S8', 'C8', 'D8', 'H8', 'S9', 'C9', 'SK', 'DK'],
      { 0: 0, 1: 4, 2: 4, 3: 4 },
    );
    const p1 = belief.pOppBomb(1);
    expect(p1).toBeCloseTo(belief.pOppBomb(2), 12);
    expect(p1).toBeCloseTo(belief.pOppBomb(3), 12);
    expect(p1).toBeGreaterThan(0);
    expect(p1).toBeLessThan(1);
  });
});
