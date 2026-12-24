/// <reference types="node" />
/**
 * Phase 8 — 低秩模型验收（a）：argmax 一致率（原版权重 vs 低秩重建权重）
 *
 * 取样：N 副真实发牌，用原版模型（wasm 后端）四家 argmax 自对弈，在每个决策点记录
 * (encodeState 状态 + 全部合法候选 encodeAction)，比较两套权重的 Q 与 argmax。
 * 指标：argmax 一致率、不一致点的原版 top1−top2 间距分布、|ΔQ| 统计。
 *
 * 前置：~/.venvs/gdv3-ml/bin/python scripts/ai_danzero/lowrank.py（生成 out/danzero_weights_lowrank128.bin）
 * 运行：npx vitest run --config vitest.ai-danzero-benchmark.config.ts scripts/ai_danzero/lowrankAgreement.test.ts
 * 环境：LR_WEIGHTS（低秩权重路径）、LR_DEALS=8、LR_SAMPLES=1200
 */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { determineFirstLead, GameRound } from '../../src/core/GameRound';
import { dealCards, mulberry32 } from '../../src/core/Deck';
import { legalActions, observeRound } from '../../src/core/ai_v2/adapter';
import { encodeAction, encodeState } from '../../src/core/ai_danzero/DanZeroEncoder';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';

function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

const WEIGHTS_PATH = resolve(process.cwd(), 'public/models/danzero_weights.bin');
const KERNEL_PATH = resolve(process.cwd(), 'src/core/ai_danzero/wasm/danzero_kernel.wasm');
const LR_PATH = resolve(
  process.cwd(),
  process.env.LR_WEIGHTS ?? 'scripts/ai_danzero/out/danzero_weights_lowrank128.bin',
);
const DEALS = envNumber('LR_DEALS', 8);
const MAX_SAMPLES = envNumber('LR_SAMPLES', 1200);

function makeModel(weightsPath: string, kernelBytes: Uint8Array): DanZeroModel {
  const bytes = readFileSync(weightsPath);
  const kernel = DanZeroWasmKernel.instantiate(kernelBytes, bytes);
  return new DanZeroModel(bytes, { backend: 'wasm', wasmKernel: kernel });
}

function argmaxIndex(qs: Float32Array): number {
  let best = 0;
  for (let i = 1; i < qs.length; i += 1) if (qs[i] > qs[best]) best = i;
  return best;
}

function topGap(qs: Float32Array): number {
  let top1 = Number.NEGATIVE_INFINITY;
  let top2 = Number.NEGATIVE_INFINITY;
  for (const q of qs) {
    if (q > top1) {
      top2 = top1;
      top1 = q;
    } else if (q > top2) {
      top2 = q;
    }
  }
  return top1 - top2;
}

describe('Phase 8 — 低秩权重 argmax 一致率（vs 原版权重）', () => {
  it('真实自对弈决策点：一致率 / 不一致间距 / |ΔQ|', () => {
    expect(existsSync(LR_PATH), `缺少低秩权重 ${LR_PATH}（先运行 lowrank.py）`).toBe(true);
    const kernelBytes = readFileSync(KERNEL_PATH);
    const original = makeModel(WEIGHTS_PATH, kernelBytes);
    const lowrank = makeModel(LR_PATH, kernelBytes);
    const encodeOptions = { useMinusOneForPassOnly: true } as const;

    let samples = 0;
    let agree = 0;
    let disagree = 0;
    let worstMargin = 0;
    const margins: number[] = [];
    let diffSum = 0;
    let diffMax = 0;
    let diffCount = 0;

    for (let seed = 1; seed <= DEALS && samples < MAX_SAMPLES; seed += 1) {
      const deal = dealCards('2', mulberry32(20260000 + seed));
      const round = new GameRound({
        level: '2',
        roundNumber: 1,
        hands: deal.hands,
        firstLead: determineFirstLead({
          roundNumber: 1,
          level: '2',
          markedCardOwner: deal.markedCardOwner,
        }),
      });
      while (!round.isFinished && samples < MAX_SAMPLES) {
        const abs = round.currentTurn;
        const obs = observeRound(round, abs);
        const legal = legalActions(obs);
        const actions: Array<(typeof legal.combos)[number] | 'pass'> = [...legal.combos];
        if (legal.canPass) actions.push('pass');
        if (actions.length === 0) break;
        const state = encodeState(obs, undefined, encodeOptions);
        const vectors = actions.map((action) => encodeAction(action));
        const qOrig = original.predictBatchWithSharedState(state, vectors);
        let chosen = actions[argmaxIndex(qOrig)];
        if (actions.length >= 2) {
          const qLow = lowrank.predictBatchWithSharedState(state, vectors);
          samples += 1;
          for (let i = 0; i < vectors.length; i += 1) {
            const d = Math.abs(qOrig[i] - qLow[i]);
            diffSum += d;
            diffCount += 1;
            if (d > diffMax) diffMax = d;
          }
          if (argmaxIndex(qOrig) === argmaxIndex(qLow)) {
            agree += 1;
          } else {
            disagree += 1;
            const margin = topGap(qOrig);
            margins.push(margin);
            if (margin > worstMargin) worstMargin = margin;
          }
        } else if (actions[0] === 'pass' && !legal.canPass) {
          break;
        }
        if (chosen === 'pass') {
          round.pass(abs);
        } else {
          round.play(abs, chosen.cards);
        }
        chosen = 'pass';
      }
    }

    const rate = samples === 0 ? 0 : agree / samples;
    margins.sort((a, b) => a - b);
    const medianMargin = margins.length > 0 ? margins[Math.floor(margins.length / 2)] : 0;
    console.log(
      [
        `[lowrank] 权重=${LR_PATH}`,
        `  样本 ${samples} 个决策点：argmax 一致 ${agree}（${(rate * 100).toFixed(1)}%），不一致 ${disagree}；` +
          `不一致点原版 top1−top2 间距：中位 ${medianMargin.toFixed(4)} / 最大 ${worstMargin.toFixed(4)}`,
        `  |ΔQ|：mean=${(diffSum / Math.max(1, diffCount)).toFixed(4)}，max=${diffMax.toFixed(4)}（共 ${diffCount} 个 (状态,动作) 对）`,
      ].join('\n'),
    );
    expect(samples).toBeGreaterThan(200);
    // 仅记录：真正的收益/代价由 2000 局配对对战 CI 判定（一致率 < 95% 视为近似粗糙，见基线 §18）
    expect(rate).toBeGreaterThan(0);
  }, 600_000);
});
