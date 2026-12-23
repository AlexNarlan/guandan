/**
 * DanZeroAgent：把 DanZero 神经网络 Q 网络接入 ai_v2 的 Agent 接口
 *
 * 决策流程（chooseAction）：
 * 1. legal 为空：允许 pass 则 pass，否则抛错（与 RandomAgent 一致）；
 * 2. H0：legal 只有 1 个且不允许 pass → 直接出（无需推理）；
 * 3. H1：存在能一手出完全部手牌的动作 → 直接出（与 ai_v2 硬规则一致）；
 * 4. 模型未就绪（异步加载中）：平滑回退到 ai_v2 启发式（困难档配置），加载完成后自动接管；
 * 5. 否则：encodeState(obs) → 513 维状态；候选 = 合法出牌（+ 允许时含 PASS）；
 *    每个候选用 encodeAction 编码为 54 维；一次 predictBatchWithSharedState 批量前向；
 *    取 Q 值最高（argmax，同分保持候选顺序）的动作打出。
 *
 * 进贡 / 还贡：直接复用 ai_v2 成熟的智能选贡 / 还贡逻辑（HeuristicAgent + 同一 config）。
 */

import { DEFAULT_AI_CONFIG } from '../ai_v2/config';
import type { AIConfig } from '../ai_v2/config';
import { HeuristicAgent } from '../ai_v2/decision';
import type { Agent, AgentAction, Card, Combo, Observation } from '../ai_v2/types';
import { DanZeroModel } from './DanZeroModel';
import { encodeAction, encodeState } from './DanZeroEncoder';
import type { DanZeroLevelContext } from './DanZeroEncoder';

/** 默认权重 URL（相对站点根；Vite 项目部署在基路径下时由调用方按 BASE_URL 拼出完整路径） */
export const DEFAULT_DANZERO_MODEL_URL = '/models/danzero_weights.bin';

export interface DanZeroAgentOptions {
  /** 已构建好的模型实例（测试 / 基准脚本直接传入） */
  readonly model?: DanZeroModel;
  /**
   * 模型异步加载器（例如 () => DanZeroModel.fromUrl(url)）。
   * 解析完成前 chooseAction 回退到启发式策略，完成后自动接管；多个 Agent 可共享同一加载函数。
   */
  readonly modelLoader?: () => Promise<DanZeroModel>;
  readonly name?: string;
  /** 进还贡策略与「模型未就绪回退」所用的 ai_v2 配置（缺省 DEFAULT_AI_CONFIG） */
  readonly config?: AIConfig;
  /**
   * 己方 / 敌方级牌显式覆盖（可选）：缺省时由 encodeState 自动读取
   * observation.teamLevels（双队独立级数，按观察者所在队伍取 [己方级数, 敌方级数]）；
   * 仅在特殊场景需要强制指定时才传入。
   */
  readonly levelContext?: (observation: Observation) => DanZeroLevelContext;
  /**
   * 「只 PASS 过」哨兵口径（可选）：true → 全 -1 哨兵；false → 旧口径全 0。
   * 缺省时读取 DanZeroEncoder 的全局开关（默认 true）。
   */
  readonly useMinusOneForPassOnly?: boolean;
}

export class DanZeroAgent implements Agent {
  readonly name: string;
  private model: DanZeroModel | null;
  private modelPromise: Promise<DanZeroModel> | null = null;
  private readonly fallback: HeuristicAgent;
  private readonly levelContext: ((observation: Observation) => DanZeroLevelContext) | undefined;
  private readonly useMinusOneForPassOnly: boolean | undefined;

  constructor(options: DanZeroAgentOptions = {}) {
    this.name = options.name ?? 'DanZeroAgent';
    this.model = options.model ?? null;
    this.levelContext = options.levelContext;
    this.useMinusOneForPassOnly = options.useMinusOneForPassOnly;
    // 进还贡与回退共用同一个启发式 Agent（困难档 config 时含团队配合与智能选贡 / 还贡）
    this.fallback = new HeuristicAgent({
      config: options.config ?? DEFAULT_AI_CONFIG,
      name: `${this.name}-fallback`,
    });
    if (this.model === null && options.modelLoader) {
      void this.load(options.modelLoader);
    }
  }

  /** DanZero 模型是否已就绪（false 时由启发式回退代打） */
  get modelReady(): boolean {
    return this.model !== null;
  }

  /**
   * 异步加载模型；完成后自动接管 chooseAction。
   * 加载失败时保持回退策略，并清空缓存以便下次重试（返回的 Promise 仍会拒绝）。
   */
  load(modelLoader: () => Promise<DanZeroModel>): Promise<DanZeroModel> {
    if (this.model !== null) return Promise.resolve(this.model);
    if (this.modelPromise === null) {
      const pending = modelLoader().then((model) => {
        this.model = model;
        return model;
      });
      // 静默兜底：避免无人 await 时的 unhandled rejection，同时允许失败后重试
      pending.catch(() => {
        this.modelPromise = null;
      });
      this.modelPromise = pending;
    }
    return this.modelPromise;
  }

  chooseAction(observation: Observation, legal: readonly Combo[], canPass: boolean): AgentAction {
    if (legal.length === 0) {
      if (canPass) return 'pass';
      throw new Error('DanZeroAgent: legal 为空且不允许 pass，无法行动');
    }
    // H0：唯一合法动作且必须出
    if (legal.length === 1 && !canPass) return legal[0];
    // H1：一手出完全部手牌
    const handSize = observation.hand.length;
    const finishAction = legal.find((combo) => combo.size === handSize);
    if (finishAction) return finishAction;

    const model = this.model;
    if (model === null) {
      // 模型未就绪：平滑回退 ai_v2 启发式
      return this.fallback.chooseAction(observation, legal, canPass);
    }

    const state = encodeState(
      observation,
      this.levelContext?.(observation),
      this.useMinusOneForPassOnly === undefined
        ? undefined
        : { useMinusOneForPassOnly: this.useMinusOneForPassOnly },
    );
    const candidates: AgentAction[] = [...legal];
    if (canPass) candidates.push('pass');
    const actions = candidates.map((candidate) => encodeAction(candidate));
    const qValues = model.predictBatchWithSharedState(state, actions);

    // argmax（严格大于：同分保持候选顺序，出牌优先于追加在末尾的 PASS）
    let bestIndex = 0;
    let bestQ = qValues[0];
    for (let i = 1; i < qValues.length; i += 1) {
      if (qValues[i] > bestQ) {
        bestQ = qValues[i];
        bestIndex = i;
      }
    }
    return candidates[bestIndex];
  }

  /** 进贡：复用 ai_v2 智能选贡（同点数多张时选拿掉后 HandScore 最高的那张） */
  chooseTribute(observation: Observation, options: readonly Card[]): Card {
    return this.fallback.chooseTribute(observation, options);
  }

  /** 还贡：复用 ai_v2 智能还贡（HandScore + 孤立度） */
  chooseReturn(observation: Observation, options: readonly Card[]): Card {
    return this.fallback.chooseReturn(observation, options);
  }
}
