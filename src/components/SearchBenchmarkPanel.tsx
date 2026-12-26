/**
 * ⏱ 测速与性能体检面板（embedded in 设置菜单）。
 *
 * 内容：
 * - 实时显示上一手决策的耗时切片：总耗时 | 动作枚举 | 特征编码 | 神经网络与树搜索；
 * - 统计单手推演的探索节点总数、采样世界数；
 * - 即时控制项：切换搜索深度（极速/平衡/深算）、触发模式（战术触发/每步必搜）、并发核心（1/2/4）。
 *
 * 说明：本面板是独立测速入口（不改变现行 AI 决策路径），点击【运行】用传入的 onRun 回调
 * 对当前局面跑一遍 DanZeroSearchEngine（可用 WorkerPool 跨核），并把耗时/统计展示出来。
 */

import { useState } from 'react';
import type {
  DanZeroDepthTier,
  DanZeroSearchResult,
  DanZeroTriggerMode,
} from '../core/ai_danzero/DanZeroSearchEngine';
import {
  DANZERO_DEPTH_TIER_LABELS,
  DANZERO_DEPTH_TIERS,
  DANZERO_TRIGGER_MODE_LABELS,
  DANZERO_TRIGGER_MODES,
} from '../core/ai_danzero/DanZeroSearchEngine';
import type { AgentAction } from '../core/ai_v2/types';

/** 一次测速运行的配置 */
export interface BenchmarkRunConfig {
  readonly tier: DanZeroDepthTier;
  readonly triggerMode: DanZeroTriggerMode;
  readonly cores: 1 | 2 | 4;
}

export interface SearchBenchmarkPanelProps {
  /** 运行引擎的回调（由 App 注入：构造观测/Belief/模型/WorkerPool） */
  readonly onRun: (config: BenchmarkRunConfig) => Promise<DanZeroSearchResult | null>;
  /** 并发核数（受控：与设置面板“并发数”/新大师 WorkerPool 共用）；缺省时面板内自管 */
  readonly cores?: 1 | 2 | 4;
  readonly onCoresChange?: (cores: 1 | 2 | 4) => void;
}

function actionText(action: AgentAction): string {
  return action === 'pass' ? '不出（PASS）' : `${action.type} · ${action.cards.length} 张`;
}

function ms(value: number): string {
  return `${value.toFixed(1)}ms`;
}

const CORE_OPTIONS: readonly (1 | 2 | 4)[] = Object.freeze([1, 2, 4]);

/** 测速与性能体检面板 */
export function SearchBenchmarkPanel({
  onRun,
  cores: controlledCores,
  onCoresChange,
}: SearchBenchmarkPanelProps) {
  const [tier, setTier] = useState<DanZeroDepthTier>('balanced');
  const [triggerMode, setTriggerMode] = useState<DanZeroTriggerMode>('tactical');
  const [localCores, setLocalCores] = useState<1 | 2 | 4>(2);
  const cores = controlledCores ?? localCores;
  const changeCores = (next: 1 | 2 | 4): void => {
    if (onCoresChange) onCoresChange(next);
    else setLocalCores(next);
  };
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DanZeroSearchResult | null>(null);

  const run = async (): Promise<void> => {
    setRunning(true);
    setError(null);
    try {
      const outcome = await onRun({ tier, triggerMode, cores });
      setResult(outcome);
      if (outcome === null) setError('未返回结果（未进入搜索路径）。');
    } catch (cause) {
      setResult(null);
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="benchmark-panel" role="region" aria-label="测速与性能体检面板">
      <div className="benchmark-panel__head">
        <span>⏱ 测速与性能体检</span>
        <button
          type="button"
          className="benchmark-panel__run"
          onClick={() => void run()}
          disabled={running}
        >
          {running ? '搜索中…' : '运行测速'}
        </button>
      </div>

      <div className="benchmark-panel__controls">
        <label className="benchmark-panel__field">
          <span className="benchmark-panel__label">深度</span>
          <select
            className="settings-select"
            value={tier}
            aria-label="搜索深度档位"
            onChange={(event) => setTier(event.target.value as DanZeroDepthTier)}
          >
            {DANZERO_DEPTH_TIERS.map((item) => (
              <option key={item} value={item}>
                {DANZERO_DEPTH_TIER_LABELS[item]}
              </option>
            ))}
          </select>
        </label>
        <label className="benchmark-panel__field">
          <span className="benchmark-panel__label">触发</span>
          <select
            className="settings-select"
            value={triggerMode}
            aria-label="搜索触发模式"
            onChange={(event) => setTriggerMode(event.target.value as DanZeroTriggerMode)}
          >
            {DANZERO_TRIGGER_MODES.map((item) => (
              <option key={item} value={item}>
                {DANZERO_TRIGGER_MODE_LABELS[item]}
              </option>
            ))}
          </select>
        </label>
        <label className="benchmark-panel__field">
          <span className="benchmark-panel__label">并发数</span>
          <select
            className="settings-select"
            value={cores}
            aria-label="并发核心数"
            title="新大师 WorkerPool 与测速共用的并发核数（1/2/4），修改后会保存"
            onChange={(event) => changeCores(Number(event.target.value) as 1 | 2 | 4)}
          >
            {CORE_OPTIONS.map((item) => (
              <option key={item} value={item}>
                {item} 核
              </option>
            ))}
          </select>
        </label>
      </div>

      {error ? (
        <p className="settings-note benchmark-panel__error" role="status">
          失败：{error}
        </p>
      ) : null}

      {running ? <p className="settings-note">正在对当前局面跑 DanZero 树搜索…</p> : null}

      {result ? (
        <div className="benchmark-panel__result">
          <div className="benchmark-panel__timing">
            <span className="benchmark-panel__cell">
              <b>{ms(result.timing.totalMs)}</b> 总耗时
            </span>
            <span className="benchmark-panel__cell">
              <b>{ms(result.timing.actionEnumMs)}</b> 动作枚举
            </span>
            <span className="benchmark-panel__cell">
              <b>{ms(result.timing.encodeMs)}</b> 特征编码
            </span>
            <span className="benchmark-panel__cell">
              <b>{ms(result.timing.nnMs + result.timing.treeMs)}</b> 神经+树搜
            </span>
          </div>
          <div className="benchmark-panel__stats">
            <span className="benchmark-panel__cell">
              <b>{result.stats.exploredNodes}</b> 探索节点
            </span>
            <span className="benchmark-panel__cell">
              <b>{result.stats.sampledWorlds}</b> 采样世界
            </span>
            <span className="benchmark-panel__cell">
              <b>{result.stats.rootCandidates}</b> 根候选
            </span>
          </div>
          <p className="benchmark-panel__choice">
            选中：<strong>{actionText(result.action)}</strong> · 模式 {result.mode} ·{' '}
            {DANZERO_DEPTH_TIER_LABELS[result.depthTier]} /{' '}
            {DANZERO_TRIGGER_MODE_LABELS[result.triggerMode]}
          </p>
          <p className="benchmark-panel__reason" title={result.reason}>
            {result.reason}
          </p>
        </div>
      ) : null}
    </div>
  );
}
