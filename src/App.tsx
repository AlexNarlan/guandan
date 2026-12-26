import { useEffect, useRef, useState } from 'react';
import './App.css';
import { canBeat, evaluate, evaluateAll, evaluateAs, isWildCard, naturalValue } from './core/CardEvaluator';
import { dealCards, formatCard, seatLabel, teamLabel, teamOf } from './core/Deck';
import type { Seat } from './core/Deck';
import {
  GameRound,
  describeHand,
  formatLevelStatus,
  INITIAL_TEAM_LEVELS,
} from './core/GameRound';
import type { RoundResult, TeamLevels } from './core/GameRound';
import { playedCardsFromEvents } from './core/CardCounter';
import { buildRoundExport } from './core/RoundExport';
import { lastCompletedTrick, trickSeatActionText } from './core/TrickHistory';
import { decompositionToGroups, groupCardsKey } from './core/PatternSorter';
import type { HandGroup } from './core/PatternSorter';
import { findSmartHintPlays, smartHintLabel } from './core/SmartHint';
import { smartSelectForCard } from './core/SmartSelect';
import {
  confirmTributeFlow,
  createTributeFlow,
  selectTributeFlowCard,
} from './core/TributeFlow';
import type { TributeFlowState } from './core/TributeFlow';
import { decomposeHandVariants } from './core/ai/HandDecomposer';
import type { DecomposedGroup, HandDecomposition } from './core/ai/HandDecomposer';
import {
  legalActions,
  observeRound,
  observeTributeChoice,
  returnCardOptions,
} from './core/ai_v2/adapter';
import { DEFAULT_AI_CONFIG, loadAIConfig } from './core/ai_v2/config';
import type { AIConfig } from './core/ai_v2/config';
import { Belief } from './core/ai_v2/belief';
import { HeuristicAgent } from './core/ai_v2/decision';
import {
  configForDifficulty,
  heuristicDifficultyOf,
  suggestedDelayMs,
} from './core/ai_v2/difficulty';
import type { AiTier } from './core/ai_v2/difficulty';
import type { Agent, AgentAction } from './core/ai_v2/types';
import { DanZeroAgent } from './core/ai_danzero/DanZeroAgent';
import { DanZeroModel } from './core/ai_danzero/DanZeroModel';
import { DanZeroSearchAgent } from './core/ai_danzero/DanZeroSearchAgent';
import { decideSearchWithPool } from './core/ai_danzero/DanZeroSearchEngine';
import type { DanZeroSearchResult } from './core/ai_danzero/DanZeroSearchEngine';
import { loadOnlineMasterAssets, pickOnlineCoreCount } from './core/ai_danzero/onlineMaster';
import type { OnlineMasterAssets } from './core/ai_danzero/onlineMaster';
import danZeroKernelUrl from './core/ai_danzero/wasm/danzero_kernel.wasm?url';
import { WorkerPool, clampCores } from './workers/WorkerPool';
import { loadWeightBuffer } from './utils/modelCache';
import { SearchBenchmarkPanel } from './components/SearchBenchmarkPanel';
import type { BenchmarkRunConfig } from './components/SearchBenchmarkPanel';
import tunedRaw from './core/ai_v2/tunedParams.json?raw';
import type { TributeChoiceStrategies } from './core/TributeManager';
import { GameBoard } from './components/GameBoard';
import type { SeatAction, TributeShowcaseData } from './components/GameBoard';
import { PlayerHand } from './components/PlayerHand';
import { TributeDialog } from './components/TributeDialog';
import { BOMB_TIER } from './core/types';
import type { Card, EvaluatedHand, Level, PatternKind } from './core/types';
import { isMuted, playSound, toggleMuted } from './utils/sound';
import { downloadTextFile } from './utils/download';
import { DEFAULT_PLAN_LABEL, nextSortSelection, resolvePlanSelection } from './utils/planSelection';

/** 理牌模式：按大小排序 / 智能理牌（推荐方案 1..N 循环切换） */
type SortMode = 'natural' | 'plan';

/** 新大师并发核数（1 / 2 / 4），与测速面板共用并持久化 */
type SearchCoreCount = 1 | 2 | 4;
const SEARCH_CORES_STORAGE_KEY = 'gdv3.onlineMasterCores';

function loadSearchCores(): SearchCoreCount {
  if (typeof window !== 'undefined') {
    try {
      const raw = window.localStorage.getItem(SEARCH_CORES_STORAGE_KEY);
      if (raw !== null) {
        const value = Number(raw);
        if (value === 1 || value === 2 || value === 4) return value;
      }
    } catch {
      // 隐私模式等 localStorage 不可用：忽略，使用自动核数
    }
  }
  const auto = pickOnlineCoreCount(
    typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : undefined,
  );
  return clampCores(auto) as SearchCoreCount;
}

function saveSearchCores(cores: SearchCoreCount): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(SEARCH_CORES_STORAGE_KEY, String(cores));
  } catch {
    // 隐私模式等场景下 localStorage 不可用，当前会话状态仍保留
  }
}

interface GameState {
  readonly round: GameRound;
  readonly roundNumber: number;
  /** 本局实际所打的级牌 */
  readonly level: Level;
  /** 南北队 / 东西队各自当前的级数（双队独立级数制） */
  readonly teamLevels: TeamLevels;
  readonly activities: Record<Seat, SeatAction>;
  readonly banner: string;
  readonly result: RoundResult | null;
  readonly processedEvents: number;
}

/** 进贡 / 还贡桌面展示时长（2.5 ~ 3 秒之间） */
const CEREMONY_MS = 2800;
const POSITION_TEXT = ['头游', '二游', '三游', '末游'];
const HUMAN_SEAT: Seat = 'south';

/** 三位 AI 玩家座位（南家为人类） */
type AiSeat = 'north' | 'east' | 'west';
const AI_SEATS: readonly AiSeat[] = ['north', 'east', 'west'];
function isAiSeat(seat: Seat): seat is AiSeat {
  return seat === 'north' || seat === 'east' || seat === 'west';
}

/** 默认调优参数（M6 调参结果 JSON，经 loadAIConfig 合并到默认 AIConfig） */
const TUNED_BASE_CONFIG: AIConfig = loadAIConfig(tunedRaw) as AIConfig;

/** 难度档配置：调优后的基础参数 + 难度档覆盖（简单 / 普通 / 困难）；大师 DanZero 档沿用困难档配置 */
function aiConfigFor(tier: AiTier): AIConfig {
  return configForDifficulty(heuristicDifficultyOf(tier), TUNED_BASE_CONFIG) as AIConfig;
}

/**
 * DanZero 权重异步加载（本地静态文件 public/models/danzero_weights.bin）：
 * - 全页面共享同一个 Promise，三位大师 AI 与后续新局复用同一模型实例；
 * - 加载失败时清空缓存，下次切换难度 / 重建花名册可重试，期间由启发式策略平滑回退。
 */
const DANZERO_MODEL_URL = `${import.meta.env.BASE_URL}models/danzero_weights.bin`;
let danZeroModelPromise: Promise<DanZeroModel> | null = null;
function loadDanZeroModel(): Promise<DanZeroModel> {
  if (danZeroModelPromise === null) {
    danZeroModelPromise = DanZeroModel.fromUrl(DANZERO_MODEL_URL).catch((error: unknown) => {
      danZeroModelPromise = null;
      throw error;
    });
  }
  return danZeroModelPromise;
}

/**
 * 新大师（树搜索）线上资源：权重（IndexedDB 缓存）+ WASM SIMD 内核（失败自动回退 JS 后端）。
 * 全页面共享同一 Promise；失败清空缓存，切换档位 / 重新选择可重试，期间由困难档启发式回退。
 */
let onlineMasterPromise: Promise<OnlineMasterAssets> | null = null;
function loadOnlineMaster(): Promise<OnlineMasterAssets> {
  if (onlineMasterPromise === null) {
    onlineMasterPromise = loadOnlineMasterAssets({
      weightsUrl: DANZERO_MODEL_URL,
      kernelUrl: danZeroKernelUrl,
      loadWeights: (url) => loadWeightBuffer(url),
    }).catch((error: unknown) => {
      onlineMasterPromise = null;
      throw error;
    });
  }
  return onlineMasterPromise;
}

interface AiRoster {
  readonly tier: AiTier;
  readonly round: GameRound;
  readonly agents: Record<AiSeat, Agent>;
  /** 是否由「新大师（树搜索）」实机构建（false = 启发式回退 / 其他档位） */
  readonly online: boolean;
}

/**
 * 为某一局的三位 AI 创建 Agent（切换难度 / 新一局时重建，记牌状态互不串局）：
 * - 简单 / 普通 / 困难：ai_v2 HeuristicAgent；
 * - 大师 DanZero：DanZeroAgent（共享异步加载的模型；未就绪时回退困难档启发式，加载完自动接管）；
 * - 新大师 DanZero（树搜索）：DanZeroSearchAgent（异步决策 chooseActionAsync；
 *   模型/内核未就绪时回退困难档启发式，就绪后重建花名册自动接管；可选多核 WorkerPool）。
 */
function createAiRoster(
  round: GameRound,
  tier: AiTier,
  onlineAssets: OnlineMasterAssets | null = null,
  pool: WorkerPool | null = null,
): AiRoster {
  const config = aiConfigFor(tier);
  const make = (seat: AiSeat): Agent => {
    if (tier === 'danzeroSearch') {
      if (onlineAssets === null) {
        return new HeuristicAgent({
          config,
          name: `ai_v2-hard-fallback-${seat}`,
        });
      }
      return new DanZeroSearchAgent({
        model: onlineAssets.model,
        config,
        tier: 'balanced',
        triggerMode: 'tactical',
        useMinusOneForPassOnly: true,
        pool,
        name: `search-${seat}`,
      });
    }
    return tier === 'danzero'
      ? new DanZeroAgent({ modelLoader: loadDanZeroModel, config, name: `danzero-${seat}` })
      : new HeuristicAgent({
          config,
          name: `ai_v2-${heuristicDifficultyOf(tier)}-${seat}`,
        });
  };
  const agents = {} as Record<AiSeat, Agent>;
  for (const seat of AI_SEATS) agents[seat] = make(seat);
  return {
    tier,
    round,
    agents,
    online: tier === 'danzeroSearch' && onlineAssets !== null,
  };
}

/**
 * 进还贡阶段 AI 策略（标准规则）：
 * - 还贡选牌接入 ai_v2 `chooseReturn`（三档难度配置；大师 DanZero 档沿用困难档配置，
 *   经 adapter 构造的只读 Observation 决策）；
 * - 标准双贡规则下还牌一一对应（头游→大贡者、二游→小贡者），不再有“大贡者优先挑牌”。
 */
function createTributeStrategy(tier: AiTier): TributeChoiceStrategies {
  return {
    chooseReturnCard: (returnHand, returnLevel) => {
      const options = returnCardOptions(returnHand, returnLevel);
      if (options.length === 0) return null;
      const observation = observeTributeChoice(returnHand, returnLevel, 'north');
      const agent = new HeuristicAgent({
        config: aiConfigFor(tier),
        name: `ai_v2-${heuristicDifficultyOf(tier)}-return`,
      });
      return agent.chooseReturn(observation, options);
    },
  };
}

function freshActivities(): Record<Seat, SeatAction> {
  return {
    north: { kind: 'idle' },
    east: { kind: 'idle' },
    south: { kind: 'idle' },
    west: { kind: 'idle' },
  };
}

/** 座位当前动作的文字摘要：出牌 → 牌型描述 / 不出 / 尚未行动 → null */
function seatActionSummary(action: SeatAction | undefined | null): string | null {
  if (!action) return null;
  if (action.kind === 'play') return describeHand(action.hand);
  if (action.kind === 'pass') return '不出';
  return null;
}

/**
 * 开启首局 / 重新开始：明牌持有者先出牌（续局的进贡流程由 TributeFlow 交互驱动）。
 */
function startFirstRound(
  roundNumber: number,
  level: Level,
  teamLevels: TeamLevels = INITIAL_TEAM_LEVELS,
): GameState {
  const deal = dealCards(level, Math.random);
  const firstLead = deal.markedCardOwner;
  const banner = `第 ${roundNumber} 局开始 · ${formatLevelStatus(teamLevels, level)}：明牌 ${formatCard(deal.markedCard)} 由${seatLabel(firstLead)}持有，获得第一手领出权`;
  const round = new GameRound({ level, roundNumber, hands: deal.hands, firstLead, teamLevels });
  return {
    round,
    roundNumber,
    level,
    teamLevels,
    activities: freshActivities(),
    banner,
    result: null,
    processedEvents: 0,
  };
}

/** 读取牌局新增事件，更新座次行为展示、顶部提示与结算结果 */
function advanceState(current: GameState): GameState {
  const { round } = current;
  const newEvents = round.events.slice(current.processedEvents);
  if (newEvents.length === 0) return current;

  let activities = current.activities;
  let banner = current.banner;

  for (const event of newEvents) {
    switch (event.type) {
      case 'play':
        activities = {
          ...activities,
          [event.player]: { kind: 'play', cards: event.cards, hand: event.hand },
        };
        break;
      case 'pass':
        activities = { ...activities, [event.player]: { kind: 'pass' } };
        break;
      case 'trickEnd':
        activities = freshActivities();
        banner = event.jiefeng
          ? `接风！${seatLabel(event.winner)} 已出完手牌，其对家 ${seatLabel(event.leader)} 接手领出`
          : `${seatLabel(event.leader)} 赢得本墩，继续领出`;
        break;
      case 'finish':
        banner = `${seatLabel(event.player)} 出完手牌，成为${POSITION_TEXT[event.position - 1] ?? `第 ${event.position} 名`}`;
        break;
      case 'roundEnd':
        break;
    }
  }

  return {
    ...current,
    activities,
    banner,
    processedEvents: round.events.length,
    result: round.result,
  };
}

/** 理牌的“大小顺序”模式：大王 > 小王 > A > K > … > 2（级牌与逢人配按自然点数参与） */
function sortHandByNatural(cards: readonly Card[]): Card[] {
  const key = (card: Card): number => {
    if (card.rank === 'bigJoker') return 17;
    if (card.rank === 'smallJoker') return 16;
    return naturalValue(card.rank);
  };
  return [...cards].sort((a, b) => {
    const diff = key(b) - key(a);
    if (diff !== 0) return diff;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
}

/**
 * 把已锁定的界面分组还原为拆牌分组（供智能选牌 / 智能提示保护锁定牌组）。
 * 锁定牌组来自当前拆牌方案，按原牌型解释还原；极端情况下无法解释时返回 null。
 */
function lockedGroupToDecomposed(group: HandGroup, level: Level): DecomposedGroup | null {
  const kind = group.kind as PatternKind;
  const hand = evaluateAs(group.cards, level, kind) ?? evaluate(group.cards, level);
  if (!hand) return null;
  return {
    cards: [...group.cards],
    hand,
    kind: hand.kind,
    label: group.label,
    value: hand.value,
    isBomb: hand.bombTier > BOMB_TIER.NONE,
    bombTier: hand.bombTier,
    wildsUsed: group.cards.filter((card) => isWildCard(card, level)).length,
  };
}

interface HintInfo {
  readonly hint: string;
  readonly tone: 'info' | 'ok' | 'warn';
  readonly valid: boolean;
}

/** 根据已选牌实时计算牌型提示与“出牌”按钮是否可用 */
function computeHint(
  selectedCards: readonly Card[],
  level: Level,
  lastPlay: EvaluatedHand | null,
  humanTurn: boolean,
): HintInfo {
  if (selectedCards.length === 0) {
    return {
      hint: humanTurn ? '点击手牌选中要出的牌（可多选）' : '等待其他玩家行动…',
      tone: 'info',
      valid: false,
    };
  }
  const all = evaluateAll(selectedCards, level);
  if (all.length === 0) {
    return { hint: '所选的牌不是合法牌型', tone: 'warn', valid: false };
  }
  if (lastPlay) {
    const winners = all.filter((candidate) => canBeat(candidate, lastPlay));
    if (winners.length === 0) {
      return { hint: `${describeHand(all[0])} 大不过桌面上的牌`, tone: 'warn', valid: false };
    }
    // 与引擎规则一致：向上取最大有效点数解释（同花顺等炸弹绝不降级为普通牌型）
    return { hint: `可出：${describeHand(winners[0])}`, tone: 'ok', valid: true };
  }
  // 与引擎领出规则一致：取最强解释
  return { hint: `可出：${describeHand(all[0])}`, tone: 'ok', valid: true };
}

export default function App() {
  const [game, setGame] = useState<GameState | null>(() => startFirstRound(1, '2'));
  const gameRef = useRef<GameState | null>(game);
  const [difficulty, setDifficulty] = useState<AiTier>('normal');
  /** DanZero 模型是否已就绪：就绪前大师档由困难级启发式平滑回退，就绪后自动接管 */
  const [danZeroReady, setDanZeroReady] = useState(false);
  /** 新大师（树搜索）资源/多核池是否已就绪（未就绪时回退困难档启发式） */
  const [searchMasterReady, setSearchMasterReady] = useState(false);
  /** 新大师资源加载失败标记（UI 提示用；切换档位可重试） */
  const [searchMasterError, setSearchMasterError] = useState(false);
  /** 新大师主线程实际生效推理后端（wasm / js 回退；null = 未加载） */
  const [onlineBackend, setOnlineBackend] = useState<'wasm' | 'js' | null>(null);
  /**
   * 新大师当前 WorkerPool 实际核数（独立 state 触发重渲染：仅改 poolRef 不会刷新 UI 文案）。
   * null = 尚未创建池 / 正在重建 / 主线程内联。
   */
  const [onlinePoolCores, setOnlinePoolCores] = useState<SearchCoreCount | null>(null);
  /**
   * 新大师 WorkerPool 并发核数（1/2/4）：设置面板“并发数”与测速面板共用；
   * 持久化到 localStorage（读取失败时回退 pickOnlineCoreCount 自动值）。
   */
  const [searchCores, setSearchCores] = useState<SearchCoreCount>(() => loadSearchCores());
  const handleSearchCoresChange = (cores: SearchCoreCount): void => {
    const next = clampCores(cores) as SearchCoreCount;
    setSearchCores(next);
    saveSearchCores(next);
  };
  /** 新大师共享资源（模型 + 权重字节 + 内核字节） */
  const onlineAssetsRef = useRef<OnlineMasterAssets | null>(null);
  /** 新大师多核池（离开档位 / 卸载时释放；失败后置 null 走主线程内联） */
  const poolRef = useRef<WorkerPool | null>(null);
  /** AI 花名册：按「难度档 + 当前 GameRound 实例」缓存（新一局 / 切难度时重建记牌状态） */
  const rosterRef = useRef<AiRoster | null>(null);

  const [selected, setSelected] = useState<ReadonlySet<string>>(() => new Set<string>());
  /** 智能理牌分组视图中被锁定的牌组：切换方案时保持原封不动，仅对剩余手牌重新理牌 */
  const [lockedGroups, setLockedGroups] = useState<readonly HandGroup[]>([]);
  const [sortMode, setSortMode] = useState<SortMode>('plan');
  /**
   * 当前选中的理牌策略标识（策略名称标签，而非数组下标）：
   * 出牌 / 明牌变化后即便方案数量或顺序改变，也按策略名称精准还原，绝不自己跳变；
   * 仅在玩家主动点击【智能理牌】或重开新局时才切换策略。
   */
  const [planLabel, setPlanLabel] = useState<string>(DEFAULT_PLAN_LABEL);
  const [planCount, setPlanCount] = useState(3);
  const [smartSelectOn, setSmartSelectOn] = useState(true);
  /** 监控模式（AI 明牌调试台，默认关闭）：仅影响 UI 观察层，不改变任何 AI 观测 / 决策 */
  const [monitorMode, setMonitorMode] = useState(false);
  /** 监控 / 观战暂停：为 true 时冻结 AI 出牌定时器 */
  const [paused, setPaused] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [hintNote, setHintNote] = useState<string | null>(null);
  const [flow, setFlow] = useState<TributeFlowState | null>(null);
  const [ceremony, setCeremony] = useState<TributeShowcaseData | null>(null);
  const [soundOn, setSoundOn] = useState<boolean>(() => !isMuted());
  const hintCursorRef = useRef(0);
  const lastResultRef = useRef<RoundResult | null>(null);
  const pendingTeamLevelsRef = useRef<TeamLevels | null>(null);

  function commit(next: GameState) {
    gameRef.current = next;
    setGame(next);
  }

  // 轮到 AI 时按 ai_v2 `suggestedDelayMs(difficulty, rng)` 的思考节拍自动行动
  // （进贡 / 还贡展示期间暂停，展示结束后再正式进入首轮出牌；
  //  监控 / 观战点击【暂停】时冻结定时器，继续后重新计时恢复出牌）。
  // 防作弊隔离：AI 只读取 adapter 的 observeRound 生成的只读 Observation 与 legalActions 合法集合。
  // 新大师（树搜索）走异步决策 chooseActionAsync（WorkerPool 跨核 + WASM），守卫：
  //  - effect 清理（切难度 / 重开 / 暂停 / 卸载）后到达的结果直接丢弃；
  //  - 结果落地前再次校验「同一局实例 + 仍轮到该座位 + 未结束」，避免陈旧动作污染局面；
  //  - 多核/搜索异常时销毁可疑池并退回主线程内联重试一次，再失败则用公开合法候选兜底（绝不卡死）。
  useEffect(() => {
    if (!game || game.result || ceremony || paused) return;
    const turn = game.round.currentTurn;
    if (!isAiSeat(turn)) return;

    const delayMs = suggestedDelayMs(heuristicDifficultyOf(difficulty), Math.random);
    let cancelled = false;

    const applyAgentAction = (
      latest: GameState,
      action: AgentAction | null,
      legal: ReturnType<typeof legalActions>,
    ): void => {
      const before = latest.round.events.length;
      let passed = false;
      try {
        if (action === null) throw new Error('AI 未返回动作');
        if (action === 'pass') {
          if (!legal.canPass) throw new Error('AI 在领出时返回 pass');
          latest.round.pass(turn);
          passed = true;
        } else {
          const validation = latest.round.validatePlay(turn, action.cards);
          if (!validation.ok) throw new Error(`AI 动作未通过引擎校验：${validation.message}`);
          latest.round.play(turn, action.cards);
        }
      } catch (error) {
        console.error('AI 行动异常：', error);
        // 兜底：只用公开合法候选保证对局继续（不读取任何隐藏信息）
        if (legal.canPass) {
          latest.round.pass(turn);
          passed = true;
        } else if (legal.combos.length > 0) {
          latest.round.play(turn, legal.combos[0].cards);
        }
      }
      const freshEvents = latest.round.events.slice(before);
      const playEvent = freshEvents.find((event) => event.type === 'play');
      if (playEvent && playEvent.type === 'play') {
        playSound(playEvent.hand.bombTier > BOMB_TIER.NONE ? 'bomb' : 'play');
      } else if (passed) {
        playSound('pass');
      }
      commit(advanceState(latest));
    };

    const timer = window.setTimeout(() => {
      if (cancelled) return;
      const latest = gameRef.current;
      if (!latest || latest.result) return;
      if (latest.round.currentTurn !== turn) return;
      const onlineReady =
        difficulty === 'danzeroSearch' && searchMasterReady && onlineAssetsRef.current !== null;
      const cachedRoster = rosterRef.current;
      const roster =
        cachedRoster &&
        cachedRoster.tier === difficulty &&
        cachedRoster.round === latest.round &&
        cachedRoster.online === onlineReady
          ? cachedRoster
          : createAiRoster(
              latest.round,
              difficulty,
              onlineReady ? onlineAssetsRef.current : null,
              onlineReady ? poolRef.current : null,
            );
      rosterRef.current = roster;
      const agent = roster.agents[turn];
      const observation = observeRound(latest.round, turn);
      const legal = legalActions(observation);

      if (agent instanceof DanZeroSearchAgent) {
        const usedPool = poolRef.current;
        void (async () => {
          let action: AgentAction | null = null;
          try {
            action = await agent.chooseActionAsync(observation, legal.combos, legal.canPass);
          } catch (error) {
            if (cancelled) return; // 已被取消（切难度 / 重开 / 暂停 / 卸载 / 池释放）：丢弃，不重试
            console.warn('新大师异步搜索失败，销毁多核池并退回主线程内联重试：', error);
            if (poolRef.current !== null && poolRef.current === usedPool) {
              poolRef.current.dispose();
              poolRef.current = null;
            }
            // 同一花名册内其他新大师 Agent 也解绑已失效的池（全部退回主线程内联）
            const rosterNow = rosterRef.current;
            if (rosterNow !== null) {
              for (const seat of AI_SEATS) {
                const other = rosterNow.agents[seat];
                if (other instanceof DanZeroSearchAgent) other.setPool(null);
              }
            } else {
              agent.setPool(null);
            }
            try {
              action = await agent.chooseActionAsync(observation, legal.combos, legal.canPass);
            } catch (retryError) {
              console.error('新大师内联搜索仍失败，使用公开合法候选兜底：', retryError);
              action = null;
            }
          }
          if (cancelled) return;
          const nowLatest = gameRef.current;
          if (!nowLatest || nowLatest.result) return;
          if (nowLatest.round !== latest.round) return;
          if (nowLatest.round.currentTurn !== turn) return;
          applyAgentAction(nowLatest, action, legal);
        })();
        return;
      }

      let action: AgentAction | null = null;
      try {
        action = agent.chooseAction(observation, legal.combos, legal.canPass);
      } catch (error) {
        console.error('AI 行动异常：', error);
      }
      applyAgentAction(latest, action, legal);
    }, delayMs);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [game, difficulty, ceremony, paused, searchMasterReady]);

  // 大师档（DanZero）：选中后异步加载本地权重；完成后 DanZeroAgent 自动接管出牌
  useEffect(() => {
    if (difficulty !== 'danzero' || danZeroReady) return;
    let cancelled = false;
    loadDanZeroModel()
      .then(() => {
        if (!cancelled) setDanZeroReady(true);
      })
      .catch((error: unknown) => {
        console.warn('DanZero 权重加载失败，暂由困难级 AI 代打：', error);
      });
    return () => {
      cancelled = true;
    };
  }, [difficulty, danZeroReady]);

  // 新大师（树搜索）：选中后异步装载 权重 + WASM 内核（失败回退 JS），并创建 WorkerPool；
  // 离开该档位 / 卸载时释放 WorkerPool；就绪后花名册自动重建为 DanZeroSearchAgent。
  useEffect(() => {
    if (difficulty !== 'danzeroSearch') return;
    let cancelled = false;
    let createdPool: WorkerPool | null = null;
    setSearchMasterError(false);
    loadOnlineMaster()
      .then((assets) => {
        if (cancelled) return;
        onlineAssetsRef.current = assets;
        try {
          createdPool = new WorkerPool(
            assets.weightBuffer,
            searchCores,
            assets.kernelBytes !== null ? { wasmKernelBytes: assets.kernelBytes } : {},
          );
          poolRef.current = createdPool;
          setOnlinePoolCores(createdPool.activeCoreCount as SearchCoreCount);
        } catch (error) {
          console.warn('新大师 WorkerPool 创建失败，将退回主线程内联搜索：', error);
          poolRef.current = null;
          setOnlinePoolCores(null);
        }
        setOnlineBackend(assets.backend);
        setSearchMasterReady(true);
      })
      .catch((error: unknown) => {
        console.warn('新大师资源加载失败，暂由困难级 AI 代打：', error);
        if (!cancelled) setSearchMasterError(true);
      });
    return () => {
      cancelled = true;
      if (createdPool !== null) createdPool.dispose();
      if (poolRef.current === createdPool) poolRef.current = null;
      onlineAssetsRef.current = null;
      rosterRef.current = null;
      setOnlinePoolCores(null);
      setSearchMasterReady(false);
    };
  }, [difficulty, searchCores]);

  // 进贡 / 还贡桌面展示：停留 2.8 秒后自动进入首轮出牌（也可点【立即开始】提前跳过）
  useEffect(() => {
    if (!ceremony) return;
    const timer = window.setTimeout(() => setCeremony(null), CEREMONY_MS);
    return () => window.clearTimeout(timer);
  }, [ceremony]);

  // 人类一方获胜时播放胜利提示音
  useEffect(() => {
    const result = game?.result ?? null;
    if (!result) {
      lastResultRef.current = null;
      return;
    }
    if (lastResultRef.current === result) return;
    lastResultRef.current = result;
    if (result.winningTeam === teamOf(HUMAN_SEAT)) playSound('win');
  }, [game?.result]);

  const round = game?.round ?? null;
  const level: Level = game?.level ?? '2';

  /**
   * 测速与性能体检：对「当前局面（以南家视角观测）」跑一遍 DanZeroSearchEngine。
   * 独立入口，不改变现行 AI 决策路径；权重优先走 IndexedDB 缓存，WorkerPool 跨核分发。
   */
  const runBenchmark = async (config: BenchmarkRunConfig): Promise<DanZeroSearchResult | null> => {
    const latest = gameRef.current;
    if (!latest || !latest.round || latest.round.isFinished) return null;
    const obs = observeRound(latest.round, HUMAN_SEAT);
    const belief = new Belief(DEFAULT_AI_CONFIG).update(obs);
    const buffer = await loadWeightBuffer(DANZERO_MODEL_URL);
    const model = new DanZeroModel(buffer);
    const pool = new WorkerPool(buffer, config.cores);
    try {
      return await decideSearchWithPool(
        obs,
        belief,
        model,
        config.tier,
        config.triggerMode,
        pool,
        {},
      );
    } finally {
      pool.dispose();
    }
  };

  const benchmarkPanel = (
    <SearchBenchmarkPanel
      onRun={runBenchmark}
      cores={searchCores}
      onCoresChange={handleSearchCoresChange}
    />
  );
  /** 进贡 / 还贡展示期间锁定操作，展示结束后才正式进入首轮出牌 */
  const humanTurn =
    round !== null && !round.isFinished && round.currentTurn === HUMAN_SEAT && ceremony === null;

  /**
   * 人类还贡选牌阶段：新一局手牌已发好但进还贡尚未结算。
   * 此时底部手牌区直接展示新牌局手牌，并联动【智能理牌 / 策略切换 / 锁定】工具条。
   */
  const tributePending = flow !== null && flow.stage === 'return';
  const displayLevel: Level = tributePending && flow ? flow.level : level;
  const hand: readonly Card[] =
    tributePending && flow
      ? flow.context.hands[HUMAN_SEAT]
      : round
        ? round.handOf(HUMAN_SEAT)
        : [];
  const lastPlay = round?.lastValidMove ?? null;
  /** 已打出的明牌：既供合规记牌器统计，也供“残局动态推荐”理牌策略使用（绝不读暗牌） */
  const playedCards = round ? playedCardsFromEvents(round.events) : [];
  /** 还贡 / 挑牌阶段新一局尚未开打，没有已出明牌 */
  const strategyPlayedCards = tributePending ? [] : playedCards;
  /** 上一轮（最近一墩已结束）出牌摘要：与当前轮并存展示在中央舞台（还贡 / 挑牌阶段不展示） */
  const previousTrick = round && !tributePending ? lastCompletedTrick(round.events) : null;
  /** 南家最近两轮出牌摘要：本轮当前动作 + 上一轮动作，供手牌工具条并列展示 */
  const southCurrentTurn = tributePending ? null : seatActionSummary(game?.activities.south);
  const southPreviousTurn =
    !tributePending && previousTrick ? trickSeatActionText(previousTrick, HUMAN_SEAT) : null;

  // 已锁定牌组：只保留仍完整存在于当前手牌中的组（打出 / 新一局后自动清理）
  const handIds = new Set(hand.map((card) => card.id));
  const activeLockedGroups = lockedGroups.filter(
    (group) =>
      group.cards.length > 0 && group.cards.every((card) => handIds.has(card.id)),
  );
  const lockedCardIds = new Set(
    activeLockedGroups.flatMap((group) => group.cards.map((card) => card.id)),
  );
  const remainingHand = hand.filter((card) => !lockedCardIds.has(card.id));

  /**
   * 智能理牌：只对【剩余未锁定的手牌】生成最多 planCount 套互不相同的推荐方案，
   * 已锁定的牌组固定排在左侧、切换方案时原封不动；
   * 残局动态推荐只读取已打出明牌 + 自己手牌（绝不读暗牌）。
   */
  const plans = decomposeHandVariants(remainingHand, displayLevel, planCount, {
    playedCards: strategyPlayedCards,
  });
  // 按玩家记住的策略名称精准匹配还原（找不到同名策略时才回退到第 1 套方案）
  const planSelection = resolvePlanSelection(plans, planLabel);
  const safePlanIndex = planSelection.index;
  const activePlan: HandDecomposition | null =
    sortMode === 'plan' ? planSelection.plan : null;
  const unlockedGroups = activePlan ? decompositionToGroups(activePlan, displayLevel) : [];
  const planGroups: HandGroup[] | undefined =
    sortMode === 'plan' ? [...activeLockedGroups, ...unlockedGroups] : undefined;
  const lockedGroupKeys = new Set(
    activeLockedGroups.map((group) => groupCardsKey(group.cards)),
  );
  const displayedHand = planGroups
    ? planGroups.flatMap((group) => group.cards)
    : sortHandByNatural(hand);

  /**
   * 合并锁定牌组与剩余手牌拆牌方案后的完整方案，
   * 供智能选牌 / 智能提示识别“不得拆散”的高价值组合（含已锁定牌组）。
   */
  const mergedPlan: HandDecomposition | null = activePlan
    ? (() => {
        const lockedDecomposed = activeLockedGroups
          .map((group) => lockedGroupToDecomposed(group, displayLevel))
          .filter((group): group is DecomposedGroup => group !== null);
        const groups = [...lockedDecomposed, ...activePlan.groups];
        const bombValue = groups.reduce(
          (sum, group) => (group.isBomb ? sum + group.bombTier * 100 + group.value : sum),
          0,
        );
        return {
          ...activePlan,
          groups,
          handCount: activePlan.handCount + lockedDecomposed.length,
          bombValue,
        };
      })()
    : null;

  const selectedCards = hand.filter((card) => selected.has(card.id));
  const hintInfo = computeHint(selectedCards, displayLevel, lastPlay, humanTurn);
  const tributeSelectedCard =
    flow && flow.selectedId
      ? flow.options.find((card) => card.id === flow.selectedId) ?? null
      : null;
  const tributeHintText = `还贡选牌：在下方高亮手牌中点选 ≤10 非逢人配牌 · 已选：${
    tributeSelectedCard ? formatCard(tributeSelectedCard) : '未选择'
  }`;
  const hintText = tributePending ? tributeHintText : hintNote ?? hintInfo.hint;
  const hintTone: 'info' | 'ok' | 'warn' = tributePending
    ? tributeSelectedCard
      ? 'ok'
      : 'info'
    : hintNote
      ? 'ok'
      : hintInfo.tone;

  function handleToggleCard(cardId: string) {
    if (!humanTurn) return;
    hintCursorRef.current = 0;
    setHintNote(null);
    const latest = gameRef.current;
    const latestHand = latest?.round.handOf(HUMAN_SEAT) ?? hand;
    const latestLevel = latest?.level ?? level;
    const latestLastPlay = latest?.round.lastValidMove ?? null;

    // 再次点击已选中的牌：仅取消该单张（方便微调）
    if (selected.has(cardId)) {
      setSelected((prev) => {
        const next = new Set(prev);
        next.delete(cardId);
        return next;
      });
      playSound('select');
      return;
    }

    // 智能选牌：桌面已有上家牌型 + 当前未选中任何牌 → 自动凑齐能管上的组合
    if (smartSelectOn && selected.size === 0 && latestLastPlay) {
      const result = smartSelectForCard({
        hand: latestHand,
        level: latestLevel,
        lastPlay: latestLastPlay,
        clickedCardId: cardId,
        decomposition: mergedPlan,
      });
      if (result) {
        setSelected(new Set(result.cards.map((card) => card.id)));
        setHintNote(`智能选牌：${describeHand(result.hand)}`);
        playSound('select');
        return;
      }
    }

    setSelected((prev) => {
      const next = new Set(prev);
      next.add(cardId);
      return next;
    });
    playSound('select');
  }

  /** 【取消】：清空当前选中的牌（普通出牌 / 还贡选牌） */
  function handleCancelSelection() {
    if (tributePending) {
      if (!flow?.selectedId) return;
      setFlow((prev) => (prev && prev.selectedId ? { ...prev, selectedId: null } : prev));
      playSound('select');
      return;
    }
    if (!humanTurn || selected.size === 0) return;
    hintCursorRef.current = 0;
    setHintNote(null);
    setSelected(new Set<string>());
    playSound('select');
  }

  /** 点击牌组标签：一键全选整组（再次点击取消整组） */
  function handleSelectGroup(cards: readonly Card[]) {
    if (!humanTurn) return;
    hintCursorRef.current = 0;
    setHintNote(null);
    setSelected((prev) => {
      if (cards.every((card) => prev.has(card.id))) {
        const next = new Set(prev);
        for (const card of cards) next.delete(card.id);
        return next;
      }
      return new Set(cards.map((card) => card.id));
    });
    playSound('select');
  }

  /**
   * 划牌多选：按划过的区间 [lo, hi] 精准切换选中状态
   * （起始牌原本未选中 → 整段设为选中；原本已选中 → 整段取消选中），不触发智能选牌。
   * 传入空区间时恢复为起始快照 baseSelectedIds（拖回起点即撤销划选）。
   */
  function handleRangeSelect(
    cardIds: readonly string[],
    select: boolean,
    baseSelectedIds: ReadonlySet<string>,
  ) {
    if (!humanTurn) return;
    hintCursorRef.current = 0;
    setHintNote(null);
    setSelected(() => {
      const next = new Set(baseSelectedIds);
      for (const id of cardIds) {
        if (select) next.add(id);
        else next.delete(id);
      }
      return next;
    });
    if (cardIds.length > 0) playSound('select');
  }

  /** 锁定 / 解锁某个理牌牌组：锁定后切换理牌方案时该组保持不动 */
  function handleToggleLockGroup(group: HandGroup) {
    const key = groupCardsKey(group.cards);
    setLockedGroups((prev) => {
      const exists = prev.some((item) => groupCardsKey(item.cards) === key);
      if (exists) return prev.filter((item) => groupCardsKey(item.cards) !== key);
      return [...prev, group];
    });
    playSound('select');
  }

  /** 【提示】：复用拆牌方案与 AI 评估排序的智能提示，连续点击循环切换推荐 */
  function handleHint() {
    const latest = gameRef.current;
    if (!latest || latest.result) return;
    if (latest.round.currentTurn !== HUMAN_SEAT) return;
    const options = findSmartHintPlays(
      latest.round.handOf(HUMAN_SEAT),
      latest.level,
      latest.round.lastValidMove,
      mergedPlan,
    );
    if (options.length === 0) {
      setToast(latest.round.lastValidMove ? '没有大过桌面的牌' : '没有可出的牌');
      return;
    }
    const index = hintCursorRef.current % options.length;
    hintCursorRef.current = (index + 1) % options.length;
    const choice = options[index];
    setSelected(new Set(choice.cards.map((card) => card.id)));
    setHintNote(
      `提示 ${index + 1}/${options.length}：${smartHintLabel(choice)}${choice.isBomb ? '（炸弹）' : ''}`,
    );
    setToast(null);
    playSound('select');
  }

  function handlePlay() {
    const latest = gameRef.current;
    if (!latest || latest.result) return;
    if (latest.round.currentTurn !== HUMAN_SEAT) return;
    const cardsToPlay = hand.filter((card) => selected.has(card.id));
    const validation = latest.round.validatePlay(HUMAN_SEAT, cardsToPlay);
    if (!validation.ok) {
      setToast(validation.message);
      return;
    }
    const playedHand = latest.round.play(HUMAN_SEAT, cardsToPlay);
    playSound(playedHand.bombTier > BOMB_TIER.NONE ? 'bomb' : 'play');
    hintCursorRef.current = 0;
    setHintNote(null);
    setSelected(new Set<string>());
    // 打出锁定组中的任意一张牌后，该锁定组自动清理（剩余牌重新参与智能理牌）
    const playedIds = new Set(cardsToPlay.map((card) => card.id));
    setLockedGroups((prev) =>
      prev.filter((group) => !group.cards.some((card) => playedIds.has(card.id))),
    );
    setToast(null);
    commit(advanceState(latest));
  }

  function handlePass() {
    const latest = gameRef.current;
    if (!latest || latest.result) return;
    if (latest.round.currentTurn !== HUMAN_SEAT) return;
    if (latest.round.lastValidMove === null) {
      setToast('领出时不能不出，必须出牌');
      return;
    }
    latest.round.pass(HUMAN_SEAT);
    playSound('pass');
    hintCursorRef.current = 0;
    setHintNote(null);
    setSelected(new Set<string>());
    setToast(null);
    commit(advanceState(latest));
  }

  /**
   * 【智能理牌】：按 按大小排序 → 推荐方案 1/N → 推荐方案 2/N … 循环切换
   * （按策略名称切换；方案数量 / 顺序变化不会影响已选策略的稳定还原；
   *   从最后一套方案切回按大小排序时会重置记住的策略标识，下次重新从第 1 套方案开始，
   *   不会卡死在“最后一套 ⇄ 按大小”之间）
   */
  function handleSort() {
    const next = nextSortSelection(plans, { sortMode, label: planLabel });
    setSortMode(next.sortMode);
    setPlanLabel(next.label);
    playSound('select');
  }

  /** 调整可切换的推荐方案数量（1 ~ 5）；已选策略名称保持不动 */
  function handlePlanCountChange(next: number) {
    const clamped = Math.max(1, Math.min(5, Math.floor(next)));
    setPlanCount(clamped);
  }

  function handleToggleSound() {
    const mutedNow = toggleMuted();
    setSoundOn(!mutedNow);
  }

  /** 监控模式开关：关闭监控模式时同时退出暂停状态，恢复 AI 正常出牌 */
  function handleToggleMonitorMode() {
    const next = !monitorMode;
    setMonitorMode(next);
    if (!next) setPaused(false);
    playSound('select');
  }

  /** 监控 / 观战：【暂停】冻结 AI 出牌定时器，【继续】恢复倒计时 */
  function handleTogglePause() {
    setPaused((value) => !value);
    playSound('select');
  }

  /**
   * 开启进贡 / 还贡桌面展示：新一局手牌与首轮领出人已就绪，但先在牌桌中央亮出
   * 进贡牌与还贡牌（谁 ➔ 谁）停留 2.8 秒，随后自动进入首轮出牌（可点【立即开始】跳过）。
   */
  function beginCeremony(flowState: TributeFlowState) {
    const settlement = flowState.settlement;
    if (!settlement) {
      setFlow(flowState);
      return;
    }
    const teamLevels =
      pendingTeamLevelsRef.current ?? {
        northSouth: flowState.level,
        eastWest: flowState.level,
      };
    const roundNext = new GameRound({
      level: flowState.level,
      roundNumber: flowState.roundNumber,
      hands: settlement.hands,
      firstLead: settlement.firstLead,
      teamLevels,
    });
    const next: GameState = {
      round: roundNext,
      roundNumber: flowState.roundNumber,
      level: flowState.level,
      teamLevels,
      activities: freshActivities(),
      banner: `第 ${flowState.roundNumber} 局开始 · ${formatLevelStatus(teamLevels, flowState.level)}：${settlement.summary}`,
      result: null,
      processedEvents: 0,
    };
    hintCursorRef.current = 0;
    lastResultRef.current = null;
    setPaused(false);
    setFlow(null);
    setSelected(new Set<string>());
    setLockedGroups([]);
    setToast(null);
    setHintNote(null);
    setCeremony({
      exchanges: settlement.exchanges,
      resisted: settlement.resisted,
      firstLead: settlement.firstLead,
      roundNumber: flowState.roundNumber,
      summary: settlement.summary,
    });
    commit(next);
    playSound('play');
  }

  /** 【再来一局】：按胜方等级发牌并进入进贡交互流程（人类需决策时弹面板，否则直接桌面展示仪式） */
  function handleNextRound() {
    const latest = gameRef.current;
    if (!latest || !latest.result) return;
    const previous = latest.result;
    // 双队独立级数制：下一局全桌主牌 = 胜方升级后的级数；两队级数各自独立推进
    const nextLevel = previous.nextLevel;
    pendingTeamLevelsRef.current = previous.teamLevelsAfter;
    const roundNumber = latest.roundNumber + 1;
    const deal = dealCards(nextLevel, Math.random);
    const nextFlow = createTributeFlow({
      previousResult: previous,
      hands: deal.hands,
      level: nextLevel,
      roundNumber,
      humanSeat: HUMAN_SEAT,
      // AI 还贡选牌接入 ai_v2 `chooseReturn`（三档难度配置，大师 DanZero 档沿用困难档配置，经 adapter 只读 Observation 决策）；
      // 标准双贡规则：头游还牌→大贡者、二游还牌→小贡者（无优先挑牌）；人类手动还贡与桌面交接仪式展示流程不变。
      strategy: createTributeStrategy(difficulty),
    });
    hintCursorRef.current = 0;
    setPaused(false);
    setSelected(new Set<string>());
    setLockedGroups([]);
    setToast(null);
    setHintNote(null);
    setPlanLabel(DEFAULT_PLAN_LABEL);
    // 新一局 / 还贡选牌阶段默认回到智能理牌视图，方便对照牌型结构挑牌
    setSortMode('plan');
    if (nextFlow.stage === 'summary') {
      beginCeremony(nextFlow);
      return;
    }
    setFlow(nextFlow);
    playSound('select');
  }

  /** 进贡交互：点选还贡牌（下方手牌） */
  function handleTributeSelect(cardId: string) {
    if (!flow) return;
    setFlow((prev) => (prev ? selectTributeFlowCard(prev, cardId) : prev));
    playSound('select');
  }

  /** 还贡选牌：底部智能理牌手牌区直接点选合规的 ≤10 非逢人配牌 */
  function handleTributeHandSelect(cardId: string) {
    if (!flow || flow.stage !== 'return') return;
    if (!flow.options.some((card) => card.id === cardId)) return;
    handleTributeSelect(cardId);
  }

  /** 进贡弹窗：确认还贡 → 桌面展示进贡还贡牌面（停留 2.8 秒后进入首轮出牌） */
  function handleTributeConfirm() {
    if (!flow) return;
    const next = confirmTributeFlow(flow);
    if (next.stage === 'summary') {
      beginCeremony(next);
      return;
    }
    setFlow(next);
  }

  /** 进贡明细弹窗（兜底）：确认后同样进入桌面展示 */
  function handleTributeStart() {
    if (!flow) return;
    beginCeremony(flow);
  }

  /** 【立即开始】：跳过进贡还贡展示等待，立刻进入首轮出牌 */
  function handleSkipShowcase() {
    setCeremony(null);
    playSound('select');
  }

  /**
   * 【📥 导出对局记录】：把当前局的完整出牌流水（局数 / 级牌 / 四家座位 / 出牌 / Pass /
   * 接风 / 名次结算）导出为 .txt，文件尾部附带完整机器可读 JSON，方便拷出复盘分析。
   */
  function handleExportRound() {
    const latest = gameRef.current;
    if (!latest) return;
    const roundEvents = latest.round.events;
    const bundle = buildRoundExport({
      roundNumber: latest.roundNumber,
      level: latest.level,
      teamLevels: latest.teamLevels,
      events: roundEvents,
      result: latest.round.result,
      handCounts: {
        north: latest.round.handSizeOf('north'),
        east: latest.round.handSizeOf('east'),
        south: latest.round.handSizeOf('south'),
        west: latest.round.handSizeOf('west'),
      },
    });
    const saved = downloadTextFile(bundle.fileName, bundle.text);
    setToast(
      saved
        ? `已导出 ${bundle.fileName}（含 ${roundEvents.length} 条流水与完整 JSON）`
        : '当前环境不支持文件下载，无法导出对局记录',
    );
    playSound('select');
  }

  /** 【重新开始】：回到第 1 局、双方均打 2 */
  function handleRestart() {
    const next = startFirstRound(1, '2', INITIAL_TEAM_LEVELS);
    hintCursorRef.current = 0;
    lastResultRef.current = null;
    pendingTeamLevelsRef.current = null;
    setPaused(false);
    setFlow(null);
    setCeremony(null);
    setSelected(new Set<string>());
    setLockedGroups([]);
    setToast(null);
    setHintNote(null);
    setSortMode('plan');
    setPlanLabel(DEFAULT_PLAN_LABEL);
    commit(next);
  }

  if (!game || !round) return null;

  const handCounts = {
    north: round.handSizeOf('north'),
    east: round.handSizeOf('east'),
    south: round.handSizeOf('south'),
    west: round.handSizeOf('west'),
  };
  const sortLabel =
    sortMode === 'natural'
      ? '理牌 · 按大小'
      : `${activePlan?.label || '智能理牌'} ${safePlanIndex + 1}/${plans.length}`;

  // ---- 还贡选牌阶段：牌桌与底部手牌区切换到新一局数据 ----
  const boardTeamLevels =
    tributePending && game.result ? game.result.teamLevelsAfter : game.teamLevels;
  const boardRoundNumber = tributePending && flow ? flow.roundNumber : game.roundNumber;
  const boardActivities: Record<Seat, SeatAction> = tributePending
    ? {
        north: { kind: 'idle' },
        east: { kind: 'idle' },
        south: { kind: 'idle' },
        west: { kind: 'idle' },
      }
    : game.activities;
  const boardHandCounts =
    tributePending && flow
      ? {
          north: flow.context.hands.north.length,
          east: flow.context.hands.east.length,
          south: flow.context.hands.south.length,
          west: flow.context.hands.west.length,
        }
      : handCounts;
  const boardBanner =
    tributePending && flow
      ? `第 ${flow.roundNumber} 局 · 还贡选牌：在下方手牌中点选要还出的牌`
      : game.banner;
  /** 人类还贡时，底部手牌区仅合规的 ≤10 非逢人配牌高亮可点，其余牌置灰防误触 */
  const eligibleIds =
    tributePending && flow && flow.stage === 'return'
      ? new Set(flow.options.map((card) => card.id))
      : undefined;
  const playerSelectedIds: ReadonlySet<string> =
    tributePending && flow
      ? new Set<string>(flow.selectedId ? [flow.selectedId] : [])
      : selected;
  const playerIsMyTurn = tributePending ? flow?.stage === 'return' : humanTurn;
  /**
   * 人类玩家已出完牌但本局尚未结束（对家 / 对手仍在争夺名次）→ 自动进入观战态：
   * 仅把剩余未出完牌的各家手牌正面亮给人类观察，AI 之间依然严格盲打隔离。
   */
  const spectating =
    !tributePending && round !== null && !round.isFinished && round.handSizeOf(HUMAN_SEAT) === 0;
  /**
   * 亮牌数据（仅 UI 观察层）：开启监控模式或人类出完牌自动观战时，展示三位 AI 的当前手牌。
   * 绝不注入 AIPlayerObservation，AI 底层决策依然只读取自身手牌与公开信息。
   */
  const revealedHands =
    !tributePending && round !== null && (monitorMode || spectating)
      ? {
          north: round.handOf('north'),
          east: round.handOf('east'),
          west: round.handOf('west'),
        }
      : null;
  const tributePanel =
    tributePending && flow ? (
      <TributeDialog
        flow={flow}
        onConfirm={handleTributeConfirm}
        onStartRound={handleTributeStart}
      />
    ) : null;

  return (
    <div className="app">
      <GameBoard
        level={displayLevel}
        teamLevels={boardTeamLevels}
        roundNumber={boardRoundNumber}
        currentTurn={tributePending ? HUMAN_SEAT : round.currentTurn}
        lastPlay={tributePending ? null : lastPlay}
        lastMoveBy={tributePending ? null : round.lastMoveBy}
        previousTrick={previousTrick}
        activities={boardActivities}
        handCounts={boardHandCounts}
        finishedOrder={tributePending ? [] : round.finishedOrder}
        banner={boardBanner}
        soundOn={soundOn}
        onToggleSound={handleToggleSound}
        difficulty={difficulty}
        onDifficultyChange={setDifficulty}
        difficultyNote={
          difficulty === 'danzero' && !danZeroReady
            ? 'DanZero 权重加载中…（暂由困难级 AI 代打，就绪后自动接管）'
            : difficulty === 'danzeroSearch'
              ? searchMasterReady
                ? `新大师已启用：神经网络 + 树搜索（${onlineBackend === 'wasm' ? 'WASM 加速' : 'JS 回退'}${poolRef.current ? ` · ${onlinePoolCores ?? poolRef.current.activeCoreCount} 核并行` : ' · 单线程内联'}）`
                : searchMasterError
                  ? '新大师资源加载失败，暂由困难级 AI 代打（可重新选择该档位重试）'
                  : '新大师资源加载中…（暂由困难级 AI 代打，就绪后自动接管）'
              : null
        }
        benchmark={benchmarkPanel}
        searchCores={searchCores}
        onSearchCoresChange={handleSearchCoresChange}
        planCount={planCount}
        onPlanCountChange={handlePlanCountChange}
        smartSelect={smartSelectOn}
        onToggleSmartSelect={() => setSmartSelectOn((on) => !on)}
        onRestart={handleRestart}
        onExportRound={handleExportRound}
        showcase={ceremony}
        onSkipShowcase={handleSkipShowcase}
        tributePanel={tributePanel}
        playedCards={tributePending ? [] : playedCards}
        myHand={hand}
        monitorMode={monitorMode}
        onToggleMonitorMode={handleToggleMonitorMode}
        paused={paused}
        onTogglePause={handleTogglePause}
        revealedHands={revealedHands}
        spectating={spectating}
      >
        <PlayerHand
          cards={displayedHand}
          level={displayLevel}
          selectedIds={playerSelectedIds}
          isMyTurn={playerIsMyTurn}
          canPlay={tributePending ? false : humanTurn && hintInfo.valid}
          canPass={tributePending ? false : humanTurn && lastPlay !== null}
          canHint={tributePending ? false : humanTurn}
          hint={spectating ? '你已出完牌 · 观战中：剩余玩家继续争夺名次' : hintText}
          hintTone={spectating ? 'info' : hintTone}
          spectating={spectating}
          previousTurn={tributePending ? undefined : southPreviousTurn}
          currentTurn={tributePending ? undefined : southCurrentTurn}
          sortLabel={sortLabel}
          groups={sortMode === 'plan' ? planGroups : undefined}
          eligibleIds={eligibleIds}
          lockedGroupKeys={lockedGroupKeys}
          onSelectGroup={tributePending ? undefined : handleSelectGroup}
          onToggleLockGroup={handleToggleLockGroup}
          onRangeSelect={tributePending ? undefined : handleRangeSelect}
          onToggleCard={tributePending ? handleTributeHandSelect : handleToggleCard}
          onPlay={handlePlay}
          onPass={handlePass}
          onCancel={handleCancelSelection}
          canCancel={tributePending ? flow?.selectedId != null : selected.size > 0}
          onSort={handleSort}
          onHint={handleHint}
        />
      </GameBoard>

      {toast ? (
        <button type="button" className="toast" onClick={() => setToast(null)}>
          {toast}
        </button>
      ) : null}

      {game.result && !flow ? (
        <ResultOverlay
          result={game.result}
          onNextRound={handleNextRound}
          onRestart={handleRestart}
          onExport={handleExportRound}
        />
      ) : null}

      {flow && flow.stage === 'summary' ? (
        <TributeDialog
          flow={flow}
          onConfirm={handleTributeConfirm}
          onStartRound={handleTributeStart}
        />
      ) : null}
    </div>
  );
}

interface ResultOverlayProps {
  result: RoundResult;
  onNextRound: () => void;
  onRestart: () => void;
  /** 【📥 导出本局记录】：导出本局完整出牌流水（文本明细 + 尾部机器可读 JSON） */
  onExport: () => void;
}

function ResultOverlay({ result, onNextRound, onRestart, onExport }: ResultOverlayProps) {
  const humanWon = result.winningTeam === teamOf(HUMAN_SEAT);
  const rows: Array<{ label: string; seat: Seat }> = result.isDoubleDown
    ? [
        { label: '头游', seat: result.first },
        { label: '二游', seat: result.second },
        ...result.lastPlace.map((seat) => ({ label: '末游（并列）', seat })),
      ]
    : [
        { label: '头游', seat: result.first },
        { label: '二游', seat: result.second },
        { label: '三游', seat: result.third ?? result.second },
        { label: '末游', seat: result.fourth ?? result.first },
      ];

  const tributeNote = result.isDoubleDown
    ? `下一局双贡：败方 ${result.lastPlace.map(seatLabel).join('、')} 各向头游、二游进贡最大牌`
    : `下一局单贡：末游 ${seatLabel(result.lastPlace[0])} 向头游 ${seatLabel(result.first)} 进贡最大牌`;

  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-label="本局结算">
      <div className="result-panel">
        <div className="result-panel__confetti" aria-hidden="true">
          🎉 🎊 🎉
        </div>
        <h2 className="result-panel__title">{humanWon ? '恭喜获胜！' : '惜败一局'}</h2>
        <p className="result-panel__subtitle">
          第 {result.roundNumber} 局 · 打 {result.levelPlayed} ·{' '}
          {result.isDoubleDown ? '双下提前结束' : '决出三游结束'}
        </p>

        <ul className="result-panel__ranks">
          {rows.map((row) => (
            <li
              key={`${row.label}-${row.seat}`}
              className={`result-row ${row.seat === HUMAN_SEAT ? 'result-row--human' : ''}`}
            >
              <span className="result-row__pos">{row.label}</span>
              <span className="result-row__seat">
                {seatLabel(row.seat)}家{row.seat === HUMAN_SEAT ? '（你）' : ''}
              </span>
            </li>
          ))}
        </ul>

        <div className="result-panel__upgrade">
          {teamLabel(result.winningTeam)} 升级
          <span className="result-panel__stars">{'★'.repeat(result.upgrade)}</span>
          <strong>
            {' '}
            +{result.upgrade} 级（{result.winnerLevelBefore} → {result.nextLevel}）
          </strong>
        </div>
        <div className="result-panel__tribute">
          {result.passedA ? '成功过 A · 赢得整场大胜利！' : tributeNote}
        </div>

        <div className="result-panel__actions">
          {result.passedA ? (
            <button type="button" className="btn btn--primary" onClick={onRestart}>
              开启新循环（回到打 2）
            </button>
          ) : (
            <>
              <button type="button" className="btn btn--primary" onClick={onNextRound}>
                再来一局
              </button>
              <button type="button" className="btn btn--ghost" onClick={onRestart}>
                重新开始（回到打 2）
              </button>
            </>
          )}
        </div>

        <div className="result-panel__export-row">
          <button
            type="button"
            className="result-export"
            onClick={onExport}
            title="导出本局出牌流水明细（文本 + 尾部完整机器可读 JSON）"
          >
            📥 导出本局记录
          </button>
        </div>
      </div>
    </div>
  );
}
