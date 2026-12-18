import { useEffect, useRef, useState } from 'react';
import './App.css';
import { canBeat, evaluateAll, naturalValue } from './core/CardEvaluator';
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
import { decompositionToGroups } from './core/PatternSorter';
import { findSmartHintPlays, smartHintLabel } from './core/SmartHint';
import { smartSelectForCard } from './core/SmartSelect';
import {
  confirmTributeFlow,
  createTributeFlow,
  selectTributeFlowCard,
} from './core/TributeFlow';
import type { TributeFlowState } from './core/TributeFlow';
import { decomposeHandVariants } from './core/ai/HandDecomposer';
import type { HandDecomposition } from './core/ai/HandDecomposer';
import { GuanDanAI, chooseSmartReturnCard } from './core/ai';
import type { AIDifficulty } from './core/ai';
import { GameBoard } from './components/GameBoard';
import type { SeatAction, TributeShowcaseData } from './components/GameBoard';
import { PlayerHand } from './components/PlayerHand';
import { TributeDialog } from './components/TributeDialog';
import { BOMB_TIER } from './core/types';
import type { Card, EvaluatedHand, Level } from './core/types';
import { isMuted, playSound, toggleMuted } from './utils/sound';

/** 理牌模式：按大小排序 / 智能理牌（推荐方案 1..N 循环切换） */
type SortMode = 'natural' | 'plan';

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

/** AI 行动延迟（毫秒）：让 AI 出牌更自然，避免瞬间刷屏 */
const AI_DELAY_MS = 800;
/** 进贡 / 还贡桌面展示时长（2.5 ~ 3 秒之间） */
const CEREMONY_MS = 2800;
const POSITION_TEXT = ['头游', '二游', '三游', '末游'];
const HUMAN_SEAT: Seat = 'south';

function freshActivities(): Record<Seat, SeatAction> {
  return {
    north: { kind: 'idle' },
    east: { kind: 'idle' },
    south: { kind: 'idle' },
    west: { kind: 'idle' },
  };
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
    // 与引擎跟牌规则一致：取能压过的最弱解释
    return { hint: `可出：${describeHand(winners[winners.length - 1])}`, tone: 'ok', valid: true };
  }
  // 与引擎领出规则一致：取最强解释
  return { hint: `可出：${describeHand(all[0])}`, tone: 'ok', valid: true };
}

export default function App() {
  const [game, setGame] = useState<GameState | null>(() => startFirstRound(1, '2'));
  const gameRef = useRef<GameState | null>(game);
  const [difficulty, setDifficulty] = useState<AIDifficulty>('medium');
  const agentsRef = useRef<Partial<Record<Seat, GuanDanAI>> | null>(null);
  if (agentsRef.current === null) {
    agentsRef.current = {
      north: new GuanDanAI('north', 'medium'),
      east: new GuanDanAI('east', 'medium'),
      west: new GuanDanAI('west', 'medium'),
    };
  }

  const [selected, setSelected] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [sortMode, setSortMode] = useState<SortMode>('plan');
  const [planIndex, setPlanIndex] = useState(0);
  const [planCount, setPlanCount] = useState(3);
  const [smartSelectOn, setSmartSelectOn] = useState(true);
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

  // 轮到 AI 时延迟 0.8 秒自动行动（进贡 / 还贡展示期间暂停，展示结束后再正式进入首轮出牌）
  useEffect(() => {
    if (!game || game.result || ceremony) return;
    const turn = game.round.currentTurn;
    if (turn === HUMAN_SEAT) return;

    const timer = window.setTimeout(() => {
      const latest = gameRef.current;
      if (!latest || latest.result) return;
      if (latest.round.currentTurn !== turn) return;
      const agent = agentsRef.current?.[turn];
      if (!agent) return;
      agent.setDifficulty(difficulty);
      const before = latest.round.events.length;
      try {
        const decision = agent.takeTurn(latest.round);
        const freshEvents = latest.round.events.slice(before);
        const playEvent = freshEvents.find((event) => event.type === 'play');
        if (playEvent && playEvent.type === 'play') {
          playSound(playEvent.hand.bombTier > BOMB_TIER.NONE ? 'bomb' : 'play');
        } else if (decision.type === 'pass') {
          playSound('pass');
        }
      } catch (error) {
        console.error('AI 行动异常：', error);
      }
      commit(advanceState(latest));
    }, AI_DELAY_MS);

    return () => window.clearTimeout(timer);
  }, [game, difficulty, ceremony]);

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
  /** 进贡 / 还贡展示期间锁定操作，展示结束后才正式进入首轮出牌 */
  const humanTurn =
    round !== null && !round.isFinished && round.currentTurn === HUMAN_SEAT && ceremony === null;
  const lastPlay = round?.lastValidMove ?? null;
  const hand = round ? round.handOf(HUMAN_SEAT) : [];
  /** 已打出的明牌：既供合规记牌器统计，也供“残局动态推荐”理牌策略使用（绝不读暗牌） */
  const playedCards = round ? playedCardsFromEvents(round.events) : [];

  /**
   * 智能理牌：生成最多 planCount 套互不相同的推荐方案（附策略名称标签），
   * 按方案序号循环切换；残局动态推荐只读取已打出明牌 + 自己手牌。
   */
  const plans = decomposeHandVariants(hand, level, planCount, { playedCards });
  const safePlanIndex = plans.length > 0 ? Math.min(planIndex, plans.length - 1) : 0;
  const activePlan: HandDecomposition | null =
    sortMode === 'plan' ? plans[safePlanIndex] ?? null : null;
  const planGroups = activePlan ? decompositionToGroups(activePlan, level) : undefined;
  const displayedHand = planGroups
    ? planGroups.flatMap((group) => group.cards)
    : sortHandByNatural(hand);

  const selectedCards = hand.filter((card) => selected.has(card.id));
  const hintInfo = computeHint(selectedCards, level, lastPlay, humanTurn);
  const hintText = hintNote ?? hintInfo.hint;
  const hintTone: 'info' | 'ok' | 'warn' = hintNote ? 'ok' : hintInfo.tone;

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
        decomposition: activePlan,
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

  /** 【提示】：复用拆牌方案与 AI 评估排序的智能提示，连续点击循环切换推荐 */
  function handleHint() {
    const latest = gameRef.current;
    if (!latest || latest.result) return;
    if (latest.round.currentTurn !== HUMAN_SEAT) return;
    const options = findSmartHintPlays(
      latest.round.handOf(HUMAN_SEAT),
      latest.level,
      latest.round.lastValidMove,
      activePlan,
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
   */
  function handleSort() {
    if (sortMode === 'natural') {
      setSortMode('plan');
      setPlanIndex(0);
    } else if (safePlanIndex + 1 < plans.length) {
      setPlanIndex(safePlanIndex + 1);
    } else {
      setSortMode('natural');
      setPlanIndex(0);
    }
    playSound('select');
  }

  /** 调整可切换的推荐方案数量（1 ~ 5） */
  function handlePlanCountChange(next: number) {
    const clamped = Math.max(1, Math.min(5, Math.floor(next)));
    setPlanCount(clamped);
    setPlanIndex((index) => (index >= clamped ? 0 : index));
  }

  function handleToggleSound() {
    const mutedNow = toggleMuted();
    setSoundOn(!mutedNow);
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
    setFlow(null);
    setSelected(new Set<string>());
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
      // 中 / 高级 AI 使用智能还贡（拆牌后最孤立的废牌，不破坏顺子 / 炸弹 / 连对）
      strategy: difficulty !== 'novice' ? { chooseReturnCard: chooseSmartReturnCard } : undefined,
    });
    hintCursorRef.current = 0;
    setSelected(new Set<string>());
    setToast(null);
    setHintNote(null);
    setPlanIndex(0);
    if (nextFlow.stage === 'summary') {
      beginCeremony(nextFlow);
      return;
    }
    setFlow(nextFlow);
    playSound('select');
  }

  /** 进贡弹窗：点选还贡牌 / 优先挑选牌 */
  function handleTributeSelect(cardId: string) {
    setFlow((prev) => (prev ? selectTributeFlowCard(prev, cardId) : prev));
    playSound('select');
  }

  /** 进贡弹窗：确认还贡 / 优先挑选 → 桌面展示进贡还贡牌面（停留 2.8 秒后进入首轮出牌） */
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

  /** 【重新开始】：回到第 1 局、双方均打 2 */
  function handleRestart() {
    const next = startFirstRound(1, '2', INITIAL_TEAM_LEVELS);
    hintCursorRef.current = 0;
    lastResultRef.current = null;
    pendingTeamLevelsRef.current = null;
    setFlow(null);
    setCeremony(null);
    setSelected(new Set<string>());
    setToast(null);
    setHintNote(null);
    setSortMode('plan');
    setPlanIndex(0);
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
      : `${activePlan?.label ?? '智能理牌'} ${safePlanIndex + 1}/${plans.length}`;

  return (
    <div className="app">
      <GameBoard
        level={game.level}
        teamLevels={game.teamLevels}
        roundNumber={game.roundNumber}
        currentTurn={round.currentTurn}
        lastPlay={lastPlay}
        lastMoveBy={round.lastMoveBy}
        activities={game.activities}
        handCounts={handCounts}
        finishedOrder={round.finishedOrder}
        banner={game.banner}
        soundOn={soundOn}
        onToggleSound={handleToggleSound}
        difficulty={difficulty}
        onDifficultyChange={setDifficulty}
        planCount={planCount}
        onPlanCountChange={handlePlanCountChange}
        smartSelect={smartSelectOn}
        onToggleSmartSelect={() => setSmartSelectOn((on) => !on)}
        onRestart={handleRestart}
        showcase={ceremony}
        onSkipShowcase={handleSkipShowcase}
        playedCards={playedCards}
        myHand={hand}
      >
        <PlayerHand
          cards={displayedHand}
          level={game.level}
          selectedIds={selected}
          isMyTurn={humanTurn}
          canPlay={humanTurn && hintInfo.valid}
          canPass={humanTurn && lastPlay !== null}
          canHint={humanTurn}
          hint={hintText}
          hintTone={hintTone}
          sortLabel={sortLabel}
          groups={sortMode === 'plan' ? planGroups : undefined}
          onSelectGroup={handleSelectGroup}
          onToggleCard={handleToggleCard}
          onPlay={handlePlay}
          onPass={handlePass}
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
        />
      ) : null}

      {flow ? (
        <TributeDialog
          flow={flow}
          onSelect={handleTributeSelect}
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
}

function ResultOverlay({ result, onNextRound, onRestart }: ResultOverlayProps) {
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
        <div className="result-panel__next">
          {result.passedA ? '成功过 A！' : `下一局全桌主牌：打 ${result.nextLevel}`}
        </div>
        <div className="result-panel__levels">
          {formatLevelStatus(result.teamLevelsAfter, result.nextLevel)}
        </div>
        <div className="result-panel__tribute">{tributeNote}</div>

        <div className="result-panel__actions">
          <button type="button" className="btn btn--primary" onClick={onNextRound}>
            再来一局
          </button>
          <button type="button" className="btn btn--ghost" onClick={onRestart}>
            重新开始（回到打 2）
          </button>
        </div>
      </div>
    </div>
  );
}
