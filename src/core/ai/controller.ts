/**
 * AI 观测构建与对局接入适配层
 *
 * 这里是唯一允许接触 GameRound 的 AI 相关代码：它把牌局中【合规公开信息】
 * 抽取成严格只读的 AIPlayerObservation 后交给策略函数；策略函数本身永远
 * 拿不到 GameRound 或其他玩家的真实手牌。
 */

import { playedCardsFromEvents } from '../CardCounter';
import { effectiveRankValue } from '../CardEvaluator';
import { partnerOf } from '../Deck';
import type { Seat } from '../Deck';
import type { EvaluatedHand } from '../types';
import type { GameRound, RoundEvent } from '../GameRound';
import { decideExpertAI } from './ExpertAI';
import type { ExpertAIOptions } from './ExpertAI';
import { decideMediumAI } from './MediumAI';
import { decideNoviceAI } from './NoviceAI';
import type {
  AIDecision,
  AIDifficulty,
  AIPlayerObservation,
  PublicPassRecord,
} from './types';

/** 从公开事件日志重建“谁面对哪手牌 Pass”的历史（纯公开信息） */
function collectPassHistory(events: readonly RoundEvent[]): PublicPassRecord[] {
  const records: PublicPassRecord[] = [];
  let lastPlay: EvaluatedHand | null = null;
  let lastPlayer: Seat | null = null;
  for (const event of events) {
    if (event.type === 'play') {
      lastPlay = event.hand;
      lastPlayer = event.player;
    } else if (event.type === 'pass') {
      if (lastPlay) {
        records.push(
          Object.freeze({ player: event.player, faced: lastPlay, facedBy: lastPlayer }),
        );
      }
    } else if (event.type === 'trickEnd') {
      lastPlay = null;
      lastPlayer = null;
    }
  }
  return records;
}

/** 从牌局中抽取合规观测：仅自己手牌 + 公开信息，绝不暴露其他玩家手牌 */
export function buildAIPlayerObservation(
  round: GameRound,
  seat: Seat,
): AIPlayerObservation {
  const handCounts: Record<Seat, number> = {
    north: round.handSizeOf('north'),
    east: round.handSizeOf('east'),
    south: round.handSizeOf('south'),
    west: round.handSizeOf('west'),
  };
  const observation: AIPlayerObservation = {
    level: round.level,
    self: seat,
    partner: partnerOf(seat),
    hand: Object.freeze([...round.handOf(seat)]),
    handCounts: Object.freeze(handCounts),
    playedCards: Object.freeze(playedCardsFromEvents(round.events)),
    passHistory: Object.freeze(collectPassHistory(round.events)),
    lastPlay: round.lastValidMove,
    lastMoveBy: round.lastMoveBy,
    consecutivePasses: round.consecutivePasses,
  };
  return Object.freeze(observation);
}

/** 按难度分发决策（所有分支策略只接收 AIPlayerObservation） */
export function decideAI(
  observation: AIPlayerObservation,
  difficulty: AIDifficulty,
  expertOptions?: ExpertAIOptions,
): AIDecision {
  switch (difficulty) {
    case 'novice':
      return decideNoviceAI(observation);
    case 'medium':
      return decideMediumAI(observation);
    case 'expert':
      return decideExpertAI(observation, expertOptions);
  }
}

/**
 * 尝试把决策应用到牌局。非法决策（如不能在领出时 Pass）返回 false，
 * 由调用方执行兜底逻辑。
 */
export function tryApplyDecision(
  round: GameRound,
  seat: Seat,
  decision: AIDecision,
): boolean {
  if (decision.type === 'pass') {
    if (round.lastValidMove === null) return false;
    round.pass(seat);
    return true;
  }
  const options = decision.kind ? { kind: decision.kind } : undefined;
  const validation = round.validatePlay(seat, decision.cards, options);
  if (!validation.ok) return false;
  round.play(seat, decision.cards, options);
  return true;
}

/**
 * AI 玩家控制器：可以在运行时随时切换难度，并在后续出牌中立即生效。
 */
export class GuanDanAI {
  readonly seat: Seat;
  private difficulty: AIDifficulty;
  private readonly expertOptions?: ExpertAIOptions;

  constructor(seat: Seat, difficulty: AIDifficulty = 'medium', expertOptions?: ExpertAIOptions) {
    this.seat = seat;
    this.difficulty = difficulty;
    this.expertOptions = expertOptions;
  }

  getDifficulty(): AIDifficulty {
    return this.difficulty;
  }

  setDifficulty(difficulty: AIDifficulty): void {
    this.difficulty = difficulty;
  }

  /** 观察当前牌局（只读观测） */
  observe(round: GameRound): AIPlayerObservation {
    return buildAIPlayerObservation(round, this.seat);
  }

  /** 只做决策，不修改牌局（便于测试与搜索） */
  decide(round: GameRound): AIDecision {
    const observation = this.observe(round);
    return decideAI(observation, this.difficulty, this.expertOptions);
  }

  /** 执行一次自己的回合；任何异常或非法决策都会回退到基础合法决策 */
  takeTurn(round: GameRound): AIDecision {
    if (round.currentTurn !== this.seat) {
      throw new Error(`AI 行动异常：当前轮到 ${round.currentTurn}，不是 ${this.seat}`);
    }
    const observation = this.observe(round);
    let decision = decideAI(observation, this.difficulty, this.expertOptions);
    if (tryApplyDecision(round, this.seat, decision)) return decision;

    // 兜底 1：基础贪心决策（一定合法）
    const fallback = decideNoviceAI(observation);
    if (tryApplyDecision(round, this.seat, fallback)) {
      decision = fallback;
      return decision;
    }
    // 兜底 2：有桌面牌则 Pass；领出时打最小单张
    if (round.lastValidMove !== null) {
      round.pass(this.seat);
      decision = { type: 'pass' };
      return decision;
    }
    const smallest = [...observation.hand].sort(
      (a, b) =>
        effectiveRankValue(a.rank, observation.level) -
        effectiveRankValue(b.rank, observation.level),
    )[0];
    if (smallest) {
      round.play(this.seat, [smallest]);
      return { type: 'play', cards: [smallest], kind: 'single' };
    }
    return { type: 'pass' };
  }
}
