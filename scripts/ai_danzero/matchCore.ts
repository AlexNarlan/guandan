/// <reference types="node" />
/**
 * Phase 7+ 整场（打过 A）对战核心：headless 整场循环（发牌 → 进贡/还贡 → 打一局 → 升级/过 A → 下一局）。
 *
 * - 规则全部复用引擎：`GameRound`（双队独立级数、passedA、teamLevelsAfter、nextLevel）、
 *   `TributeManager`（beginTribute / completeTribute，还贡用 ai_v2 启发式、双贡优先挑牌用 chooseSmartPriorityCard，与 App 一致）、
 *   `playRound`（ai_v2 harness）。
 * - 整场结束：某队在其自己的 A 局「搭档非末游」获胜（`RoundResult.passedA`）→ 该队赢下整场。
 * - 配对：每个 pairIndex 跑两场（seatMode=0：新大师=南北；seatMode=1：新大师=东西），
 *   两场使用同一副牌流（按 pairIndex/roundNumber 派生 seed）以抵消发牌差异。
 * - 权益化：config.equity=true 时，新大师的 `DanZeroSearchAgent` 挂 `MatchEquityTable`，
 *   rollout 改判层终局收益 = 「打完这局后的整场胜率」（取代 ±1/2/3 升级分）。
 * - 过程记录：config.recordGames=true 时返回逐局 record（手牌 / 进贡 / 每手出牌 / 结果），供离线查失误。
 */

import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroSearchAgent } from '../../src/core/ai_danzero/DanZeroSearchAgent';
import { createMatchEquityTable } from '../../src/core/ai_danzero/MatchEquity';
import type { MatchEquityTable } from '../../src/core/ai_danzero/MatchEquity';
import type {
  DanZeroDepthTier,
  DanZeroSearchParameters,
  DanZeroTriggerMode,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { observeTributeChoice, returnCardOptions } from '../../src/core/ai_v2/adapter';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { playRound } from '../../src/core/ai_v2/harness';
import type { Agent, Card, Combo, Seat } from '../../src/core/ai_v2/types';
import { engineSeatOf } from '../../src/core/ai_v2/seats';
import { chooseSmartPriorityCard } from '../../src/core/ai/HandDecomposer';
import { dealCards, mulberry32, teamOf } from '../../src/core/Deck';
import type { Seat as EngineSeat } from '../../src/core/Deck';
import { determineFirstLead } from '../../src/core/GameRound';
import type { RoundResult, TeamLevels } from '../../src/core/GameRound';
import { beginTribute, completeTribute } from '../../src/core/TributeManager';
import type { Level } from '../../src/core/types';
import type { DuelAssets } from './duelCore';

/** 一手出牌记录（seat 为引擎绝对座位名；分析时按 north/east/south/west 读） */
export interface RecordedEvent {
  readonly seat: EngineSeat;
  /** null = pass；否则为出牌摘要（type/key/size + 牌 id） */
  readonly action: null | {
    readonly type: string;
    readonly key: number;
    readonly size: number;
    readonly cards: readonly string[];
  };
  readonly remaining: number;
  readonly leading: boolean;
}

/** 单局（一个 round）过程记录 */
export interface RoundRecord {
  readonly pairIndex: number;
  /** 0: 新大师=南北队(northSouth)；1: 新大师=东西队(eastWest) */
  readonly seatMode: 0 | 1;
  readonly roundNumber: number;
  readonly level: Level;
  readonly teamLevelsBefore: TeamLevels;
  readonly firstLead: EngineSeat;
  /** 进贡/还贡完成后的四家手牌（牌 id；north/east/south/west） */
  readonly hands: Readonly<Record<EngineSeat, readonly string[]>>;
  readonly tribute: null | {
    readonly mode: string;
    readonly resisted: boolean;
    readonly exchanges: number;
  };
  readonly events: readonly RecordedEvent[];
  readonly result: {
    readonly winningTeam: string;
    readonly upgrade: number;
    readonly passedA: boolean;
    readonly first: EngineSeat;
    readonly second: EngineSeat;
    readonly third: EngineSeat | null;
    readonly fourth: EngineSeat | null;
    readonly isDoubleDown: boolean;
    readonly teamLevelsAfter: TeamLevels;
    readonly nextLevel: Level;
  };
  readonly newTeam: 'northSouth' | 'eastWest';
  readonly newWonRound: boolean;
}

/** 一整场（直到某队过 A）的结果 */
export interface WholeMatchOutcome {
  readonly pairIndex: number;
  readonly seatMode: 0 | 1;
  readonly newWon: boolean;
  readonly rounds: number;
  readonly newRoundWins: number;
  readonly oldRoundWins: number;
  readonly passedA: boolean;
  readonly records?: readonly RoundRecord[];
  readonly wallMs: number;
}

export interface WholeMatchConfig {
  /** 对数：每个 pairIndex 跑 seatMode 0/1 两场（总场数 = pairs × 2） */
  readonly pairs: number;
  readonly seedBase: number;
  /** 对手类型：'old' = 旧大师 DanZeroAgent；'expert' = 困难档 HeuristicAgent */
  readonly oldType: 'old' | 'expert';
  /** 新大师臂：'search' = DanZeroSearchAgent（可带权益表）；'forceQuick' = 旧大师 + H6/H7 */
  readonly newMasterMode: 'search' | 'forceQuick';
  readonly newMasterTier: DanZeroDepthTier;
  readonly newMasterTrigger: DanZeroTriggerMode;
  readonly newMasterParams?: DanZeroSearchParameters;
  readonly newMasterUseMinusOneForPassOnly: boolean;
  readonly oldUseMinusOneForPassOnly: boolean;
  /** 新大师 rollout 终局是否使用整场权益表（true = 权益化；false = ±升级分） */
  readonly equity: boolean;
  /** 按局面分配算力（opt-in）：true 时 rollout 窗口内按 swing(state)/swing(2:2) 缩放世界数/预算 */
  readonly adaptiveCompute: boolean;
  /** 是否收集逐局过程记录 */
  readonly recordGames: boolean;
  /** 安全上限：单场最多打多少局（默认 200） */
  readonly maxRounds: number;
}

/** 进程内共享的权益表（338 状态，构建一次即可） */
let sharedTable: MatchEquityTable | null = null;
export function sharedMatchEquityTable(): MatchEquityTable {
  if (sharedTable === null) sharedTable = createMatchEquityTable();
  return sharedTable;
}

/** 与 App 一致的 AI 进还贡策略（还贡=ai_v2 启发式；双贡优先挑牌=chooseSmartPriorityCard） */
function tributeStrategy(assets: DuelAssets): TributeChoiceStrategies {
  const heuristic = new HeuristicAgent({ config: assets.duelConfig, name: 'match-tribute-ai' });
  return {
    chooseReturnCard: (hand, level) => {
      const options = returnCardOptions(hand, level);
      if (options.length === 0) return null;
      return heuristic.chooseReturn(observeTributeChoice(hand, level, 'north'), options);
    },
    choosePriorityCard: (options, level, hand) => chooseSmartPriorityCard(options, level, hand),
  };
}

function eventsOf(
  playHistory: readonly { seat: Seat; combo: Combo | null; remaining: number; leading: boolean }[],
): RecordedEvent[] {
  return playHistory.map((record) => ({
    seat: engineSeatOf(record.seat, 'north'),
    action:
      record.combo === null
        ? null
        : {
            type: record.combo.type,
            key: record.combo.key,
            size: record.combo.size,
            cards: record.combo.cards.map((card) => card.id),
          },
    remaining: record.remaining,
    leading: record.leading,
  }));
}

function handsIds(hands: Readonly<Record<EngineSeat, readonly Card[]>>): Record<EngineSeat, readonly string[]> {
  return {
    north: hands.north.map((c) => c.id),
    east: hands.east.map((c) => c.id),
    south: hands.south.map((c) => c.id),
    west: hands.west.map((c) => c.id),
  };
}

/** 跑一整场（从双方级数 2:2 开始，直到某队过 A 或达到 maxRounds） */
export function runWholeMatch(
  pairIndex: number,
  seatMode: 0 | 1,
  config: WholeMatchConfig,
  assets: DuelAssets,
): WholeMatchOutcome {
  const startTime = Date.now();
  const newTeam: 'northSouth' | 'eastWest' = seatMode === 0 ? 'northSouth' : 'eastWest';
  const equityTable = config.equity ? sharedMatchEquityTable() : null;
  const strategy = tributeStrategy(assets);

  let teamLevels: TeamLevels = { northSouth: '2', eastWest: '2' };
  let activeLevel: Level = '2';
  let previousResult: RoundResult | null = null;
  let roundsPlayed = 0;
  let newRoundWins = 0;
  let oldRoundWins = 0;
  let passedA = false;
  let newWon = false;
  const records: RoundRecord[] | undefined = config.recordGames ? [] : undefined;

  const buildAgent = (relative: Seat): Agent => {
    const abs = engineSeatOf(relative, 'north');
    const seatTeam = teamOf(abs);
    if (seatTeam === newTeam) {
      if (config.newMasterMode === 'forceQuick') {
        return new DanZeroSearchAgent({
          model: assets.model,
          config: assets.duelConfig,
          tier: config.newMasterTier,
          triggerMode: config.newMasterTrigger,
          params: config.newMasterParams,
          useMinusOneForPassOnly: config.newMasterUseMinusOneForPassOnly,
          forceQuick: true,
          name: `new-${abs}`,
        });
      }
      return new DanZeroSearchAgent({
        model: assets.model,
        config: assets.duelConfig,
        tier: config.newMasterTier,
        triggerMode: config.newMasterTrigger,
        params: config.newMasterParams,
        useMinusOneForPassOnly: config.newMasterUseMinusOneForPassOnly,
        matchEquityTable: equityTable,
        adaptiveCompute: config.adaptiveCompute,
        name: `new-${abs}`,
      });
    }
    if (config.oldType === 'expert') {
      return new HeuristicAgent({ config: assets.duelConfig, name: `expert-${abs}` });
    }
    return new DanZeroAgent({
      model: assets.oldModel ?? assets.model,
      config: assets.duelConfig,
      useMinusOneForPassOnly: config.oldUseMinusOneForPassOnly,
      name: `old-${abs}`,
    });
  };

  for (let roundNumber = 1; roundNumber <= config.maxRounds; roundNumber += 1) {
    // 同一 pairIndex/roundNumber 的牌流在 seatMode 0/1 两场中一致（配对抵消发牌差异）
    const dealSeed = config.seedBase + pairIndex * 100003 + roundNumber * 131;
    const deal = dealCards(activeLevel, mulberry32(dealSeed));
    let hands: Readonly<Record<EngineSeat, readonly Card[]>> = deal.hands;
    let firstLead: EngineSeat = determineFirstLead({
      roundNumber,
      level: activeLevel,
      markedCardOwner: deal.markedCardOwner,
    });
    let tribute: RoundRecord['tribute'] = null;

    if (roundNumber > 1 && previousResult !== null) {
      const context = beginTribute({ previousResult, hands: deal.hands, level: activeLevel });
      const settlement: TributeSettlement = completeTribute(context, {}, strategy);
      hands = settlement.hands;
      firstLead = settlement.firstLead;
      tribute = {
        mode: settlement.mode,
        resisted: settlement.resisted,
        exchanges: settlement.exchanges.length,
      };
    }

    const agents: Record<Seat, Agent> = {
      0: buildAgent(0),
      1: buildAgent(1),
      2: buildAgent(2),
      3: buildAgent(3),
    };
    const out = playRound(
      { level: activeLevel, roundNumber, hands, firstLead, teamLevels },
      agents,
    );
    roundsPlayed += 1;
    const result = out.result;
    const newWonRound = result.winningTeam === newTeam;
    if (newWonRound) newRoundWins += 1;
    else oldRoundWins += 1;

    records?.push({
      pairIndex,
      seatMode,
      roundNumber,
      level: activeLevel,
      teamLevelsBefore: teamLevels,
      firstLead,
      hands: handsIds(hands),
      tribute,
      events: eventsOf(out.playHistory),
      result: {
        winningTeam: result.winningTeam,
        upgrade: result.upgrade,
        passedA: result.passedA,
        first: result.first,
        second: result.second,
        third: result.third,
        fourth: result.fourth,
        isDoubleDown: result.isDoubleDown,
        teamLevelsAfter: result.teamLevelsAfter,
        nextLevel: result.nextLevel,
      },
      newTeam,
      newWonRound,
    });

    if (result.passedA) {
      passedA = true;
      newWon = newWonRound;
      break;
    }
    teamLevels = result.teamLevelsAfter;
    activeLevel = result.nextLevel;
    previousResult = result;
  }

  return {
    pairIndex,
    seatMode,
    newWon,
    rounds: roundsPlayed,
    newRoundWins,
    oldRoundWins,
    passedA,
    ...(records !== undefined ? { records } : {}),
    wallMs: Date.now() - startTime,
  };
}
