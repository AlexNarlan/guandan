/// <reference types="node" />
/**
 * rlcard-guandan-main 跨引擎桥：从 stdin 读取 JSON 行（rlcard 状态），
 * 用我们的 TS/WASM DanZero / DanZeroSearch 智能体决策，向 stdout 返回 action 下标。
 *
 * 协议：
 *   {"cmd":"reset"}                         → {"ok":true}
 *   {"cmd":"decide","state":{...筛选后的 rlcard state...}} → {"idx": <state.actions 下标>}
 *   {"cmd":"quit"}                          → 退出
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { evaluateAll } from '../../src/core/CardEvaluator';
import { BOMB_TIER } from '../../src/core/types';
import type { Card, Level, Suit } from '../../src/core/types';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { comboFromHand } from '../../src/core/ai_v2/adapter';
import type { Agent, Combo, Observation, PlayRecord, Seat } from '../../src/core/ai_v2/types';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroSearchAgent } from '../../src/core/ai_danzero/DanZeroSearchAgent';
import type { DanZeroDepthTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { createMatchEquityTable } from '../../src/core/ai_danzero/MatchEquity';

const argv = process.argv.slice(2);
function arg(name: string, fallback = ''): string {
  const i = argv.indexOf(name);
  return i >= 0 && i + 1 < argv.length ? argv[i + 1] : fallback;
}
const mode = arg('--mode', 'search');
const tier = arg('--tier', 'balanced') as DanZeroDepthTier;
const useEquity = arg('--equity', '0') === '1';
const isHeuristicMode = mode === 'hard' || mode === 'heuristic';
const weightsPath = resolve(process.cwd(), arg('--weights', 'public/models/danzero_weights.bin'));
const kernelPath = resolve(
  process.cwd(),
  arg('--kernel', 'src/core/ai_danzero/wasm/danzero_kernel.wasm'),
);

let model: DanZeroModel | null = null;
if (!isHeuristicMode) {
  const weights = readFileSync(weightsPath);
  try {
    const kernel = DanZeroWasmKernel.instantiate(readFileSync(kernelPath), weights);
    model = new DanZeroModel(weights, { backend: 'wasm', wasmKernel: kernel });
  } catch {
    model = new DanZeroModel(weights);
  }
}
const equityTable = useEquity ? createMatchEquityTable() : null;
const hardConfig: AIConfig | null = isHeuristicMode
  ? (configForDifficulty(
      'hard',
      loadAIConfig(
        readFileSync(resolve(process.cwd(), 'src/core/ai_v2/tunedParams.json'), 'utf8'),
      ) as AIConfig,
    ) as AIConfig)
  : null;

function newAgent(): Agent {
  if (hardConfig !== null) {
    return new HeuristicAgent({ config: hardConfig, name: 'bridge-hard-expert' });
  }
  if (mode === 'danzero') {
    return new DanZeroAgent({ model: model as DanZeroModel, useMinusOneForPassOnly: true, name: 'bridge-danzero' });
  }
  return new DanZeroSearchAgent({
    model: model as DanZeroModel,
    tier,
    triggerMode: 'tactical',
    useMinusOneForPassOnly: true,
    forceQuick: mode === 'quick',
    matchEquityTable: equityTable,
    name: `bridge-${mode}`,
  });
}
let agent: Agent = newAgent();

const SUIT_MAP: Record<string, Suit> = { H: 'hearts', S: 'spades', C: 'clubs', D: 'diamonds' };
const RL_RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A', 'BJ', 'RJ'];
const KIND_BY_RL: Record<string, readonly string[]> = {
  Single: ['single'],
  Pair: ['pair'],
  Trips: ['triple'],
  ThreeWithTwo: ['fullHouse'],
  ThreePair: ['consecutivePairs'],
  TwoTrips: ['steelPlate'],
  Straight: ['straight'],
  StraightFlush: ['straightFlush'],
  Bomb: ['bomb', 'jokerBomb'],
  jokerBomb: ['jokerBomb', 'bomb'],
};

function levelFromIndex(index: number): Level {
  const r = RL_RANKS[index] ?? 'A';
  if (r === 'T') return '10';
  if (r === 'BJ' || r === 'RJ') return 'A';
  return r as Level;
}

function rlCardInfo(s: string): { suit: Suit | null; rank: Card['rank']; key: string } {
  if (s === 'SB') return { suit: null, rank: 'smallJoker', key: 'smallJoker' };
  if (s === 'HR') return { suit: null, rank: 'bigJoker', key: 'bigJoker' };
  const suit = SUIT_MAP[s[0]];
  if (!suit) throw new Error(`rlcardBridge: 未知花色卡 ${s}`);
  const r = s[1];
  if (!r) throw new Error(`rlcardBridge: 非法卡串 ${s}`);
  const rank = (r === 'T' ? '10' : r) as Card['rank'];
  return { suit, rank, key: `${suit}|${rank}` };
}

function rlCard(s: string, id: string): Card {
  const info = rlCardInfo(s);
  return { id, suit: info.suit, rank: info.rank };
}

/** 按 createDeck 的 id 口径（suit-rank-copy / joker-copy）分配两副牌实例，供 Belief 精确扣除 unseen */
function nextDeckCard(s: string, counters: Map<string, number>): Card {
  const info = rlCardInfo(s);
  const copy = counters.get(info.key) ?? 0;
  if (copy > 1) throw new Error(`rlcardBridge: 同一张牌超过两副：${s}`);
  counters.set(info.key, copy + 1);
  const id =
    info.suit === null ? `${info.rank}-${copy}` : `${info.suit}-${info.rank}-${copy}`;
  return { id, suit: info.suit, rank: info.rank };
}

function cardKey(card: Card): string {
  if (card.rank === 'smallJoker') return 'SB';
  if (card.rank === 'bigJoker') return 'HR';
  const suit = card.suit ? Object.keys(SUIT_MAP).find((k) => SUIT_MAP[k] === card.suit) ?? '?' : '?';
  const rank = card.rank === '10' ? 'T' : card.rank;
  return `${suit}${rank}`;
}

function comboOf(cards: readonly Card[], level: Level, rlType: string): Combo {
  const kinds = KIND_BY_RL[rlType] ?? [];
  const hands = evaluateAll(cards, level);
  const hand = hands.find((h) => kinds.includes(h.kind)) ?? hands[0];
  if (hand) return comboFromHand(hand, level);
  // 规则差异兜底：rlcard-guandan 支持 9/10 张炸弹（8 张自然牌 + 2 张逢人配），
  // 我们引擎 MAX_BOMB_SIZE=8；历史/桌面出现时用“天王炸级不可压”占位，避免桥接崩溃
  // （encoder 只看牌张槽位；实际出牌仍受 rlcard 合法动作列表约束）。
  if (rlType === 'Bomb' || rlType === 'jokerBomb') {
    return comboFromHand(
      {
        kind: 'jokerBomb',
        cards: [...cards],
        length: cards.length,
        mainRank: 'bigJoker',
        value: 17,
        bombTier: BOMB_TIER.JOKER,
        wildAssignments: [],
      },
      level,
    );
  }
  throw new Error(`rlcardBridge: 无法识别动作 ${rlType} [${cards.map(cardKey).join(',')}]`);
}

function allocateFromHand(hand: readonly Card[], cardStrs: readonly string[]): Card[] {
  const pool = new Map<string, Card[]>();
  for (const c of hand) {
    const k = cardKey(c);
    const arr = pool.get(k) ?? [];
    arr.push(c);
    pool.set(k, arr);
  }
  const out: Card[] = [];
  for (const s of cardStrs) {
    const arr = pool.get(s);
    if (!arr || arr.length === 0) {
      throw new Error(`rlcardBridge: 手牌缺少 ${s}（手牌=${hand.map(cardKey).join(',')}）`);
    }
    out.push(arr.shift() as Card);
  }
  return out;
}

interface RawAction {
  readonly 0: string;
  readonly 2?: readonly string[];
}

function buildObservation(state: Record<string, unknown>): {
  obs: Observation;
  combos: Combo[];
  rawIndexes: number[];
  passIndex: number;
} {
  const pid = Number(state.player_id ?? state.self ?? 0);
  const rankList = (state.rank_list as number[] | undefined) ?? [0, 0];
  const playTeam = Number(state.play_team ?? 0);
  const level = levelFromIndex(Number(rankList[playTeam] ?? 0));
  const currentHand = (state.current_hand as string[] | undefined) ?? [];
  const idCounters = new Map<string, number>();
  const hand = currentHand.map((s) => nextDeckCard(s, idCounters));
  const teamLevels = {
    northSouth: levelFromIndex(Number(rankList[0] ?? 0)),
    eastWest: levelFromIndex(Number(rankList[1] ?? 0)),
    selfTeam: (pid % 2 === 0 ? 'northSouth' : 'eastWest') as 'northSouth' | 'eastWest',
  };

  const trace = (state.trace as Array<[number, unknown]> | undefined) ?? [];
  const remaining: Record<number, number> = { 0: 27, 1: 27, 2: 27, 3: 27 };
  const playHistory: PlayRecord[] = [];
  for (let idx = 0; idx < trace.length; idx += 1) {
    const entry = trace[idx];
    const abs = Number(entry[0]);
    const action = entry[1] as unknown[];
    const rel = (((abs - pid) % 4) + 4) % 4;
    if (action[0] === 'PASS') {
      playHistory.push({ seat: rel as Seat, combo: null, remaining: remaining[abs], leading: false });
      continue;
    }
    const strs = (action[2] as string[]) ?? [];
    const cards = strs.map((s) => nextDeckCard(s, idCounters));
    const combo = comboOf(cards, level, String(action[0]));
    remaining[abs] -= cards.length;
    playHistory.push({ seat: rel as Seat, combo, remaining: remaining[abs], leading: false });
  }

  const handCounts = { 0: 0, 1: 0, 2: 0, 3: 0 } as Record<Seat, number>;
  const numLeft = (state.num_cards_left as number[] | undefined) ?? [27, 27, 27, 27];
  for (let rel = 0; rel < 4; rel += 1) {
    const abs = (pid + rel) % 4;
    handCounts[rel as Seat] = Number(numLeft[abs] ?? 0);
  }

  const finishedRaw = (state.finished_players as number[] | undefined) ?? [];
  const finishedOrder = finishedRaw.map((abs) => ((((abs - pid) % 4) + 4) % 4) as Seat);

  const actions = (state.actions as Array<unknown[] | undefined> | undefined) ?? [];
  const canPassByActions = actions.some((a) => Array.isArray(a) && a[0] === 'PASS');

  let lastPlay: Combo | null = null;
  let lastPlaySeat: Seat | null = null;
  const greaterPos = Number(state.greaterPos ?? -1);
  const greaterAction = state.greaterAction as unknown[] | undefined;
  // rlcard 在“领出/接风后的新一墩”不会把 PASS 放进 actions，但 greaterPos/greaterAction
  // 可能仍残留上一手（如接风时 greater_player 被置空但 public 未刷新）→ 以 actions 是否含 PASS 判定桌面。
  if (
    canPassByActions &&
    greaterPos >= 0 &&
    greaterPos !== pid &&
    Array.isArray(greaterAction) &&
    greaterAction.length >= 3 &&
    greaterAction[0] !== 'PASS'
  ) {
    const strs = (greaterAction[2] as string[]) ?? [];
    const cards = strs.map((s, k) => rlCard(s, `lp-${k}`));
    lastPlay = comboOf(cards, level, String(greaterAction[0]));
    lastPlaySeat = ((((greaterPos - pid) % 4) + 4) % 4) as Seat;
  }

  const obs: Observation = {
    hand,
    handCounts,
    playHistory,
    lastPlay,
    lastPlaySeat,
    finishedOrder,
    level,
    teamLevels,
    tribute: null,
  };

  const combos: Combo[] = [];
  const rawIndexes: number[] = [];
  let passIndex = -1;
  for (let idx = 0; idx < actions.length; idx += 1) {
    const action = actions[idx];
    if (!action || action.length < 3) continue;
    if (action[0] === 'PASS') {
      if (passIndex < 0) passIndex = idx;
      continue;
    }
    const strs = (action[2] as string[]) ?? [];
    const cards = allocateFromHand(hand, strs);
    const combo = comboOf(cards, level, String(action[0]));
    combos.push(combo);
    rawIndexes.push(idx);
  }
  return { obs, combos, rawIndexes, passIndex };
}

function comboSignature(combo: Combo): string {
  return `${combo.type}|${combo.cards.map(cardKey).sort().join(',')}`;
}

const fallbackStats = { cardMatch: 0, pass: 0, first: 0 };
let fallbackDetailLogged = 0;

function handleDecide(state: Record<string, unknown>): { idx: number } {
  const { obs, combos, rawIndexes, passIndex } = buildObservation(state);
  const canPass = passIndex >= 0;
  if (combos.length === 0) {
    if (!canPass) throw new Error('rlcardBridge: 无合法动作且不允许 PASS');
    return { idx: passIndex };
  }
  const chosen = agent.chooseAction(obs, combos, canPass);
  if (chosen === 'pass') {
    if (!canPass) throw new Error('rlcardBridge: 智能体返回 PASS 但不允许 PASS');
    return { idx: passIndex };
  }
  let pos = combos.findIndex((c) => c === chosen);
  if (pos < 0) {
    const sig = comboSignature(chosen as Combo);
    pos = combos.findIndex((c) => comboSignature(c) === sig);
  }
  if (pos < 0) {
    // 规则差异兜底（v2 启发式困难档的残局搜索会按自身引擎重算合法动作）：
    // 1) 同牌面、类型判定不同 → 映射到 rlcard 合法动作；
    // 2) 仍找不到 → 可 pass 则 pass，否则取首个合法动作；并记录统计供报告披露。
    const chosenCards = chosen as Combo;
    const cardSet = chosenCards.cards
      .map((card) => `${card.suit}|${card.rank}`)
      .sort()
      .join(',');
    pos = combos.findIndex(
      (c) =>
        c.cards
          .map((card) => `${card.suit}|${card.rank}`)
          .sort()
          .join(',') === cardSet,
    );
    if (fallbackDetailLogged < 5) {
      fallbackDetailLogged += 1;
      console.error(
        `[bridge-fallback-detail] chosen=${comboSignature(chosenCards)} hand=${obs.hand
          .map((card) => `${card.suit}-${card.rank}`)
          .join(',')} legal=${combos.map(comboSignature).join(';')}`,
      );
    }
    if (pos >= 0) {
      fallbackStats.cardMatch += 1;
      return { idx: rawIndexes[pos] };
    }
    if (canPass) {
      fallbackStats.pass += 1;
      return { idx: passIndex };
    }
    fallbackStats.first += 1;
    return { idx: rawIndexes[0] };
  }
  return { idx: rawIndexes[pos] };
}

let buffer = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk: string) => {
  buffer += chunk;
  let newline = buffer.indexOf('\n');
  while (newline >= 0) {
    const line = buffer.slice(0, newline).trim();
    buffer = buffer.slice(newline + 1);
    newline = buffer.indexOf('\n');
    if (line === '') continue;
    try {
      const req = JSON.parse(line) as { cmd?: string; state?: Record<string, unknown> };
      if (req.cmd === 'reset') {
        if (fallbackStats.cardMatch + fallbackStats.pass + fallbackStats.first > 0) {
          console.error(
            `[bridge-fallback] cardMatch=${fallbackStats.cardMatch} pass=${fallbackStats.pass} first=${fallbackStats.first}`,
          );
          fallbackStats.cardMatch = 0;
          fallbackStats.pass = 0;
          fallbackStats.first = 0;
        }
        agent = newAgent();
        process.stdout.write(JSON.stringify({ ok: true }) + '\n');
      } else if (req.cmd === 'decide') {
        const res = handleDecide((req.state ?? {}) as Record<string, unknown>);
        process.stdout.write(JSON.stringify(res) + '\n');
      } else if (req.cmd === 'quit') {
        process.stdout.write(JSON.stringify({ ok: true }) + '\n');
        process.exit(0);
      } else {
        process.stdout.write(JSON.stringify({ error: `未知命令 ${String(req.cmd)}` }) + '\n');
      }
    } catch (error) {
      const msg = error instanceof Error ? error.stack ?? error.message : String(error);
      process.stdout.write(JSON.stringify({ error: msg }) + '\n');
    }
  }
});
