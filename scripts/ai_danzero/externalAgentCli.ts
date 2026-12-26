/// <reference types="node" />
/**
 * 通用对外比赛接口（gd-agent-v1）：语言无关的 JSONL stdin/stdout 协议。
 *
 * 与具体平台解耦：任何外部对局平台只要按下方 canonical state 发送决策请求即可驱动我方 AI；
 * rlcard 只是其中一个适配器（见 external_agent.py / arena.py）。
 *
 * 启动：
 *   node scripts/ai_danzero/out/externalAgent.mjs --agent hard|danzero|search|quick \
 *        [--tier balanced|speed|deep] [--equity] [--weights ...] [--kernel ...] \
 *        [--rollout-total N] [--fatal-threshold N]
 *   --rollout-total / --fatal-threshold 为实验用运行时覆盖（不改引擎默认值）。
 *
 * 命令（每行一个 JSON 请求，响应也是一行 JSON）：
 *   {"cmd":"hello"} → {"ok":true,"protocol":"gd-agent-v1","agent":"<mode>"}
 *   {"cmd":"reset"} → {"ok":true}（重建智能体状态，用于新一局）
 *   {"cmd":"decide","state":{...}} → {"ok":true,"action":"pass" | {"cards":[...],"type":"pair"}}
 *   {"cmd":"tribute","request":{"hand":[...],"level":"5","options":[...]}} → {"ok":true,"card":"S3"}
 *   {"cmd":"return","request":{"hand":[...],"level":"5","options":[...]}} → {"ok":true,"card":"S3"}
 *   {"cmd":"quit"} → {"ok":true} 后退出
 *
 * canonical state（座位为环境绝对座号 0..3，按 0→1→2→3→0 轮转；0/2 一队、1/3 一队）：
 * {
 *   "seat": 0,                  // 观察者座号（0..3）
 *   "level": "5",               // 当前所打级牌（"2".."10"/"J".."A"，也接受 "T"）
 *   "teamLevels": ["5","2"],    // 可选：队伍 0 / 队伍 1 各自级牌
 *   "hand": ["S3","HT",...],    // 自己手牌
 *   "handCounts": [27,27,27,27],// 四家剩余张数（按绝对座号；-1 表示未知）
 *   "lastPlay": null | {"seat": 2, "cards": [...], "type": "fullHouse"}, // 桌面最大牌
 *   "canPass": true,            // 当前是否允许 PASS
 *   "legal": [{"cards":[...], "type":"single"}, ...] | null, // 可选；缺省由我方引擎生成
 *   "finished": [1,3],          // 可选：已出完座号（按名次）
 *   "playHistory": [{"seat":0,"cards":[...]|null,"remaining":26,"leading":false}, ...] // 可选
 * }
 *
 * 牌面记法：花色 S/H/C/D + 点数 2..9/T/J/Q/K/A；小王 JS（Small Joker），大王 JB（Big Joker）。
 * 动作类型（type）：single | pair | triple | fullHouse | straight | consecutivePairs |
 *   steelPlate | bomb | straightFlush | jokerBomb。
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { evaluateAll } from '../../src/core/CardEvaluator';
import { loadAIConfig } from '../../src/core/ai_v2/config';
import type { AIConfig } from '../../src/core/ai_v2/config';
import { configForDifficulty } from '../../src/core/ai_v2/difficulty';
import { HeuristicAgent } from '../../src/core/ai_v2/decision';
import { comboFromHand, legalCombos } from '../../src/core/ai_v2/adapter';
import type { Agent, Combo, ComboType, Observation, PlayRecord, Seat } from '../../src/core/ai_v2/types';
import type { Card, Level, Suit } from '../../src/core/types';
import { DanZeroModel } from '../../src/core/ai_danzero/DanZeroModel';
import { DanZeroWasmKernel } from '../../src/core/ai_danzero/wasm/kernel';
import { DanZeroAgent } from '../../src/core/ai_danzero/DanZeroAgent';
import { DanZeroSearchAgent } from '../../src/core/ai_danzero/DanZeroSearchAgent';
import { searchParametersForTier } from '../../src/core/ai_danzero/DanZeroSearchEngine';
import type {
  DanZeroDepthTier,
  DanZeroSearchParameters,
} from '../../src/core/ai_danzero/DanZeroSearchEngine';
import { createMatchEquityTable } from '../../src/core/ai_danzero/MatchEquity';

const argv = process.argv.slice(2);
function arg(name: string, fallback = ''): string {
  const i = argv.indexOf(name);
  return i >= 0 && i + 1 < argv.length ? argv[i + 1] : fallback;
}
const agentMode = arg('--agent', arg('--mode', 'quick'));
const tier = arg('--tier', 'balanced') as DanZeroDepthTier;
const useEquity = arg('--equity', '0') === '1' || argv.includes('--equity');
const weightsPath = resolve(process.cwd(), arg('--weights', 'public/models/danzero_weights.bin'));
const kernelPath = resolve(
  process.cwd(),
  arg('--kernel', 'src/core/ai_danzero/wasm/danzero_kernel.wasm'),
);
const tunedPath = resolve(process.cwd(), arg('--tuned-params', 'src/core/ai_v2/tunedParams.json'));
const isHeuristic = agentMode === 'hard' || agentMode === 'heuristic';

/** 运行时搜索参数覆盖（仅用于实验；未传时完全使用 searchParametersForTier 默认值） */
function intArg(name: string): number | null {
  const raw = arg(name, '');
  if (raw === '') return null;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`externalAgent: ${name} 需要非负整数，实际为 ${raw}`);
  }
  return value;
}
const rolloutTotalOverride = intArg('--rollout-total');
const fatalThresholdOverride = intArg('--fatal-threshold');
const searchParamOverrides: Partial<DanZeroSearchParameters> = {
  ...(rolloutTotalOverride !== null ? { rolloutTotalCards: rolloutTotalOverride } : {}),
  ...(fatalThresholdOverride !== null
    ? { endgameFatalThreshold: fatalThresholdOverride }
    : {}),
};
const searchParams: DanZeroSearchParameters | null =
  Object.keys(searchParamOverrides).length > 0
    ? { ...searchParametersForTier(tier), ...searchParamOverrides }
    : agentMode === 'search' || agentMode === 'quick'
      ? searchParametersForTier(tier)
      : null;

let model: DanZeroModel | null = null;
if (!isHeuristic) {
  const weights = readFileSync(weightsPath);
  try {
    const kernel = DanZeroWasmKernel.instantiate(readFileSync(kernelPath), weights);
    model = new DanZeroModel(weights, { backend: 'wasm', wasmKernel: kernel });
  } catch {
    model = new DanZeroModel(weights);
  }
}
const equityTable = useEquity ? createMatchEquityTable() : null;
const hardConfig: AIConfig | null = isHeuristic
  ? (configForDifficulty(
      'hard',
      loadAIConfig(readFileSync(tunedPath, 'utf8')) as AIConfig,
    ) as AIConfig)
  : null;

function createAgent(): Agent {
  if (hardConfig !== null) return new HeuristicAgent({ config: hardConfig, name: 'external-hard' });
  if (agentMode === 'danzero') {
    return new DanZeroAgent({
      model: model as DanZeroModel,
      useMinusOneForPassOnly: true,
      name: 'external-danzero',
    });
  }
  return new DanZeroSearchAgent({
    model: model as DanZeroModel,
    tier,
    triggerMode: 'tactical',
    useMinusOneForPassOnly: true,
    forceQuick: agentMode === 'quick',
    matchEquityTable: equityTable,
    ...(searchParams !== null ? { params: searchParams } : {}),
    name: `external-${agentMode}`,
  });
}
let agent: Agent = createAgent();

function parseCardText(text: string): { suit: Suit | null; rank: Card['rank'] } {
  if (text === 'JS') return { suit: null, rank: 'smallJoker' };
  if (text === 'JB') return { suit: null, rank: 'bigJoker' };
  const suit = SUIT_BY_CHAR[text[0] ?? ''];
  if (!suit) throw new Error(`externalAgent: 非法牌面 ${text}`);
  const raw = text.slice(1);
  const rank = (raw === 'T' ? '10' : raw) as Card['rank'];
  return { suit, rank };
}

function cardText(card: Card): string {
  if (card.rank === 'smallJoker') return 'JS';
  if (card.rank === 'bigJoker') return 'JB';
  const suit = card.suit ? CHAR_BY_SUIT[card.suit] : '?';
  return `${suit}${card.rank === '10' ? 'T' : card.rank}`;
}

/** 在一局内分配两副牌的 card id；手牌 / 历史共用计数，桌面牌用独立前缀避免重复实体。 */
class DeckAllocator {
  private readonly counters = new Map<string, number>();

  allocate(texts: readonly string[], prefix?: string): Card[] {
    return texts.map((text) => {
      const base = parseCardText(text);
      if (prefix) {
        const copy = this.counters.get(prefix) ?? 0;
        this.counters.set(prefix, copy + 1);
        return { id: `${prefix}-${copy}`, ...base };
      }
      const copy = this.counters.get(text) ?? 0;
      if (copy > 1) throw new Error(`externalAgent: 同一张牌超过两副 ${text}`);
      this.counters.set(text, copy + 1);
      const id =
        base.suit === null ? `${base.rank}-${copy}` : `${base.suit}-${base.rank}-${copy}`;
      return { id, ...base };
    });
  }
}

const SUIT_BY_CHAR: Record<string, Suit> = {
  S: 'spades',
  H: 'hearts',
  C: 'clubs',
  D: 'diamonds',
};
const CHAR_BY_SUIT: Record<Suit, string> = {
  spades: 'S',
  hearts: 'H',
  clubs: 'C',
  diamonds: 'D',
};
const COMBO_TYPES: readonly ComboType[] = [
  'single',
  'pair',
  'triple',
  'fullHouse',
  'straight',
  'consecutivePairs',
  'steelPlate',
  'bomb',
  'straightFlush',
  'jokerBomb',
];

function levelText(text: string): Level {
  const raw = text === 'T' ? '10' : text;
  if (['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A'].includes(raw)) {
    return raw as Level;
  }
  throw new Error(`externalAgent: 非法级牌 ${text}`);
}

function parseComboType(text: string | undefined): ComboType | undefined {
  if (!text) return undefined;
  if (!COMBO_TYPES.includes(text as ComboType)) {
    throw new Error(`externalAgent: 未知牌型 ${text}`);
  }
  return text as ComboType;
}

function comboOf(cards: readonly Card[], level: Level, typeText?: string): Combo {
  const kind = parseComboType(typeText);
  // 对端可能允许“888+两张逢人配”声明为三带二；保留非炸弹解释以精确映射对端动作。
  const hands = evaluateAll(cards, level, { keepNonBomb: true });
  const hand = (kind ? hands.find((h) => h.kind === kind) : undefined) ?? hands[0];
  if (!hand) {
    throw new Error(
      `externalAgent: 无法识别动作 ${typeText ?? '?'} level=${level} [${cards
        .map((c) => `${cardText(c)}(${c.id}:${c.suit}-${c.rank})`)
        .join(',')}]`,
    );
  }
  return comboFromHand(hand, level);
}

function allocateFromHand(hand: readonly Card[], texts: readonly string[]): Card[] {
  const pool = new Map<string, Card[]>();
  for (const card of hand) {
    const key = cardText(card);
    const list = pool.get(key) ?? [];
    list.push(card);
    pool.set(key, list);
  }
  const out: Card[] = [];
  for (const text of texts) {
    const list = pool.get(text);
    if (!list || list.length === 0) {
      throw new Error(`externalAgent: 手牌缺少 ${text}（手牌=${hand.map(cardText).join(',')}）`);
    }
    out.push(list.shift() as Card);
  }
  return out;
}

function sortTexts(cards: readonly Card[]): string[] {
  return cards.map(cardText).sort();
}


// ---------------------------------------------------------------------------
// canonical state → Observation
// ---------------------------------------------------------------------------

interface CanonicalLastPlay {
  readonly seat?: number;
  readonly cards?: readonly string[];
  readonly type?: string;
}
interface CanonicalLegalAction {
  readonly cards?: readonly string[];
  readonly type?: string;
}
interface CanonicalRecord {
  readonly seat?: number;
  readonly cards?: readonly string[] | null;
  readonly remaining?: number;
  readonly leading?: boolean;
}
interface CanonicalState {
  readonly seat?: number;
  readonly level?: string;
  readonly teamLevels?: readonly string[] | null;
  readonly hand?: readonly string[];
  readonly handCounts?: readonly number[];
  readonly lastPlay?: CanonicalLastPlay | null;
  readonly canPass?: boolean;
  readonly legal?: readonly CanonicalLegalAction[] | null;
  readonly finished?: readonly number[];
  readonly playHistory?: readonly CanonicalRecord[];
}

function relSeat(abs: number, self: number): Seat {
  return ((((abs - self) % 4) + 4) % 4) as Seat;
}

function buildDecision(state: CanonicalState): {
  obs: Observation;
  combos: Combo[];
  rawLegal: readonly CanonicalLegalAction[] | null;
  canPass: boolean;
} {
  const seatAbs = Number(state.seat ?? 0);
  const level = levelText(String(state.level ?? '2'));
  const alloc = new DeckAllocator();
  const hand = alloc.allocate(state.hand ?? []);
  const countsAbs = state.handCounts ?? [0, 0, 0, 0];
  const handCounts = { 0: 0, 1: 0, 2: 0, 3: 0 } as Record<Seat, number>;
  for (let rel = 0; rel < 4; rel += 1) {
    const abs = (seatAbs + rel) % 4;
    handCounts[rel as Seat] = Number(countsAbs[abs] ?? 0);
  }
  const teamLevelsRaw = state.teamLevels;
  const teamLevels =
    teamLevelsRaw && teamLevelsRaw.length >= 2
      ? {
          northSouth: levelText(String(teamLevelsRaw[0])),
          eastWest: levelText(String(teamLevelsRaw[1])),
          selfTeam: (seatAbs % 2 === 0 ? 'northSouth' : 'eastWest') as
            | 'northSouth'
            | 'eastWest',
        }
      : null;

  const historyRecords = state.playHistory ?? [];
  const playHistory: PlayRecord[] = historyRecords.map((record) => {
    const abs = Number(record.seat ?? 0);
    const rel = relSeat(abs, seatAbs);
    const cardsRaw = record.cards;
    if (!cardsRaw || cardsRaw.length === 0) {
      return {
        seat: rel,
        combo: null,
        remaining: Number(record.remaining ?? 0),
        leading: record.leading === true,
      };
    }
    const cards = alloc.allocate(cardsRaw);
    return {
      seat: rel,
      combo: comboOf(cards, level),
      remaining: Number(record.remaining ?? 0),
      leading: record.leading === true,
    };
  });

  let lastPlay: Combo | null = null;
  let lastPlaySeat: Seat | null = null;
  if (state.lastPlay && state.lastPlay.cards && state.lastPlay.cards.length > 0) {
    const cards = alloc.allocate(state.lastPlay.cards, 'last');
    lastPlay = comboOf(cards, level, state.lastPlay.type);
    lastPlaySeat = relSeat(Number(state.lastPlay.seat ?? seatAbs), seatAbs);
  }

  const finishedOrder = (state.finished ?? []).map((abs) =>
    relSeat(Number(abs), seatAbs),
  );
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

  const rawLegal = state.legal ?? null;
  const combos: Combo[] = [];
  if (rawLegal !== null) {
    for (const item of rawLegal) {
      const cards = allocateFromHand(hand, item.cards ?? []);
      combos.push(comboOf(cards, level, item.type));
    }
  } else {
    const computed = legalCombos(hand, level, lastPlay);
    combos.push(...computed.combos);
  }
  const canPass =
    state.canPass !== undefined
      ? state.canPass === true
      : rawLegal !== null
        ? false
        : lastPlay !== null;
  return { obs, combos, rawLegal, canPass };
}


function handleDecide(state: CanonicalState): Record<string, unknown> {
  const { obs, combos, rawLegal, canPass } = buildDecision(state);
  if (combos.length === 0) {
    if (!canPass) throw new Error('externalAgent: 无合法动作且不允许 PASS');
    return { ok: true, action: 'pass' };
  }
  const chosen = agent.chooseAction(obs, combos, canPass);
  if (chosen === 'pass') {
    if (!canPass) throw new Error('externalAgent: 智能体返回 PASS 但不允许 PASS');
    return { ok: true, action: 'pass' };
  }
  const combo = chosen as Combo;
  const pos = combos.indexOf(combo);
  if (rawLegal !== null && pos >= 0) {
    const original = rawLegal[pos];
    return {
      ok: true,
      action: {
        type: combo.type,
        cards: [...(original.cards ?? [])].sort(),
      },
    };
  }
  return { ok: true, action: { type: combo.type, cards: sortTexts(combo.cards) } };
}

function buildTributeObservation(hand: readonly Card[], level: Level): Observation {
  const count = hand.length;
  const handCounts = { 0: count, 1: 27, 2: 27, 3: 27 } as Record<Seat, number>;
  return {
    hand,
    handCounts,
    playHistory: [],
    lastPlay: null,
    lastPlaySeat: null,
    finishedOrder: [],
    level,
    teamLevels: { northSouth: level, eastWest: level, selfTeam: 'northSouth' },
    tribute: null,
  };
}

function handleTribute(
  request: Record<string, unknown>,
  kind: 'tribute' | 'return',
): Record<string, unknown> {
  const level = levelText(String(request.level ?? '2'));
  const alloc = new DeckAllocator();
  const hand = alloc.allocate((request.hand as string[] | undefined) ?? []);
  const optionTexts = ((request.options as string[] | undefined) ?? []).slice();
  if (optionTexts.length === 0) throw new Error('externalAgent: 选牌 options 为空');
  const options: Card[] = [];
  const used = new Set<string>();
  for (const text of optionTexts) {
    const sample = parseCardText(text);
    const card = hand.find((item) => {
      if (used.has(item.id)) return false;
      if (item.rank !== sample.rank) return false;
      return item.suit === sample.suit;
    });
    if (!card) throw new Error(`externalAgent: options 中存在手牌没有的牌 ${text}`);
    used.add(card.id);
    options.push(card);
  }
  const obs = buildTributeObservation(hand, level);
  // 用独立的临时智能体做进/还贡选择，避免把“选贡用的简化观测”写进主智能体（对局阶段）的记牌 Belief。
  const picker = createAgent();
  const picked =
    kind === 'tribute' ? picker.chooseTribute(obs, options) : picker.chooseReturn(obs, options);
  return { ok: true, card: cardText(picked) };
}

// ---------------------------------------------------------------------------
// JSONL 主循环
// ---------------------------------------------------------------------------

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
      const req = JSON.parse(line) as Record<string, unknown>;
      const cmd = String(req.cmd ?? '');
      if (cmd === 'hello') {
        process.stdout.write(
          JSON.stringify({
            ok: true,
            protocol: 'gd-agent-v1',
            agent: agentMode,
            ...(searchParams !== null
              ? {
                  searchParams: {
                    rolloutTotalCards: searchParams.rolloutTotalCards ?? null,
                    endgameFatalThreshold: searchParams.endgameFatalThreshold,
                  },
                }
              : {}),
          }) + '\n',
        );
      } else if (cmd === 'reset') {
        agent = createAgent();
        process.stdout.write(JSON.stringify({ ok: true }) + '\n');
      } else if (cmd === 'decide') {
        const res = handleDecide((req.state ?? req) as CanonicalState);
        process.stdout.write(JSON.stringify(res) + '\n');
      } else if (cmd === 'tribute' || cmd === 'return') {
        const res = handleTribute((req.request ?? req) as Record<string, unknown>, cmd);
        process.stdout.write(JSON.stringify(res) + '\n');
      } else if (cmd === 'quit') {
        process.stdout.write(JSON.stringify({ ok: true }) + '\n');
        process.exit(0);
      } else {
        process.stdout.write(
          JSON.stringify({ ok: false, error: `未知命令 ${cmd}` }) + '\n',
        );
      }
    } catch (error) {
      const msg = error instanceof Error ? error.stack ?? error.message : String(error);
      process.stdout.write(JSON.stringify({ ok: false, error: msg }) + '\n');
    }
  }
});

