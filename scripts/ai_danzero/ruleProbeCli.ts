/// <reference types="node" />
/**
 * 规则探针：从 stdin 读取 JSON 行，输出我方引擎的合法动作 / 可还贡牌 / 牌型判定，
 * 用于跨引擎规则对齐审计（rule_parity.py）。
 *
 * 命令：
 *   {"cmd":"legal","hand":["S3",...],"level":"5","lastPlay":null | {"cards":[...],"type":"pair"}}
 *   {"cmd":"returnable","hand":[...],"level":"5"}
 *   {"cmd":"evaluate","cards":[...],"level":"5"}
 *
 * 牌面记法：花色 S/H/C/D + 点数 2..9/T/J/Q/K/A；小王 JS，大王 JB。
 */
import { evaluateAll } from '../../src/core/CardEvaluator';
import { returnableCards } from '../../src/core/TributeManager';
import { legalCombos, comboFromHand, beats } from '../../src/core/ai_v2/adapter';
import { selectTributeCard } from '../../src/core/GameRound';
import type { Combo, ComboType } from '../../src/core/ai_v2/types';
import type { Card, Level, Suit } from '../../src/core/types';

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

function parseCard(text: string): Card {
  if (text === 'JS') return { id: 'JS', suit: null, rank: 'smallJoker' };
  if (text === 'JB') return { id: 'JB', suit: null, rank: 'bigJoker' };
  const suit = SUIT_BY_CHAR[text[0] ?? ''];
  if (!suit) throw new Error(`ruleProbe: 非法牌面 ${text}`);
  const raw = text.slice(1);
  const rank = (raw === 'T' ? '10' : raw) as Card['rank'];
  return { id: text, suit, rank };
}

function parseHand(texts: readonly string[]): Card[] {
  const counters = new Map<string, number>();
  return texts.map((text) => {
    const base = parseCard(text);
    const copy = counters.get(text) ?? 0;
    counters.set(text, copy + 1);
    const id =
      base.suit === null
        ? `${base.rank}-${copy}`
        : `${base.suit}-${base.rank}-${copy}`;
    return { ...base, id };
  });
}

function cardText(card: Card): string {
  if (card.rank === 'smallJoker') return 'JS';
  if (card.rank === 'bigJoker') return 'JB';
  const suit = card.suit ? CHAR_BY_SUIT[card.suit] : '?';
  const rank = card.rank === '10' ? 'T' : card.rank;
  return `${suit}${rank}`;
}

function sortCards(cards: readonly Card[]): string[] {
  return cards.map(cardText).sort();
}

function levelFromText(text: string): Level {
  return (text === 'T' ? '10' : text) as Level;
}

function comboTypeFromText(text: string): ComboType {
  const allowed: readonly ComboType[] = [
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
  if (!allowed.includes(text as ComboType)) {
    throw new Error(`ruleProbe: 未知牌型 ${text}`);
  }
  return text as ComboType;
}

function comboOf(cards: readonly Card[], level: Level, typeText?: string): Combo {
  const hands = evaluateAll(cards, level, { keepNonBomb: true });
  if (hands.length === 0) throw new Error(`ruleProbe: 无法识别牌型 ${sortCards(cards).join(',')}`);
  const kind = typeText ? comboTypeFromText(typeText) : undefined;
  const hand = (kind ? hands.find((h) => h.kind === kind) : undefined) ?? hands[0];
  return comboFromHand(hand, level);
}

function handle(request: Record<string, unknown>): Record<string, unknown> {
  const cmd = String(request.cmd ?? 'legal');
  const level = levelFromText(String(request.level ?? '2'));
  const hand = parseHand((request.hand as string[] | undefined) ?? []);
  if (cmd === 'returnable') {
    return { ok: true, cards: sortCards(returnableCards(hand, level)) };
  }
  if (cmd === 'tribute') {
    const card = selectTributeCard(hand, level);
    return { ok: true, cards: card ? sortCards([card]) : [] };
  }
  if (cmd === 'beats') {
    const candRaw = request.candidate as { cards?: string[]; type?: string } | undefined;
    const prevRaw = request.previous as { cards?: string[]; type?: string } | undefined;
    if (!candRaw || !prevRaw) throw new Error('ruleProbe: beats 缺少 candidate/previous');
    const candidate = comboOf(parseHand(candRaw.cards ?? []), level, candRaw.type);
    const previous = comboOf(parseHand(prevRaw.cards ?? []), level, prevRaw.type);
    return { ok: true, beats: beats(candidate, previous) };
  }
  if (cmd === 'evaluate') {
    const cards = parseHand((request.cards as string[] | undefined) ?? []);
    const hands = evaluateAll(cards, level, { keepNonBomb: request.compat === true });
    return {
      ok: true,
      hands: hands.map((h) => ({
        type: h.kind,
        bombTier: h.bombTier,
        value: h.value,
        cards: sortCards(h.cards),
      })),
    };
  }
  if (cmd !== 'legal') throw new Error(`ruleProbe: 未知命令 ${cmd}`);
  const lastRaw = request.lastPlay as { cards?: string[]; type?: string } | null | undefined;
  const lastPlay = lastRaw ? comboOf(parseHand(lastRaw.cards ?? []), level, lastRaw.type) : null;
  const result = legalCombos(hand, level, lastPlay);
  return {
    ok: true,
    canPass: result.canPass,
    legal: result.combos.map((combo) => ({
      type: combo.type,
      cards: sortCards(combo.cards),
    })),
  };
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
      const req = JSON.parse(line) as Record<string, unknown>;
      if (req.cmd === 'quit') {
        process.stdout.write(JSON.stringify({ ok: true }) + '\n');
        process.exit(0);
      }
      process.stdout.write(JSON.stringify(handle(req)) + '\n');
    } catch (error) {
      const msg = error instanceof Error ? error.stack ?? error.message : String(error);
      process.stdout.write(JSON.stringify({ ok: false, error: msg }) + '\n');
    }
  }
});
