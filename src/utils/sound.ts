/**
 * 零依赖拟真音效（纯浏览器原生 Web Audio API 实时合成，不加载任何外部音频文件）
 *
 * 音色设计：
 * - select：选牌轻点声（短促三角波下滑）
 * - play  ：出牌拍桌声（低通噪声 + 低频鼓点）
 * - pass  ：过牌声（柔和下滑音）
 * - bomb  ：炸弹低音震撼（噪声爆裂 + 低频下潜）
 * - win   ：胜利提示音（上行大三和弦琶音）
 *
 * 非浏览器环境（如 node 单测）下自动安全降级为静默 no-op。
 */

export type SoundKind = 'select' | 'play' | 'pass' | 'bomb' | 'win';

const STORAGE_KEY = 'guandan-sound-muted';

let muted = false;
let initialized = false;
let audioContext: AudioContext | null = null;

function hasWindow(): boolean {
  return typeof window !== 'undefined';
}

function loadMuted(): void {
  if (initialized) return;
  initialized = true;
  if (!hasWindow()) return;
  try {
    muted = window.localStorage.getItem(STORAGE_KEY) === '1';
  } catch {
    muted = false;
  }
}

export function isMuted(): boolean {
  loadMuted();
  return muted;
}

export function setMuted(next: boolean): void {
  loadMuted();
  muted = next;
  if (!hasWindow()) return;
  try {
    window.localStorage.setItem(STORAGE_KEY, next ? '1' : '0');
  } catch {
    // 隐私模式等场景下 localStorage 不可用，静默忽略
  }
}

/** 切换静音状态，返回切换后的“是否静音” */
export function toggleMuted(): boolean {
  const next = !isMuted();
  setMuted(next);
  if (!next) playSound('select');
  return next;
}

function getAudioContext(): AudioContext | null {
  if (!hasWindow()) return null;
  if (audioContext) return audioContext;
  const globalWindow = window as typeof window & { webkitAudioContext?: typeof AudioContext };
  const Ctor = globalWindow.AudioContext ?? globalWindow.webkitAudioContext;
  if (!Ctor) return null;
  try {
    audioContext = new Ctor();
  } catch {
    audioContext = null;
  }
  return audioContext;
}

interface ToneOptions {
  readonly frequency: number;
  readonly endFrequency?: number;
  readonly duration: number;
  readonly type?: OscillatorType;
  readonly gain?: number;
  readonly delay?: number;
}

function playTone(ctx: AudioContext, options: ToneOptions): void {
  const {
    frequency,
    endFrequency = frequency,
    duration,
    type = 'sine',
    gain = 0.08,
    delay = 0,
  } = options;
  const start = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const amp = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(Math.max(1, frequency), start);
  if (endFrequency !== frequency) {
    osc.frequency.exponentialRampToValueAtTime(Math.max(1, endFrequency), start + duration);
  }
  amp.gain.setValueAtTime(0.0001, start);
  amp.gain.exponentialRampToValueAtTime(gain, start + Math.min(0.02, duration / 3));
  amp.gain.exponentialRampToValueAtTime(0.0001, start + duration);
  osc.connect(amp);
  amp.connect(ctx.destination);
  osc.start(start);
  osc.stop(start + duration + 0.04);
}

interface NoiseOptions {
  readonly duration: number;
  readonly gain?: number;
  readonly filterFrequency?: number;
  readonly delay?: number;
}

/** 指数衰减白噪声（拍击 / 爆裂质感） */
function playNoise(ctx: AudioContext, options: NoiseOptions): void {
  const { duration, gain = 0.1, filterFrequency = 1200, delay = 0 } = options;
  const sampleCount = Math.max(1, Math.floor(ctx.sampleRate * duration));
  const buffer = ctx.createBuffer(1, sampleCount, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < sampleCount; i += 1) {
    const decay = Math.pow(1 - i / sampleCount, 2.4);
    data[i] = (Math.random() * 2 - 1) * decay;
  }
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  const filter = ctx.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.setValueAtTime(filterFrequency, ctx.currentTime + delay);
  const amp = ctx.createGain();
  amp.gain.setValueAtTime(gain, ctx.currentTime + delay);
  source.connect(filter);
  filter.connect(amp);
  amp.connect(ctx.destination);
  source.start(ctx.currentTime + delay);
}

/** 播放指定音效（静音或环境不支持时安全跳过） */
export function playSound(kind: SoundKind): void {
  if (isMuted()) return;
  const ctx = getAudioContext();
  if (!ctx) return;
  if (ctx.state === 'suspended') {
    void ctx.resume().catch(() => undefined);
  }
  switch (kind) {
    case 'select':
      playTone(ctx, { frequency: 920, endFrequency: 700, duration: 0.06, type: 'triangle', gain: 0.05 });
      break;
    case 'play':
      playNoise(ctx, { duration: 0.09, gain: 0.14, filterFrequency: 1800 });
      playTone(ctx, { frequency: 190, endFrequency: 110, duration: 0.11, type: 'sine', gain: 0.16 });
      break;
    case 'pass':
      playTone(ctx, { frequency: 420, endFrequency: 260, duration: 0.14, type: 'triangle', gain: 0.045 });
      break;
    case 'bomb':
      playNoise(ctx, { duration: 0.35, gain: 0.22, filterFrequency: 900 });
      playTone(ctx, { frequency: 110, endFrequency: 38, duration: 0.55, type: 'sawtooth', gain: 0.2 });
      playTone(ctx, { frequency: 70, endFrequency: 30, duration: 0.6, type: 'sine', gain: 0.22 });
      break;
    case 'win':
      playTone(ctx, { frequency: 523.25, duration: 0.16, type: 'triangle', gain: 0.07 });
      playTone(ctx, { frequency: 659.25, duration: 0.16, type: 'triangle', gain: 0.07, delay: 0.12 });
      playTone(ctx, { frequency: 783.99, duration: 0.16, type: 'triangle', gain: 0.07, delay: 0.24 });
      playTone(ctx, { frequency: 1046.5, duration: 0.32, type: 'triangle', gain: 0.08, delay: 0.36 });
      break;
  }
}
