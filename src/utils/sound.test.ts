import { describe, expect, it } from 'vitest';
import { isMuted, playSound, setMuted, toggleMuted } from './sound';

describe('零依赖 Web Audio 音效（node 环境安全降级）', () => {
  it('无浏览器环境时播放不抛错，静音状态可切换', () => {
    setMuted(false);
    expect(isMuted()).toBe(false);
    expect(() => {
      playSound('select');
      playSound('play');
      playSound('pass');
      playSound('bomb');
      playSound('win');
    }).not.toThrow();

    expect(toggleMuted()).toBe(true);
    expect(isMuted()).toBe(true);
    expect(() => playSound('bomb')).not.toThrow();
    expect(toggleMuted()).toBe(false);
    expect(isMuted()).toBe(false);
    setMuted(false);
  });
});
