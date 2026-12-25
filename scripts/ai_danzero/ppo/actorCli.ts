/// <reference types="node" />
/** actor CLI：由 Python 训练协调器/测试通过 node 执行（rolldown 打包为单文件 mjs）。 */
import { runActorBatch } from './actorCore';
import type { HeadBackend } from './headWasm';

const argv = process.argv.slice(2);
function argValue(name: string, fallback = ''): string {
  const idx = argv.indexOf(name);
  return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : fallback;
}
const headBackendRaw = argValue('--head-backend', '');
if (headBackendRaw !== '' && headBackendRaw !== 'auto' && headBackendRaw !== 'wasm' && headBackendRaw !== 'js') {
  throw new Error(`actorCli: 非法 --head-backend=${headBackendRaw}（可选 auto|wasm|js）`);
}
const headKernelRaw = argValue('--head-kernel', '');
const head = argValue('--head', '');
const out = argValue('--out');
if (out === '') throw new Error('actorCli: 缺少 --out');
runActorBatch({
  seed: Number(argValue('--seed', '1')),
  episodes: Number(argValue('--episodes', '10')),
  episodeOffset: Number(argValue('--episode-offset', '0')),
  outPath: out,
  summaryPath: argValue('--summary', '') || undefined,
  headPath: head === '' ? null : head,
  descriptorsPath: argValue('--descriptors', 'scripts/ai_danzero/out/episodeDescriptors.json'),
  weightsPath: argValue('--weights', '') || undefined,
  kernelPath: argValue('--kernel', '') || undefined,
  useWasm: !argv.includes('--no-wasm'),
  headBackend: (headBackendRaw === '' ? undefined : headBackendRaw) as HeadBackend | undefined,
  headKernelPath: headKernelRaw === '' ? undefined : headKernelRaw,
});