/// <reference types="node" />
import { runEvalCli } from './evalCore';

await runEvalCli(process.argv.slice(2));