/// <reference lib="webworker" />
// A helper worker of the pool (pool.ts): it shares the engine's memories and runs its slice of
// each step until told to stop.

import { helperLoop, type HelperInit } from './pool';

declare const self: DedicatedWorkerGlobalScope;

self.onmessage = (e: MessageEvent<HelperInit>) => {
  self.postMessage('ready');
  helperLoop(e.data);
};
