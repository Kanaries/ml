'use client';

import { useEffect, useRef, useState } from 'react';
import type { DemoRequest, DemoResponse } from './demo.worker';
import { runEngine, type EngineName } from './engines';

type Settle = { resolve(output: unknown): void; reject(error: Error): void };

let worker: Worker | null = null;
// `next dev --turbo` adds fast-refresh calls to worker modules that fail there, so development runs on the main thread.
let workerFailed = process.env.NODE_ENV === 'development';
let nextRequestId = 0;
const waiting = new Map<number, Settle & { request: DemoRequest }>();

function getWorker() {
  if (worker || workerFailed || typeof Worker === 'undefined') return worker;
  try {
    worker = new Worker(new URL('./demo.worker.ts', import.meta.url), { type: 'module' });
  } catch {
    workerFailed = true;
    return null;
  }
  worker.onmessage = ({ data }: MessageEvent<DemoResponse>) => {
    const settle = waiting.get(data.requestId);
    waiting.delete(data.requestId);
    if (data.error === undefined) settle?.resolve(data.output);
    else settle?.reject(new Error(data.error));
  };
  // The worker script itself did not load or crashed: finish the open requests on the main thread.
  worker.onerror = () => {
    workerFailed = true;
    worker?.terminate();
    worker = null;
    for (const { request, resolve, reject } of waiting.values()) {
      runEngine(request.engine, request.input).then(resolve, reject);
    }
    waiting.clear();
  };
  return worker;
}

function request(engine: EngineName, input: unknown): Promise<unknown> {
  const target = getWorker();
  if (!target) return runEngine(engine, input);
  return new Promise((resolve, reject) => {
    const message: DemoRequest = { requestId: nextRequestId++, engine, input };
    waiting.set(message.requestId, { resolve, reject, request: message });
    target.postMessage(message);
  });
}

export type EngineState<Output> = {
  /** The last successful result. It stays while a newer one is computed. */
  output: Output | null;
  error: string | null;
  pending: boolean;
};

/**
 * Runs an engine off the main thread. At most one run per demo is in flight, and only the
 * latest input waits behind it, so dragging a slider cannot build a queue.
 * Pass a memoized input: a new object identity starts a new run.
 */
export function useEngine<Input, Output>(engine: EngineName, input: Input): EngineState<Output> {
  const [state, setState] = useState<EngineState<Output>>({ output: null, error: null, pending: true });
  const latest = useRef<{ input: Input } | null>(null);
  const running = useRef(false);
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    latest.current = { input };
    setState(current => current.pending ? current : { ...current, pending: true });
    if (running.current) return;

    async function drain() {
      running.current = true;
      while (latest.current && mounted.current) {
        const next = latest.current;
        latest.current = null;
        let result: Pick<EngineState<Output>, 'error'> & { output?: Output };
        try {
          result = { output: await request(engine, next.input) as Output, error: null };
        } catch (error) {
          result = { error: error instanceof Error ? error.message : 'The model could not be fitted.' };
        }
        if (!mounted.current) break;
        const pending = latest.current !== null;
        setState(current => ({
          output: result.error === null ? result.output as Output : current.output,
          error: result.error,
          pending,
        }));
      }
      running.current = false;
    }
    void drain();
  }, [engine, input]);

  return state;
}
