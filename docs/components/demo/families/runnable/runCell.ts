import type { Outcome, OutputLine } from './execute';
import type { CellMessage } from './runnable.worker';

export const TIME_LIMIT_MS = 5000;

export type CellResult = Outcome & { lines: OutputLine[] };

/**
 * `next dev --turbo` adds fast-refresh calls to worker modules that fail there (see useEngine.ts),
 * so development runs the cell on the main thread. An endless loop blocks the tab only there.
 */
function runOnMainThread(source: string, onDone: (result: CellResult) => void): () => void {
  let cancelled = false;
  const lines: OutputLine[] = [];
  void (async () => {
    const [library, { createConsole, execute }] = await Promise.all([import('@kanaries/ml'), import('./execute')]);
    if (cancelled) return;
    const outcome = await execute(source, library, createConsole(library, line => lines.push(line)));
    if (!cancelled) onDone({ ...outcome, lines });
  })();
  return () => { cancelled = true; };
}

/** Runs a cell in its own worker, so that no run can see another one or outlive the time limit. Returns a cancel function. */
export function runCell(source: string, onDone: (result: CellResult) => void): () => void {
  if (process.env.NODE_ENV === 'development') return runOnMainThread(source, onDone);

  const lines: OutputLine[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  let worker: Worker | null = null;
  let started = false;
  let closed = false;

  function close() {
    closed = true;
    clearTimeout(timer);
    worker?.terminate();
  }
  function finish(outcome: Outcome) {
    if (closed) return;
    close();
    onDone({ ...outcome, lines });
  }
  const failToStart = () => finish({ error: 'The code runner could not start. Check your connection, then select Run to try again.', ms: 0 });

  try {
    worker = new Worker(new URL('./runnable.worker.ts', import.meta.url), { type: 'module' });
  } catch {
    // Not in this call: the caller has no cancel function yet.
    timer = setTimeout(failToStart);
    return close;
  }
  worker.onmessage = ({ data }: MessageEvent<CellMessage>) => {
    if (closed) return;
    if (data?.type === 'line') lines.push(data.line);
    else if (data?.type === 'done') finish({ error: data.error, ms: data.ms });
    // The code of a cell can call postMessage as well. That must not start it again.
    else if (data?.type === 'ready' && !started) {
      // The limit counts from here, so a slow download does not use it up.
      started = true;
      timer = setTimeout(() => finish({
        error: `Stopped after ${TIME_LIMIT_MS / 1000} seconds. Look for an endless loop, or use less data.`, ms: TIME_LIMIT_MS,
      }), TIME_LIMIT_MS);
      worker?.postMessage(source);
    }
  };
  // After the start, this is an error in a callback that the cell did not wait for.
  worker.onerror = event => {
    event.preventDefault();
    if (started) finish({ error: event.message, ms: 0 });
    else failToStart();
  };
  return close;
}
