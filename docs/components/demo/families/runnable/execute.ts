import { formatArguments, type FormatOptions } from './format';
import { LIBRARY_BINDING, transformImports } from './transform';

export type OutputLine = { level: 'log' | 'warn' | 'error' | 'note'; text: string };
export type Outcome = { error: string | null; ms: number };
export type Library = Record<string, unknown>;

const MAX_LINES = 300;
const MAX_CHARACTERS = 20_000;

const AsyncFunction = (async () => {}).constructor as new (...parts: string[]) => (...values: unknown[]) => Promise<void>;

const isNamespace = (value: unknown): value is Library => typeof value === 'object' && value !== null;

/** Public names of the library's classes and functions, found by walking its namespaces. */
function publicNames(library: Library): FormatOptions['nameOf'] {
  const names = new Map<unknown, string>();
  function walk(namespace: Library, depth: number) {
    for (const [name, value] of Object.entries(namespace)) {
      if (typeof value === 'function' && !names.has(value)) names.set(value, name);
      else if (depth > 0 && isNamespace(value)) walk(value, depth - 1);
    }
  }
  walk(library, 2);
  return value => names.get(value);
}

/** The console of a cell. It stops with a notice when the output is long. */
export function createConsole(library: Library, emit: (line: OutputLine) => void) {
  const options = { nameOf: publicNames(library) };
  let lines = 0;
  let characters = 0;
  let full = false;

  const write = (level: OutputLine['level']) => (...values: unknown[]) => {
    if (full) return;
    const text = formatArguments(values, options);
    const room = MAX_CHARACTERS - characters;
    lines++;
    characters += text.length;
    emit({ level, text: text.length > room ? text.slice(0, room) : text });
    if (lines >= MAX_LINES || text.length > room) {
      full = true;
      emit({ level: 'note', text: 'Output is cut off here. Print less to see the rest.' });
    }
  };
  const log = write('log');
  const warn = write('warn');
  const quiet = () => {};

  const timers = new Map<string, number>();
  const counts = new Map<string, number>();
  const time = (label = 'default') => { timers.set(label, performance.now()); };
  const timeLog = (label = 'default', ...values: unknown[]) => {
    const start = timers.get(label);
    if (start === undefined) warn(`Timer "${label}" was not started.`);
    else log(`${label}: ${(performance.now() - start).toFixed(1)} ms`, ...values);
  };
  return {
    log, info: log, debug: log, dir: log, table: log, trace: log, warn, error: write('error'),
    time, timeLog,
    timeEnd(label = 'default') { timeLog(label); timers.delete(label); },
    count(label = 'default') {
      counts.set(label, (counts.get(label) ?? 0) + 1);
      log(`${label}: ${counts.get(label)}`);
    },
    countReset(label = 'default') { counts.delete(label); },
    assert(condition: unknown, ...values: unknown[]) { if (!condition) warn('Assertion failed', ...values); },
    group(...values: unknown[]) { if (values.length) log(...values); },
    groupCollapsed(...values: unknown[]) { if (values.length) log(...values); },
    groupEnd: quiet,
    clear: quiet,
  };
}

export type CellConsole = ReturnType<typeof createConsole>;

function checkExports(names: string[], library: Library) {
  for (const name of names) {
    if (name in library) continue;
    const parent = Object.keys(library).find(key => isNamespace(library[key]) && name in library[key]);
    throw new SyntaxError(`'@kanaries/ml' has no export named "${name}".`
      + (parent ? ` Import ${parent} and use ${parent}.${name}.` : ''));
  }
}

/** Runs a cell with the library and a console, and returns its error instead of throwing it. */
export async function execute(source: string, library: Library, cellConsole: CellConsole): Promise<Outcome> {
  let start = performance.now();
  let error: string | null = null;
  try {
    const { code, imports } = transformImports(source);
    checkExports(imports, library);
    const cell = new AsyncFunction(LIBRARY_BINDING, 'console', code);
    start = performance.now();
    await cell(library, cellConsole);
  } catch (thrown) {
    error = thrown instanceof Error ? `${thrown.name}: ${thrown.message}` : `Thrown: ${formatArguments([thrown])}`;
  }
  return { error, ms: performance.now() - start };
}
