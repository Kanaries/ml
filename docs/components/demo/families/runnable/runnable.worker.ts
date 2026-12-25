import * as library from '@kanaries/ml';
import { createConsole, execute, type Outcome, type OutputLine } from './execute';

export type CellMessage = { type: 'ready' } | { type: 'line'; line: OutputLine } | ({ type: 'done' } & Outcome);

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<string>) => void) | null;
  postMessage(message: CellMessage): void;
  console: unknown;
};

// Lines are sent as they are printed: a cell that is terminated has still shown its output.
const cellConsole = createConsole(library, line => scope.postMessage({ type: 'line', line }));

scope.onmessage = async ({ data: source }) => {
  // The library reports convergence problems on the global console.
  scope.console = cellConsole;
  scope.postMessage({ type: 'done', ...await execute(source, library, cellConsole) });
};

scope.postMessage({ type: 'ready' });
