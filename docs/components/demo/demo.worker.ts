import { runEngine, type EngineName } from './engines';

export type DemoRequest = { requestId: number; engine: EngineName; input: unknown };
export type DemoResponse = { requestId: number; output?: unknown; error?: string };

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<DemoRequest>) => void) | null;
  postMessage(message: DemoResponse): void;
};

scope.onmessage = async ({ data: { requestId, engine, input } }) => {
  try {
    scope.postMessage({ requestId, output: await runEngine(engine, input) });
  } catch (error) {
    scope.postMessage({ requestId, error: error instanceof Error ? error.message : 'The model could not be fitted.' });
  }
};
