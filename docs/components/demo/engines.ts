import type { DemoEngine } from './types';

/** Every computation that can run in the demo worker. Dynamic imports keep each family in its own chunk. */
export const engines = {
  boundary: () => import('../playground/classifierBoundaryEngine'),
  regression: () => import('../regressionEngine'),
  semiSupervised: () => import('./families/semiSupervised/engine'),
  multiclass: () => import('./families/multiclass/engine'),
  mixture: () => import('./families/mixture/engine'),
  anomaly: () => import('./families/anomaly/engine'),
  projection: () => import('./families/projection/engine'),
  manifold: () => import('./families/manifold/engine'),
  text: () => import('./families/text/engine'),
  preprocessing: () => import('./families/preprocessing/engine'),
  selection: () => import('./families/selection/engine'),
  neuralNetwork: () => import('./families/neuralNetwork/engine'),
  boosting: () => import('./families/boosting/engine'),
  svm: () => import('./families/svm/engine'),
  density: () => import('./families/density/engine'),
  embeddings: () => import('./families/embeddings/engine'),
} as const;

export type EngineName = keyof typeof engines;

export async function runEngine(name: EngineName, input: unknown): Promise<unknown> {
  let engine: DemoEngine;
  try {
    engine = await engines[name]() as unknown as DemoEngine;
  } catch {
    throw new Error('The model code could not be downloaded. Check your connection, then change a setting to try again.');
  }
  return engine.run(input);
}
