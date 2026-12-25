import type { Ensemble } from '@kanaries/ml';

/**
 * Differences between @kanaries/ml 1.x and 2.0 that change a demo's meaning.
 * Remove the 1.x branches when docs/package.json moves to 2.0.
 */

/** 1.x labels an outlier 1 and an inlier 0; 2.0 labels them -1 and 1, and adds scoreSamples. */
export function isolationForestFlags(model: Ensemble.IsolationForest, X: number[][]): boolean[] {
  const outlier = 'scoreSamples' in model ? -1 : 1;
  return (model.predict(X) as number[]).map(label => label === outlier);
}
