import { clamp, createRandom, normal } from '../../data';
import type { Line, Polygon } from './contours';

/** Equal units on both axes, so the margin lines look as far apart as they are. */
export const X_DOMAIN = [-4, 4] as const;
export const Y_DOMAIN = [-3, 3] as const;
export const datasetNames = {
  outlier: 'One odd point',
  overlap: 'Overlapping clusters',
  moons: 'Two moons',
  ring: 'Cluster inside a ring',
} as const;
export const kernelNames = {
  linear: 'linear',
  rbf: 'rbf',
  poly: 'poly (degree 3)',
} as const;
const C_VALUES = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000];
const GAMMA_VALUES = [0.03, 0.1, 0.3, 1, 3, 10, 30];
// The polynomial grows with gamma cubed. With larger values than these the solver can still be unfinished after a
// million steps once the reader adds points, and then a refit differs visibly for that reason alone.
export const cValues = (kernel: Kernel) => kernel === 'poly' ? C_VALUES.slice(0, 8) : C_VALUES;
export const gammaValues = (kernel: Kernel) => kernel === 'poly' ? GAMMA_VALUES.slice(0, 3) : GAMMA_VALUES;

export type Dataset = keyof typeof datasetNames;
export type Kernel = keyof typeof kernelNames;
export type Label = 0 | 1;
export type Sample = { x: number; y: number; label: Label };
/** Which training points the second fit leaves out. `last` is the point the reader added last. */
export type Removal = 'none' | 'others' | 'support' | 'last';

export type Input = { dataset: Dataset; added: Sample[]; kernel: Kernel; c: number; gamma: number; removal: Removal };
export type Boundary = {
  /** Contours of the decision function at -1, 0 and +1. */
  lower: Line[];
  zero: Line[];
  upper: Line[];
  /** Where the decision function is above 0, so the model predicts class 1. */
  positive: Polygon[];
  /** Indices into the training points. */
  support: number[];
  /** 2 / norm(w) for the linear kernel, else null. */
  marginWidth: number | null;
  /** Training points between the margin lines or on the wrong side. */
  violations: number;
  holdoutAccuracy: number;
};
export type Refit = Boundary & {
  removed: number[];
  /** Largest difference between the two decision functions where the full fit is between -1 and +1. */
  largestChange: number;
  /** The two functions differ by a constant only. */
  interceptOnly: boolean;
  /** Share of the plot that gets another class than before. */
  changedArea: number;
};
export type Output = {
  /** The input of this result. While a newer one is computed, the view draws the points that the indices refer to. */
  input: Input;
  /** Number of training points before the removal. */
  count: number;
  full: Boundary;
  /** Null without a removal, or if fewer than two classes remain. */
  refit: Refit | null;
};

export const TRAIN_SIZE = 80;
export const HOLDOUT_SIZE = 400;

export function makeSamples(dataset: Dataset, size: number, seed: number): Sample[] {
  const random = createRandom(seed);
  return Array.from({ length: size }, (_, index) => {
    const label = (index % 2) as Label;
    const side = label ? 1 : -1;
    let x: number;
    let y: number;
    if (dataset === 'ring') {
      const angle = random() * 2 * Math.PI;
      const radius = label ? 2.1 + normal(random) * 0.25 : Math.abs(normal(random)) * 0.65;
      x = radius * Math.cos(angle);
      y = radius * Math.sin(angle);
    } else if (dataset === 'moons') {
      const angle = random() * Math.PI;
      x = side * (0.85 - 1.7 * Math.cos(angle)) + normal(random) * 0.25;
      y = side * (0.45 - 1.7 * Math.sin(angle)) + normal(random) * 0.25;
    } else {
      const [distance, spread] = dataset === 'outlier' ? [1.75, 0.6] : [1.2, 0.8];
      x = side * distance + normal(random) * spread;
      y = side * distance * 0.6 + normal(random) * spread;
    }
    return { x: clamp(x, -3.9, 3.9), y: clamp(y, -2.9, 2.9), label };
  });
}

export function trainingSamples(dataset: Dataset, added: Sample[]): Sample[] {
  const samples = makeSamples(dataset, TRAIN_SIZE, 12);
  if (dataset === 'outlier') samples[0] = { x: 0.75, y: 0.2, label: 0 };
  return [...samples, ...added];
}
