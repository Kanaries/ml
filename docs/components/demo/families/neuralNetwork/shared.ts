import { clamp, createRandom, normal } from '../../data';

export const DOMAIN = [-3, 3] as const;
export const datasetNames = {
  moons: 'Two moons',
  blobs: 'Blobs',
  circles: 'Circle inside a ring',
  xor: 'XOR quadrants',
  spiral: 'Two spirals',
} as const;
export const activationNames = {
  tanh: 'tanh',
  relu: 'relu',
  logistic: 'logistic',
  identity: 'identity (linear)',
} as const;
/** L2 penalties of the alpha slider. */
export const ALPHAS = [0, 0.0001, 0.001, 0.01, 0.1, 1] as const;

export type Dataset = keyof typeof datasetNames;
export type Activation = keyof typeof activationNames;
export type Point = { x: number; y: number; label: 0 | 1 };
/** A point and whether the network puts it in the wrong class. */
export type Judged = Point & { missed: boolean };

export type Input = {
  dataset: Dataset;
  /** Training observations. The holdout set always has HOLDOUT observations. */
  size: number;
  layers: number;
  neurons: number;
  activation: Activation;
  alpha: number;
  epochs: number;
  /** Seed of the starting weights and of the batch order. */
  seed: number;
};
export type Output = {
  /** The settings behind this result. They differ from the controls while a newer fit runs. */
  input: Input;
  train: Judged[];
  holdout: Judged[];
  columns: number;
  rows: number;
  /** Probability of class 1 at the cell centers, top row first. */
  grid: number[];
  /** The same grid and the holdout accuracy without a hidden layer; null when that is the network shown. */
  line: { grid: number[]; accuracy: number } | null;
  trainAccuracy: number;
  holdoutAccuracy: number;
  /** Mean cross-entropy on the holdout points, without the L2 penalty. */
  holdoutLoss: number;
  lossCurve: number[];
  /** weights[l][i][j] connects unit i of layer l to unit j of layer l + 1. */
  weights: number[][][] | null;
};

export const HOLDOUT = 400;
export const DEFAULTS: Input = { dataset: 'moons', size: 120, layers: 1, neurons: 8, activation: 'tanh', alpha: 0.0001, epochs: 200, seed: 1 };

/** Epoch counts that the training playback stops at: small steps first, when the boundary changes most. */
export function epochFrames(target: number) {
  const frames: number[] = [];
  for (let epoch = 1; epoch < target; epoch = Math.max(epoch + 1, Math.round(epoch * 1.25))) frames.push(epoch);
  return [...frames, target];
}

/** Class 1 for odd indexes, so both classes stay balanced and a larger set starts with the smaller one. */
export function makePoints(dataset: Dataset, count: number, seed: number): Point[] {
  const random = createRandom(seed);
  return Array.from({ length: count }, (_, index) => {
    const label = (index % 2) as 0 | 1;
    const side = label ? 1 : -1;
    const u = random();
    let x: number;
    let y: number;
    let noise: number;
    if (dataset === 'blobs') {
      [x, y, noise] = [side * 1.05, side * 0.75, 0.75];
    } else if (dataset === 'moons') {
      const angle = Math.PI * u;
      [x, y, noise] = label
        ? [0.75 - 1.5 * Math.cos(angle), 0.35 - 1.5 * Math.sin(angle), 0.36]
        : [-0.75 + 1.5 * Math.cos(angle), -0.35 + 1.5 * Math.sin(angle), 0.36];
    } else if (dataset === 'circles') {
      const angle = 2 * Math.PI * u;
      const radius = label ? 0.75 : 2.05;
      [x, y, noise] = [radius * Math.cos(angle), radius * Math.sin(angle), 0.28];
    } else if (dataset === 'xor') {
      const left = u < 0.5 ? -1 : 1;
      [x, y, noise] = [left * 1.25, left * side * 1.25, 0.55];
    } else {
      const turn = Math.sqrt(u) * 3 * Math.PI;
      const radius = 0.25 + turn / (3 * Math.PI) * 2.35;
      [x, y, noise] = [side * radius * Math.cos(turn), side * radius * Math.sin(turn), 0.09];
    }
    return {
      x: clamp(x + noise * normal(random), -2.95, 2.95),
      y: clamp(y + noise * normal(random), -2.95, 2.95),
      label,
    };
  });
}
