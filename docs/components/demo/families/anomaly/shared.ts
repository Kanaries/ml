import { clamp, createRandom, normal } from '../../data';

export const DOMAIN = [-4, 4] as const;
export const detectorNames = {
  lof: 'Local Outlier Factor',
  envelope: 'Elliptic Envelope',
  forest: 'Isolation Forest',
} as const;
export const datasetNames = {
  density: 'One dense, one sparse cluster',
  ellipse: 'One correlated cluster',
  ring: 'Ring',
} as const;
export const estimatorNames = {
  empirical: 'EmpiricalCovariance',
  shrunk: 'ShrunkCovariance',
  ledoitWolf: 'LedoitWolf',
  oas: 'OAS',
  graphicalLasso: 'GraphicalLasso',
} as const;

export type Detector = keyof typeof detectorNames;
export type Dataset = keyof typeof datasetNames;
export type Estimator = keyof typeof estimatorNames;
export type Sample = { x: number; y: number; planted: boolean };

export type DetectInput = { kind: 'detect'; detector: Detector; samples: Sample[]; neighbors: number; contamination: number };
export type DetectOutput = {
  columns: number;
  rows: number;
  /** 1 where the detector calls a new point an outlier, else 0. */
  grid: number[];
  flags: boolean[];
};
export type RobustInput = { kind: 'robust'; share: number; seed: number };
export type Fitted = { location: number[]; covariance: number[][]; flags: boolean[] };
export type RobustOutput = { samples: Sample[]; empirical: Fitted; robust: Fitted };
export type CovarianceInput = { kind: 'covariance'; estimator: Estimator; size: number; shrinkage: number; alpha: number; seed: number };
export type CovarianceOutput = {
  truth: number[][];
  estimate: number[][];
  shrinkage: number | null;
  /** Mean Frobenius distance to the true covariance over the replications, per estimator. */
  errors: { estimator: Estimator; error: number }[];
  /** Off-diagonal pairs that the estimated precision matrix keeps, and those that exist. */
  edges: { kept: number; possible: number; real: number };
};
export type Input = DetectInput | RobustInput | CovarianceInput | ForestInput | TreeInput;

/** 97.5% quantile of the chi-squared distribution with two degrees of freedom. */
export const CUTOFF = -2 * Math.log(0.025);

export function makeSamples(dataset: Dataset, seed: number): Sample[] {
  const random = createRandom(seed);
  const samples: Sample[] = [];
  const add = (x: number, y: number, planted = false) =>
    samples.push({ x: clamp(x, -3.9, 3.9), y: clamp(y, -3.9, 3.9), planted });
  if (dataset === 'density') {
    for (let i = 0; i < 55; i++) add(-2 + normal(random) * 0.24, -1.2 + normal(random) * 0.24);
    for (let i = 0; i < 45; i++) add(1.5 + normal(random) * 0.85, 1 + normal(random) * 0.85);
    // Close to the dense cluster, but far away for its density.
    for (const [x, y] of [[-0.75, -1.1], [-2.1, 0.25], [-2.9, -2.4], [3.2, -2.8], [-3, 3.1]]) add(x, y, true);
  } else if (dataset === 'ellipse') {
    for (let i = 0; i < 95; i++) {
      const u = normal(random);
      add(u * 1.15, u * 0.8 + normal(random) * 0.42);
    }
    for (const [x, y] of [[-2, 2.2], [2.3, -1.9], [0.6, -2.8], [-0.8, 2.9], [3.4, -0.6]]) add(x, y, true);
  } else {
    for (let i = 0; i < 95; i++) {
      const angle = random() * 2 * Math.PI;
      const radius = 2.4 + normal(random) * 0.17;
      add(radius * Math.cos(angle), radius * Math.sin(angle));
    }
    for (const [x, y] of [[0, 0.1], [0.5, -0.4], [-0.6, 0.5], [3.6, 3.5], [-3.6, 3.4]]) add(x, y, true);
  }
  return samples;
}

export const isolationDatasetNames = {
  cluster: 'One cluster',
  diagonal: 'Two diagonal clusters',
  ring: 'Ring with points inside',
} as const;
export type IsolationDataset = keyof typeof isolationDatasetNames;

/** Tree counts of the slider and of the stability chart. */
export const TREE_COUNTS = [1, 2, 5, 10, 20, 50, 100, 200];
export const STABILITY_SEEDS = 8;
export const ILLUSTRATED_TREES = 300;

export type ForestInput = { kind: 'forest'; dataset: IsolationDataset; trees: number; contamination: number };
export type ForestOutput = {
  /** The input behind this result, which can be older than the controls. */
  dataset: IsolationDataset;
  trees: number;
  columns: number;
  rows: number;
  /** Library score of each grid cell, and 1 where the library calls the cell an outlier. */
  gridScores: number[];
  gridFlags: number[];
  scores: number[];
  flags: boolean[];
  /** Average path length behind each score. */
  pathLengths: number[];
  /** The observation with the median score among those that were not planted. */
  typical: number;
  /** For each of TREE_COUNTS, the lowest and highest score of each observation over the seeds. */
  stability: { low: number[]; high: number[] }[];
};
export type TreeInput = { kind: 'tree'; dataset: IsolationDataset; seed: number };
/** `feature` is -1 in a leaf. A point below `value` goes to node `left`. */
export type TreeNode = { feature: number; value: number; left: number; right: number; size: number };
export type TreeOutput = {
  dataset: IsolationDataset;
  tree: TreeNode[];
  /** Mean number of cuts that isolate each observation over ILLUSTRATED_TREES trees. */
  averageCuts: number[];
};

export function makeIsolationSamples(dataset: IsolationDataset): Sample[] {
  const random = createRandom(11);
  const samples: Sample[] = [];
  const add = (x: number, y: number, planted = false) =>
    samples.push({ x: clamp(x, -3.9, 3.9), y: clamp(y, -3.9, 3.9), planted });
  if (dataset === 'cluster') {
    for (const [x, y] of [[3, 2.6], [-2.9, 1.2], [0.4, -3.1], [2.4, -2.2], [-2.2, -2.7]]) add(x, y, true);
    while (samples.length < 100) add(normal(random) * 0.75, normal(random) * 0.75);
  } else if (dataset === 'diagonal') {
    for (const [x, y] of [[2, -2], [-2, 2], [0, 0], [-3.6, 0.2], [3.5, -3.6]]) add(x, y, true);
    while (samples.length < 100) {
      const center = samples.length % 2 ? 2 : -2;
      add(center + normal(random) * 0.45, center + normal(random) * 0.45);
    }
  } else {
    for (const [x, y] of [[0, 0.1], [0.7, -0.5], [-0.8, 0.6], [3.6, 3.5], [-3.6, 3.4]]) add(x, y, true);
    while (samples.length < 100) {
      const angle = random() * 2 * Math.PI;
      const radius = 2.4 + normal(random) * 0.17;
      add(radius * Math.cos(angle), radius * Math.sin(angle));
    }
  }
  return samples;
}

export type Box = { x: readonly [number, number]; y: readonly [number, number] };
export type Cut = { feature: number; value: number; before: Box; after: Box; left: number };

/** The cuts that a point meets on its way from the root to its leaf. */
export function cutsOf(tree: TreeNode[], { x, y }: Sample): Cut[] {
  const cuts: Cut[] = [];
  let before: Box = { x: DOMAIN, y: DOMAIN };
  let node = tree[0];
  while (node.feature >= 0) {
    const { feature, value } = node;
    const axis = feature === 0 ? 'x' : 'y';
    const below = (feature === 0 ? x : y) < value;
    const after: Box = { ...before, [axis]: below ? [before[axis][0], value] : [value, before[axis][1]] };
    node = tree[below ? node.left : node.right];
    cuts.push({ feature, value, before, after, left: node.size });
    before = after;
  }
  return cuts;
}
