import { Covariance, Ensemble, Neighbors } from '@kanaries/ml';
import { isolationForestFlags } from '../../compat';
import { clamp, createRandom, gridPoints, normal } from '../../data';
import {
  CUTOFF, DOMAIN, ILLUSTRATED_TREES, STABILITY_SEEDS, TREE_COUNTS, datasetNames, detectorNames, estimatorNames,
  isolationDatasetNames, makeIsolationSamples, makeSamples,
  type CovarianceInput, type CovarianceOutput, type Dataset, type DetectInput, type DetectOutput, type Detector,
  type Estimator, type Fitted, type ForestInput, type ForestOutput, type Input, type IsolationDataset, type RobustInput,
  type RobustOutput, type Sample, type TreeInput, type TreeNode, type TreeOutput,
} from './shared';

const COLUMNS = 48;
const ROWS = 40;
const GRID = gridPoints(DOMAIN, DOMAIN, COLUMNS, ROWS);

function detect({ detector, samples, neighbors, contamination }: DetectInput): DetectOutput {
  const X = samples.map(({ x, y }) => [x, y]);
  let flags: boolean[];
  let gridFlags: boolean[];
  if (detector === 'forest') {
    const model = new Ensemble.IsolationForest(Math.min(128, X.length), 100, contamination, 7);
    model.fit(X);
    flags = isolationForestFlags(model, X);
    gridFlags = isolationForestFlags(model, GRID);
  } else if (detector === 'envelope') {
    const model = new Covariance.EllipticEnvelope({ contamination, randomState: 7 });
    model.fit(X);
    flags = model.predict(X).map(label => label === -1);
    gridFlags = model.predict(GRID).map(label => label === -1);
  } else {
    const props = { nNeighbors: Math.min(neighbors, X.length - 1), contamination };
    flags = new Neighbors.LocalOutlierFactor(props).fitPredict(X).map(label => label === -1);
    // Training labels and scores of new points need two models, as in scikit-learn.
    const novelty = new Neighbors.LocalOutlierFactor({ ...props, novelty: true });
    novelty.fit(X);
    gridFlags = novelty.predict(GRID).map(label => label === -1);
  }
  return { columns: COLUMNS, rows: ROWS, grid: gridFlags.map(Number), flags };
}

function compareRobust({ share, seed }: RobustInput): RobustOutput {
  const random = createRandom(seed);
  const total = 120;
  const outliers = Math.round(total * share);
  const samples = Array.from({ length: total }, (_, index): Sample => {
    if (index < outliers) return { x: 2.6 + normal(random) * 0.35, y: -2.4 + normal(random) * 0.35, planted: true };
    const u = normal(random);
    return { x: clamp(u, -3.9, 3.9), y: clamp(u * 0.75 + normal(random) * 0.45, -3.9, 3.9), planted: false };
  });
  const X = samples.map(({ x, y }) => [x, y]);
  const fit = (model: Covariance.EmpiricalCovariance | Covariance.MinCovDet): Fitted => {
    model.fit(X);
    return { location: model.location, covariance: model.covariance, flags: model.mahalanobis(X).map(distance => distance > CUTOFF) };
  };
  return {
    samples,
    empirical: fit(new Covariance.EmpiricalCovariance()),
    robust: fit(new Covariance.MinCovDet({ randomState: 7 })),
  };
}

const VARIABLES = 8;
// Neighboring variables depend on each other; the precision matrix is tridiagonal, so 7 of 28 pairs are real.
const CORRELATION = 0.6;
const TRUTH = Array.from({ length: VARIABLES }, (_, i) => Array.from({ length: VARIABLES }, (_, j) => CORRELATION ** Math.abs(i - j)));

function drawChain(size: number, seed: number) {
  const random = createRandom(seed);
  return Array.from({ length: size }, () => {
    const row = [normal(random)];
    while (row.length < VARIABLES) row.push(CORRELATION * row[row.length - 1] + Math.sqrt(1 - CORRELATION ** 2) * normal(random));
    return row;
  });
}

function createEstimator(estimator: Estimator, { shrinkage, alpha }: CovarianceInput) {
  switch (estimator) {
    case 'empirical': return new Covariance.EmpiricalCovariance();
    case 'shrunk': return new Covariance.ShrunkCovariance({ shrinkage });
    case 'ledoitWolf': return new Covariance.LedoitWolf();
    case 'oas': return new Covariance.OAS();
    case 'graphicalLasso': return new Covariance.GraphicalLasso({ alpha, maxIter: 100 });
  }
}

const REPLICATIONS = 20;

function distance(estimate: number[][]) {
  return Math.sqrt(estimate.reduce((sum, row, i) => sum + row.reduce((rowSum, value, j) => rowSum + (value - TRUTH[i][j]) ** 2, 0), 0));
}

function estimateCovariance(input: CovarianceInput): CovarianceOutput {
  const model = createEstimator(input.estimator, input);
  model.fit(drawChain(input.size, input.seed));
  const replications = Array.from({ length: REPLICATIONS }, (_, index) => drawChain(input.size, input.seed + index));
  const errors = (Object.keys(estimatorNames) as Estimator[]).map(estimator => ({
    estimator,
    error: replications.reduce((sum, X) => {
      const candidate = createEstimator(estimator, input);
      candidate.fit(X);
      return sum + distance(candidate.covariance);
    }, 0) / REPLICATIONS,
  }));
  const precision = model.precision;
  let kept = 0;
  for (let i = 0; i < VARIABLES; i++) for (let j = 0; j < i; j++) kept += Number(Math.abs(precision[i][j]) > 1e-6);
  return {
    truth: TRUTH,
    estimate: model.covariance,
    shrinkage: 'shrinkageValue' in model ? model.shrinkageValue as number : null,
    errors,
    edges: { kept, possible: VARIABLES * (VARIABLES - 1) / 2, real: VARIABLES - 1 },
  };
}

function fitForest(X: number[][], trees: number, contamination: number | 'auto', seed: number) {
  // Positional arguments mean the same in 1.x and 2.0. The default subsample of 256 is more than the data has.
  const model = new Ensemble.IsolationForest(256, trees, contamination, seed);
  model.fit(X);
  return model;
}

function isolationForest({ dataset, trees, contamination }: ForestInput): ForestOutput {
  const samples = makeIsolationSamples(dataset);
  const X = samples.map(({ x, y }) => [x, y]);
  const model = fitForest(X, trees, contamination, 7);
  const scores = X.map(row => model.anomalyScore(row));
  const normalization = Ensemble.IsolationForest.AFS(X.length);

  const bySeed = TREE_COUNTS.map(count => Array.from({ length: STABILITY_SEEDS }, (_, seed) => {
    const candidate = fitForest(X, count, 'auto', 100 + seed);
    return X.map(row => candidate.anomalyScore(row));
  }));
  const settled = X.map((_, index) => bySeed[bySeed.length - 1].reduce((sum, run) => sum + run[index], 0));
  const inliers = samples.flatMap((sample, index) => sample.planted ? [] : [index]).sort((a, b) => settled[a] - settled[b]);

  return {
    dataset,
    trees,
    columns: COLUMNS,
    rows: ROWS,
    gridScores: GRID.map(row => model.anomalyScore(row)),
    gridFlags: isolationForestFlags(model, GRID).map(Number),
    scores,
    flags: isolationForestFlags(model, X),
    // The inverse of score = 2 ** (-path / normalization).
    pathLengths: scores.map(score => -Math.log2(score) * normalization),
    typical: inliers[Math.floor(inliers.length / 2)],
    stability: bySeed.map(runs => ({
      low: X.map((_, index) => Math.min(...runs.map(run => run[index]))),
      high: X.map((_, index) => Math.max(...runs.map(run => run[index]))),
    })),
  };
}

/**
 * One isolation tree by the documented rule: a random feature, then a random value between its minimum and maximum
 * in the node. The library keeps its trees private, and stops them at a depth limit; this one runs until every
 * observation is alone, so that its cuts can be drawn and counted.
 */
function growTree(X: number[][], seed: number) {
  const random = createRandom(seed);
  const tree: TreeNode[] = [];
  const cuts = new Array<number>(X.length).fill(0);
  function grow(members: number[], depth: number): number {
    const node: TreeNode = { feature: -1, value: 0, left: -1, right: -1, size: members.length };
    const index = tree.push(node) - 1;
    const ranges = [0, 1].map(feature => {
      const values = members.map(member => X[member][feature]);
      return { feature, low: Math.min(...values), high: Math.max(...values) };
    }).filter(({ low, high }) => low < high);
    if (!ranges.length) {
      for (const member of members) cuts[member] = depth;
      return index;
    }
    const { feature, low, high } = ranges[Math.floor(random() * ranges.length)];
    // In (low, high], so that both sides get an observation.
    const value = high - (high - low) * random();
    node.feature = feature;
    node.value = value;
    node.left = grow(members.filter(member => X[member][feature] < value), depth + 1);
    node.right = grow(members.filter(member => X[member][feature] >= value), depth + 1);
    return index;
  }
  grow(X.map((_, index) => index), 0);
  return { tree, cuts };
}

function illustrateTree({ dataset, seed }: TreeInput): TreeOutput {
  const X = makeIsolationSamples(dataset).map(({ x, y }) => [x, y]);
  const counts = Array.from({ length: ILLUSTRATED_TREES }, (_, index) => growTree(X, 1000 + index).cuts);
  return {
    dataset,
    tree: growTree(X, seed).tree,
    averageCuts: X.map((_, index) => counts.reduce((sum, cuts) => sum + cuts[index], 0) / ILLUSTRATED_TREES),
  };
}

export function run(input: DetectInput): DetectOutput;
export function run(input: ForestInput): ForestOutput;
export function run(input: TreeInput): TreeOutput;
export function run(input: RobustInput): RobustOutput;
export function run(input: CovarianceInput): CovarianceOutput;
export function run(input: Input): DetectOutput | RobustOutput | CovarianceOutput | ForestOutput | TreeOutput;
export function run(input: Input) {
  if (input.kind === 'forest') return isolationForest(input);
  if (input.kind === 'tree') return illustrateTree(input);
  if (input.kind === 'detect') return detect(input);
  if (input.kind === 'robust') return compareRobust(input);
  return estimateCovariance(input);
}

export function smokeInputs(id: string): Input[] {
  if (id === 'isolation-forest-paths') {
    return (Object.keys(isolationDatasetNames) as IsolationDataset[]).flatMap(dataset => [
      { kind: 'forest' as const, dataset, trees: 100, contamination: 0.05 },
      { kind: 'forest' as const, dataset, trees: TREE_COUNTS[0], contamination: 0.01 },
      { kind: 'forest' as const, dataset, trees: TREE_COUNTS[TREE_COUNTS.length - 1], contamination: 0.2 },
      { kind: 'tree' as const, dataset, seed: 1 },
      { kind: 'tree' as const, dataset, seed: 2 },
    ]);
  }
  if (id === 'min-cov-det') return [0, 0.15, 0.4].flatMap(share => [1, 2].map(seed => ({ kind: 'robust' as const, share, seed })));
  if (id === 'covariance-estimators') {
    return (Object.keys(estimatorNames) as Estimator[]).flatMap(estimator => [
      { kind: 'covariance' as const, estimator, size: 10, shrinkage: 0, alpha: 0.02, seed: 1 },
      { kind: 'covariance' as const, estimator, size: 24, shrinkage: 0.2, alpha: 0.15, seed: 1 },
      { kind: 'covariance' as const, estimator, size: 200, shrinkage: 1, alpha: 0.5, seed: 2 },
    ]);
  }
  return (Object.keys(detectorNames) as Detector[]).flatMap(detector => (Object.keys(datasetNames) as Dataset[]).flatMap(dataset =>
    [[2, 0.01], [20, 0.05], [50, 0.2]].map(([neighbors, contamination]) => ({
      kind: 'detect' as const, detector, samples: makeSamples(dataset, 7), neighbors, contamination,
    }))));
}
