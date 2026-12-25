import { makeBlobs, makeMoons, makeXor, type Point2D } from './data';

/** Models by family, in the order of the classifier menu. */
export const classifierGroups = [
  ['Linear and discriminant models', {
    lda: 'Linear Discriminant Analysis',
    qda: 'Quadratic Discriminant Analysis',
    ridge: 'Ridge Classifier',
  }],
  ['Support vector machines', {
    svc: 'SVC',
    nuSvc: 'NuSVC',
    linearSvc: 'LinearSVC',
  }],
  ['Neighbors and centroids', {
    knn: 'K-Nearest Neighbors',
    radiusNeighbors: 'Radius Neighbors Classifier',
    nearestCentroid: 'Nearest Centroid',
  }],
  ['Probabilistic models and neural networks', {
    gaussianNB: 'Gaussian Naive Bayes',
    gaussianProcess: 'Gaussian Process Classifier',
    mlp: 'MLP Classifier',
  }],
  ['Ensembles', {
    bagging: 'Bagging Classifier',
    extraTrees: 'Extra Trees Classifier',
    adaBoost: 'AdaBoost Classifier',
    gradientBoosting: 'Gradient Boosting Classifier',
    xgboost: 'XGBoost Classifier',
    histGradientBoosting: 'Histogram Gradient Boosting Classifier',
    voting: 'Voting Classifier',
    stacking: 'Stacking Classifier',
  }],
  ['Baseline', { dummy: 'Dummy Classifier' }],
] as const;

type UnionToIntersection<Union> = (Union extends unknown ? (value: Union) => void : never) extends (value: infer Value) => void ? Value : never;
type ClassifierNames = UnionToIntersection<(typeof classifierGroups)[number][1]>;
export type ClassifierId = keyof ClassifierNames;
export const classifierNames = Object.assign({}, ...classifierGroups.map(([, names]) => names)) as Record<ClassifierId, string>;

export const boundaryDatasetNames = { blobs: 'Overlapping blobs', moons: 'Two moons', xor: 'XOR quadrants' } as const;
export type BoundaryDataset = keyof typeof boundaryDatasetNames;
export type BoundaryPoint = { x: number; y: number; label: number };
export type BoundaryOptions = {
  kernel: 'linear' | 'rbf' | 'poly' | 'sigmoid';
  c: number;
  gamma: number;
  nu: number;
  /** Base-10 exponents of the penalties, whose useful range spans several orders of magnitude. */
  linearCPower: number;
  alphaPower: number;
  regularization: number;
  prior: number;
  varSmoothing: number;
  metric: 'euclidean' | 'manhattan';
  neighbors: number;
  radius: number;
  weights: 'uniform' | 'distance';
  lengthScale: number;
  signalVariance: number;
  hiddenUnits: number;
  activation: 'relu' | 'tanh' | 'identity';
  epochs: number;
  strategy: 'mostFrequent' | 'stratified' | 'uniform' | 'constant';
  estimators: number;
  depth: number;
  learningRate: number;
  voting: 'hard' | 'soft';
  folds: number;
};

export const defaultBoundaryOptions: BoundaryOptions = {
  kernel: 'rbf', c: 1, gamma: 1, nu: 0.3, linearCPower: 0, alphaPower: 0, regularization: 0.1,
  prior: 0.5, varSmoothing: 0, metric: 'euclidean', neighbors: 5, radius: 0.5, weights: 'uniform',
  lengthScale: 0.8, signalVariance: 10, hiddenUnits: 12, activation: 'relu', epochs: 300, strategy: 'mostFrequent',
  estimators: 15, depth: 3, learningRate: 0.15, voting: 'soft', folds: 3,
};

export type NumericOption = {
  [Key in keyof BoundaryOptions]: BoundaryOptions[Key] extends number ? Key : never;
}[keyof BoundaryOptions];

export type ChoiceOption = Exclude<keyof BoundaryOptions, NumericOption>;

export const choices: { [Key in ChoiceOption]: { label: string; values: Record<BoundaryOptions[Key], string> } } = {
  kernel: { label: 'Kernel', values: { linear: 'Linear', rbf: 'RBF', poly: 'Polynomial', sigmoid: 'Sigmoid' } },
  weights: { label: 'Vote weights', values: { uniform: 'Equal', distance: 'Inverse distance' } },
  metric: { label: 'Distance', values: { euclidean: 'Euclidean, to the mean', manhattan: 'Manhattan, to the median' } },
  activation: { label: 'Activation', values: { relu: 'ReLU', tanh: 'Tanh', identity: 'Identity (none)' } },
  strategy: {
    label: 'Strategy',
    values: { mostFrequent: 'Most frequent class', stratified: 'Random, by class share', uniform: 'Random, equal chance', constant: 'Always class 1' },
  },
  voting: { label: 'Voting rule', values: { hard: 'Hard vote', soft: 'Soft vote' } },
};

export const modelChoices: Partial<Record<ClassifierId, ChoiceOption>> = {
  svc: 'kernel', nuSvc: 'kernel', knn: 'weights', radiusNeighbors: 'weights', nearestCentroid: 'metric',
  mlp: 'activation', dummy: 'strategy', voting: 'voting',
};

/** Slider ranges. The smoke test fits every model at both ends. */
export const numericRanges: Record<NumericOption, { min: number; max: number; step: number }> = {
  c: { min: 0.25, max: 8, step: 0.25 },
  gamma: { min: 0.1, max: 3, step: 0.1 },
  nu: { min: 0.1, max: 0.95, step: 0.05 },
  linearCPower: { min: -2, max: 1, step: 0.5 },
  alphaPower: { min: -1, max: 4, step: 0.5 },
  regularization: { min: 0, max: 1, step: 0.05 },
  prior: { min: 0.05, max: 0.95, step: 0.05 },
  varSmoothing: { min: 0, max: 2, step: 0.1 },
  neighbors: { min: 1, max: 41, step: 2 },
  radius: { min: 0.1, max: 2, step: 0.1 },
  lengthScale: { min: 0.1, max: 3, step: 0.1 },
  signalVariance: { min: 1, max: 50, step: 1 },
  hiddenUnits: { min: 1, max: 32, step: 1 },
  epochs: { min: 20, max: 600, step: 20 },
  estimators: { min: 1, max: 24, step: 1 },
  depth: { min: 1, max: 6, step: 1 },
  learningRate: { min: 0.05, max: 1, step: 0.05 },
  folds: { min: 2, max: 5, step: 1 },
};

export const modelControls: Record<ClassifierId, NumericOption[]> = {
  lda: ['regularization'],
  qda: ['regularization'],
  ridge: ['alphaPower'],
  svc: ['c', 'gamma'],
  nuSvc: ['nu', 'gamma'],
  linearSvc: ['linearCPower'],
  knn: ['neighbors'],
  radiusNeighbors: ['radius'],
  nearestCentroid: [],
  gaussianNB: ['prior', 'varSmoothing'],
  gaussianProcess: ['lengthScale', 'signalVariance'],
  mlp: ['hiddenUnits', 'epochs'],
  bagging: ['estimators', 'depth'],
  extraTrees: ['estimators', 'depth'],
  adaBoost: ['estimators', 'learningRate'],
  gradientBoosting: ['estimators', 'depth', 'learningRate'],
  xgboost: ['estimators', 'depth', 'learningRate'],
  histGradientBoosting: ['estimators', 'depth', 'learningRate'],
  voting: ['depth'],
  stacking: ['folds', 'depth'],
  dummy: [],
};

/** The sample each model opens with: one that shows what the model can or cannot do. */
export const initialDatasets: Record<ClassifierId, BoundaryDataset> = {
  lda: 'blobs', qda: 'blobs', ridge: 'blobs', linearSvc: 'blobs', nearestCentroid: 'blobs', gaussianNB: 'blobs', dummy: 'blobs',
  svc: 'moons', nuSvc: 'moons', knn: 'moons', radiusNeighbors: 'moons', gaussianProcess: 'moons', mlp: 'moons',
  bagging: 'moons', extraTrees: 'moons', adaBoost: 'moons', gradientBoosting: 'moons', xgboost: 'moons',
  histGradientBoosting: 'moons', voting: 'moons', stacking: 'moons',
};

/** A model whose map is compared with the fitted one, because the difference is what the settings control. */
export const references: Partial<Record<ClassifierId, ClassifierId>> = {
  lda: 'nearestCentroid', qda: 'lda', ridge: 'nearestCentroid', linearSvc: 'ridge', nearestCentroid: 'lda', gaussianNB: 'qda',
};

/** Grid label of RadiusNeighborsClassifier for a cell without training points in its radius. */
export const NO_LABEL = -1;
/** A cell counts as uncertain when the higher class probability is below this. */
export const CERTAIN = 0.75;
export const MAX_ADDED = 24;

export type BoundaryInput = {
  model: ClassifierId;
  options: BoundaryOptions;
  dataset: BoundaryDataset;
  train: BoundaryPoint[];
  holdout: BoundaryPoint[];
};
export type BoundaryDetail = { label: string; value: string };
export type BoundaryOutput = {
  /** Echoed so that marks of an older fit are never drawn on another sample. */
  model: ClassifierId;
  dataset: BoundaryDataset;
  columns: number;
  rows: number;
  /** Predicted label per cell, top row first; NO_LABEL where the model abstains. */
  grid: number[];
  /** Cells below CERTAIN, for the models whose probabilities the demo shows. */
  uncertain: boolean[] | null;
  trainAccuracy: number;
  holdoutAccuracy: number;
  holdoutPredictions: number[];
  /** Training points that shape the boundary. Coordinates, not indices: the sample may have changed since this fit. */
  ringed: { name: string; points: BoundaryPoint[] } | null;
  /** The two points that a nearest centroid model compares with. */
  centers: BoundaryPoint[] | null;
  details: BoundaryDetail[];
  /** Set when the fit returned but does not separate anything. */
  notice: string | null;
};

/**
 * NuSVC rejects a nu above twice the share of the smaller class. At exactly that value every point of the class
 * sits at its bound and the solution has no scale, so the slider ends one step below.
 */
export function largestUsableNu(train: BoundaryPoint[]) {
  const ones = train.filter(point => point.label === 1).length;
  const limit = 2 * Math.min(ones, train.length - ones) / train.length;
  const { step, max } = numericRanges.nu;
  return Math.min(max, Number(((Math.ceil(limit / step - 1e-9) - 1) * step).toFixed(2)));
}

function makePreset(dataset: BoundaryDataset, seed: number): Point2D[] {
  const count = 80;
  if (dataset === 'xor') return makeXor(count, seed);
  if (dataset === 'moons') {
    return makeMoons(count, 0.14, seed).map(({ x, y, label }) => ({
      x: (x - 0.5) * 1.3, y: (y - 0.2) * 1.8, label,
    }));
  }
  // Both clouds rise to the right, so a shared covariance is informative; their slopes differ, so QDA and LDA disagree.
  return makeBlobs(count, [[0, 0], [0, 0]], 0.75, seed).map(({ x, y, label }) => {
    const direction = label === 0 ? -1 : 1;
    const slope = label === 0 ? 1.2 : 0.4;
    return { x: direction * 0.6 + x, y: direction * 0.3 + slope * x + 0.55 * y, label };
  });
}

export function makeBoundaryDataset(dataset: BoundaryDataset, seed = 42) {
  const train: BoundaryPoint[] = [];
  const holdout: BoundaryPoint[] = [];
  const classCounts = [0, 0];
  for (const sample of makePreset(dataset, seed)) {
    const label = sample.label!;
    const point = {
      x: Math.max(-2.95, Math.min(2.95, sample.x)),
      y: Math.max(-2.95, Math.min(2.95, sample.y)),
      label,
    };
    const split = classCounts[label]++ % 5 === 0 ? holdout : train;
    split.push(point);
  }
  return { train, holdout };
}
