import { createRandom, normal, type Random } from './demo/data';

export type RegressionPlaygroundAlgorithm =
  | 'linear'
  | 'polynomial'
  | 'ridge'
  | 'lasso'
  | 'elasticNet'
  | 'robust'
  | 'bayesian'
  | 'glm'
  | 'randomForest'
  | 'bagging'
  | 'extraTrees'
  | 'adaBoost'
  | 'gradientBoosting'
  | 'xgboost'
  | 'knn'
  | 'radiusNeighbors'
  | 'linearSvr'
  | 'kernelRidge'
  | 'pls'
  | 'transformedTarget'
  | 'regressorChain'
  | 'mlp'
  | 'gaussianProcess'
  | 'isotonic'
  | 'nystroem'
  | 'rbfSampler';

export type Dataset = 'wave' | 'curve' | 'outliers' | 'growth' | 'gap' | 'rise';

export type Sample = {
  x: number;
  target: number;
  custom?: boolean;
  holdout?: boolean;
};

export type RegressionInput = {
  algorithm: RegressionPlaygroundAlgorithm;
  variant: string;
  tuning: number;
  samples: Sample[];
  seed: number;
};

/** What only this estimator can report. */
export type FitDetail =
  | { kind: 'epochs'; epochs: number; limit: number }
  /** Half the height of the +-2 std band: average over the training points, and its maximum over the axis. */
  | { kind: 'band'; atData: number; widest: number; lengthScale: number }
  | { kind: 'levels'; levels: number; rows: number; increasing: boolean }
  /** RMSE between the approximate and the exact kernel fit over the axis, and the width of the feature map. */
  | { kind: 'kernelGap'; gap: number; width: number; rows: number };

export type RegressionOutput = {
  gridX: number[];
  /** null where the model has no prediction, such as a RadiusNeighborsRegressor query without neighbors. */
  gridPrediction: (number | null)[];
  band: { low: number[]; high: number[] } | null;
  /** The exact KernelRidge fit that a kernel approximation aims at. */
  reference: number[] | null;
  /** x of the training rows that Nystroem picked as landmarks. */
  landmarks: number[];
  trainRmse: number | null;
  validationRmse: number | null;
  validationR2: number | null;
  /** Holdout points with a prediction. The holdout metrics cover only these. */
  validationScored: number;
  validationTotal: number;
  detail: FitDetail | null;
};

export type VariantOption = {
  value: string;
  label: string;
};

export type TuningConfig = {
  label: string;
  min: number;
  max: number;
  step: number;
  initial: number;
  format?: (value: number) => string;
};

export const X_DOMAIN: [number, number] = [-3, 3];
/** Largest distance from zero for the target of an added point. Beyond it the plot is unreadable and squared errors can overflow. */
export const MAX_TARGET = 100;

export const NOISE_RANGE = { min: 0, max: 0.65, step: 0.01, initial: 0.18 };
export const SAMPLE_RANGE = { min: 24, max: 80, step: 4, initial: 48 };
export const INITIAL_SEED = 17;

const DATASETS: Array<{ value: Dataset; label: string }> = [
  { value: 'wave', label: 'Noisy wave' },
  { value: 'curve', label: 'Curved trend' },
  { value: 'outliers', label: 'Linear + outliers' },
  { value: 'growth', label: 'Positive growth' },
];

/** The first entry is the default. */
export function datasetsFor(algorithm: RegressionPlaygroundAlgorithm): Array<{ value: Dataset; label: string }> {
  if (algorithm === 'gaussianProcess') return [{ value: 'gap', label: 'Wave with a gap' }, ...DATASETS];
  if (algorithm === 'isotonic') {
    return [
      { value: 'rise', label: 'S-shaped rise' },
      { value: 'wave', label: 'Wave (not monotone)' },
      { value: 'outliers', label: 'Linear + outliers' },
      { value: 'growth', label: 'Positive growth' },
    ];
  }
  if (needsPositiveTargets(algorithm)) return [DATASETS[3], ...DATASETS.slice(0, 3)];
  return DATASETS;
}

export function needsPositiveTargets(algorithm: RegressionPlaygroundAlgorithm) {
  return algorithm === 'glm' || algorithm === 'transformedTarget';
}

export const ALGORITHM_LABELS: Record<RegressionPlaygroundAlgorithm, string> = {
  linear: 'LinearRegression',
  polynomial: 'PolynomialRegression',
  ridge: 'RidgeRegression',
  lasso: 'LassoRegression',
  elasticNet: 'ElasticNet',
  robust: 'Robust regression',
  bayesian: 'Bayesian regression',
  glm: 'Generalized linear model',
  randomForest: 'RandomForestRegressor',
  bagging: 'BaggingRegressor',
  extraTrees: 'ExtraTreesRegressor',
  adaBoost: 'AdaBoostRegressor',
  gradientBoosting: 'GradientBoostingRegressor',
  xgboost: 'XGBoostRegressor',
  knn: 'KNeighborsRegressor',
  radiusNeighbors: 'RadiusNeighborsRegressor',
  linearSvr: 'LinearSVR',
  kernelRidge: 'KernelRidge',
  pls: 'PLSRegression',
  transformedTarget: 'TransformedTargetRegressor',
  regressorChain: 'RegressorChain',
  mlp: 'MLPRegressor',
  gaussianProcess: 'GaussianProcessRegressor',
  isotonic: 'IsotonicRegression',
  nystroem: 'Nystroem + Ridge',
  rbfSampler: 'RBFSampler + Ridge',
};

export const VARIANTS: Partial<Record<RegressionPlaygroundAlgorithm, VariantOption[]>> = {
  robust: [
    { value: 'huber', label: 'Huber' },
    { value: 'ransac', label: 'RANSAC' },
    { value: 'theilSen', label: 'Theil–Sen' },
    { value: 'quantile', label: 'Quantile' },
  ],
  bayesian: [
    { value: 'bayesianRidge', label: 'Bayesian Ridge' },
    { value: 'ard', label: 'ARD Regression' },
  ],
  glm: [
    { value: 'poisson', label: 'Poisson' },
    { value: 'gamma', label: 'Gamma' },
    { value: 'tweedie', label: 'Tweedie' },
  ],
  transformedTarget: [
    { value: 'log1p', label: 'log1p → expm1' },
    { value: 'identity', label: 'Identity transform' },
  ],
  mlp: [
    { value: 'tanh', label: 'tanh' },
    { value: 'relu', label: 'relu' },
    { value: 'logistic', label: 'logistic' },
  ],
  gaussianProcess: [
    { value: 'fixed', label: 'Set by the slider' },
    { value: 'optimized', label: 'Optimized from the data' },
  ],
  isotonic: [
    { value: 'increasing', label: 'Increasing' },
    { value: 'decreasing', label: 'Decreasing' },
    { value: 'auto', label: 'Auto' },
  ],
};

/** Names the variant control where a variant is an option of one estimator instead of another estimator. */
export const OPTION_LABELS: Partial<Record<RegressionPlaygroundAlgorithm, string>> = {
  mlp: 'Activation',
  gaussianProcess: 'Kernel parameters',
  isotonic: 'Direction',
};

export const HINTS: Partial<Record<RegressionPlaygroundAlgorithm, string>> = {
  mlp: 'One hidden layer trained in your browser. Reduce the hidden units until the network can no longer follow the data, or switch to relu to see a curve made of straight pieces.',
  gaussianProcess: 'The band is the fitted curve plus and minus 2 predictive standard deviations. Click near the curve where the data has a gap to add an observation, and watch the band narrow there.',
  isotonic: 'The fit may stay level but never turns back. Add noise, or choose the wave, to see how points that break the order are pooled into flat steps.',
  nystroem: 'The solid line is a linear model on features built from a few training rows, the landmarks. Add components to bring it closer to the exact kernel fit, the dashed line.',
  rbfSampler: 'The solid line is a linear model on random cosine features. Compare it with the exact kernel fit, the dashed line, for a few features and for many.',
};

function signal(dataset: Dataset, x: number) {
  if (dataset === 'curve') return 0.38 * x * x - 0.48 * x - 0.75;
  if (dataset === 'outliers') return 0.78 * x + 0.25;
  if (dataset === 'growth') return 0.42 * Math.exp((x + 3) * 0.42) + 0.15;
  if (dataset === 'rise') return 2.4 / (1 + Math.exp(-2.2 * x));
  return 0.92 * Math.sin(x * 1.55) + 0.2 * x;
}

// The wave crosses this stretch almost straight, so the fit has a fair chance there.
const GAP: [number, number] = [-0.85, 0.85];

function drawX(dataset: Dataset, random: Random) {
  const [low, high] = X_DOMAIN;
  if (dataset !== 'gap') return low + random() * (high - low);
  const width = GAP[1] - GAP[0];
  const x = low + random() * (high - low - width);
  return x < GAP[0] ? x : x + width;
}

export function generateSamples(
  dataset: Dataset,
  count: number,
  noise: number,
  seed: number,
  positiveTargets: boolean,
): Sample[] {
  const random = createRandom(seed);
  return Array.from({ length: count }, (_, index) => {
    const x = drawX(dataset, random);
    const contamination = dataset === 'outliers' && index % 9 === 0
      ? (index % 18 === 0 ? 2.25 : -2.25)
      : 0;
    let target = signal(dataset, x) + normal(random) * noise + contamination;
    if (positiveTargets) target = Math.max(0.08, target + (dataset === 'growth' ? 0 : 3.15));
    return { x, target, holdout: index % 5 === 0 };
  }).sort((a, b) => a.x - b.x);
}

const ENSEMBLES: RegressionPlaygroundAlgorithm[] = ['randomForest', 'bagging', 'extraTrees', 'adaBoost', 'gradientBoosting', 'xgboost'];

export function tuningConfig(algorithm: RegressionPlaygroundAlgorithm, variant: string): TuningConfig | null {
  if (algorithm === 'polynomial') return { label: 'Polynomial degree', min: 1, max: 7, step: 1, initial: 3 };
  if (['ridge', 'lasso', 'elasticNet', 'glm', 'regressorChain'].includes(algorithm)) {
    return { label: 'Regularization α', min: 0, max: 2, step: 0.05, initial: 0.2, format: value => value.toFixed(2) };
  }
  if (ENSEMBLES.includes(algorithm)) return { label: 'Number of estimators', min: 5, max: 60, step: 5, initial: 25 };
  if (algorithm === 'knn') return { label: 'Neighbors (k)', min: 1, max: 18, step: 1, initial: 5 };
  if (algorithm === 'radiusNeighbors') return { label: 'Neighbor radius', min: 0.2, max: 1.8, step: 0.05, initial: 0.7, format: value => value.toFixed(2) };
  if (algorithm === 'linearSvr') return { label: 'Penalty C', min: 0.1, max: 4, step: 0.1, initial: 1, format: value => value.toFixed(1) };
  if (algorithm === 'kernelRidge') return { label: 'RBF gamma', min: 0.1, max: 3, step: 0.1, initial: 0.8, format: value => value.toFixed(1) };
  if (algorithm === 'pls') return { label: 'PLS components', min: 1, max: 2, step: 1, initial: 2 };
  if (algorithm === 'bayesian') return { label: 'Maximum iterations', min: 25, max: 300, step: 25, initial: 150 };
  if (algorithm === 'robust' && variant === 'huber') return { label: 'Huber epsilon', min: 1.05, max: 2.5, step: 0.05, initial: 1.35, format: value => value.toFixed(2) };
  if (algorithm === 'robust' && variant === 'ransac') return { label: 'Residual threshold', min: 0.1, max: 1.5, step: 0.05, initial: 0.45, format: value => value.toFixed(2) };
  if (algorithm === 'robust' && variant === 'theilSen') return { label: 'Subpopulation cap', min: 40, max: 400, step: 40, initial: 160 };
  if (algorithm === 'robust' && variant === 'quantile') return { label: 'Target quantile', min: 0.1, max: 0.9, step: 0.05, initial: 0.5, format: value => value.toFixed(2) };
  if (algorithm === 'mlp') return { label: 'Hidden units', min: 1, max: 48, step: 1, initial: 24 };
  if (algorithm === 'gaussianProcess' && variant === 'fixed') return { label: 'Length scale', min: 0.2, max: 2.5, step: 0.05, initial: 0.8, format: value => value.toFixed(2) };
  if (algorithm === 'nystroem') return { label: 'Components', min: 1, max: 20, step: 1, initial: 5 };
  if (algorithm === 'rbfSampler') return { label: 'Components', min: 2, max: 100, step: 2, initial: 4 };
  return null;
}

export function modelLabel(algorithm: RegressionPlaygroundAlgorithm, variant: string) {
  const selected = OPTION_LABELS[algorithm] ? undefined : VARIANTS[algorithm]?.find(option => option.value === variant);
  return selected?.label ?? ALGORITHM_LABELS[algorithm];
}
