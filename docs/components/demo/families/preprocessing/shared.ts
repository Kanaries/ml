export const scalerNames = {
  none: 'No scaling',
  standard: 'StandardScaler',
  minMax: 'MinMaxScaler',
  maxAbs: 'MaxAbsScaler',
  robust: 'RobustScaler',
  normalizer: 'Normalizer',
} as const;
export const knotNames = { uniform: 'Evenly spaced', quantile: 'At quantiles of x' } as const;
export const extrapolationNames = { constant: 'constant', linear: 'linear', continue: 'continue' } as const;
export const splitNames = {
  shuffle: 'shuffle: true (default)',
  ordered: 'shuffle: false',
  stratified: 'shuffle and stratify by class',
} as const;
export const classNames = ['A', 'B', 'C'];
export const criterionNames = { entropy: 'Entropy', gini: 'Gini impurity' } as const;

export type Scaler = keyof typeof scalerNames;
export type Knots = keyof typeof knotNames;
export type Extrapolation = keyof typeof extrapolationNames;
export type SplitMode = keyof typeof splitNames;
export type Criterion = keyof typeof criterionNames;

export type ScaleInput = { kind: 'scale'; scaler: Scaler; income: number; neighbors: number; seed: number };
export type ScaleOutput = {
  /** The scaler behind `scaled`. The view may already show the next choice. */
  scaler: Scaler;
  /** [income, age] of the training rows. Row 0 has the wrong income. */
  raw: number[][];
  scaled: number[][];
  labels: number[];
  /** Width of the middle half of each scaled column, and accuracy on new rows, per scaler. */
  results: { scaler: Scaler; income: number; age: number; accuracy: number }[];
};

export const SPLINE_DOMAIN = [-2, 12] as const;
export type SplineInput = { kind: 'spline'; knots: number; degree: number; placement: Knots; extrapolation: Extrapolation; seed: number };
export type SplineOutput = {
  samples: number[][];
  grid: number[];
  truth: number[];
  spline: number[];
  line: number[];
  /** One curve per column that the transformer creates. */
  basis: number[][];
  range: [number, number];
  rmse: { spline: number; line: number };
};

export type EncodeInput = { kind: 'encode'; categories: number; effect: number; smooth: number; seed: number };
export type EncodeOutput = {
  target: number[];
  naive: number[];
  crossFitted: number[];
  /** Correlation of the encoded column with the target. Null when the column is constant. */
  correlation: { naive: number | null; crossFitted: number | null; fresh: number | null };
};

export type SplitInput = { kind: 'split'; mode: SplitMode; testSize: number; randomState: number };
export type SplitOutput = {
  labels: number[];
  test: boolean[];
  accuracy: number;
  /** Accuracy for each randomState from 1 to SEEDS. */
  accuracies: number[];
};
export const SEEDS = 40;

export type DrawInput = { kind: 'draw'; size: number; seed: number };
export type DrawOutput = {
  values: number[];
  picked: boolean[];
  mean: number;
  sampleMean: number;
  sampleMeans: number[];
};

export type Counts = [number, number];
export type ImpurityInput = { kind: 'impurity'; criterion: Criterion; left: Counts; right: Counts };
export type Node = { counts: Counts; probabilities: number[]; impurity: number };
export type ImpurityOutput = {
  criterion: Criterion;
  /** Null for a node without rows. */
  parent: Node | null;
  left: Node | null;
  right: Node | null;
  curve: number[];
  gain: number | null;
};

export type SummaryInput = { kind: 'summary'; values: number[]; extra: number };
export type Summary = { mean: number; mode: number; modeCount: number; tied: number };
export type SummaryOutput = { before: Summary | null; after: Summary };

export const FEATURES = 4;
export type ImputeInput = { kind: 'impute'; missing: number; correlation: number; rounds: number; seed: number };
export type ImputeOutput = {
  cells: { truth: number; mean: number; iterative: number }[];
  rmse: { mean: number; iterative: number };
  /** Average correlation over the pairs of columns. */
  correlation: { truth: number; mean: number; iterative: number };
  /** Rounds that ran, and the limit. */
  rounds: number;
  maxIter: number;
};

type Option = { key: string; label: string; min: number; max: number; step: number; initial: number };
const noise = (max: number, step: number, initial: number): Option => ({ key: 'noise', label: 'noise', min: 0, max, step, initial });
export const generators = {
  makeBlobs: {
    options: [
      { key: 'centers', label: 'centers', min: 2, max: 6, step: 1, initial: 3 },
      { key: 'clusterStd', label: 'clusterStd', min: 0.2, max: 5, step: 0.2, initial: 1.6 },
    ],
    fixed: {},
    domain: [[-14, 14], [-14, 14]],
  },
  makeMoons: { options: [noise(0.5, 0.01, 0.12)], fixed: {}, domain: [[-1.5, 2.5], [-1.2, 1.7]] },
  makeCircles: {
    options: [noise(0.3, 0.01, 0.06), { key: 'factor', label: 'factor', min: 0.1, max: 0.9, step: 0.05, initial: 0.5 }],
    fixed: {},
    domain: [[-1.8, 1.8], [-1.4, 1.4]],
  },
  makeClassification: {
    options: [
      { key: 'classSep', label: 'classSep', min: 0, max: 3, step: 0.1, initial: 1.2 },
      { key: 'nClustersPerClass', label: 'nClustersPerClass', min: 1, max: 2, step: 1, initial: 2 },
    ],
    fixed: { nFeatures: 2, nInformative: 2, nRedundant: 0 },
    domain: [[-5, 5], [-5, 5]],
  },
  makeRegression: {
    options: [noise(100, 1, 20), { key: 'bias', label: 'bias', min: -100, max: 100, step: 10, initial: 0 }],
    fixed: { nFeatures: 1, coef: true },
    domain: [[-3, 3], [-250, 250]],
  },
} as const satisfies Record<string, {
  options: readonly Option[]; fixed: Record<string, number | boolean>; domain: readonly [readonly [number, number], readonly [number, number]];
}>;
export type Generator = keyof typeof generators;
export type DatasetInput = { kind: 'dataset'; generator: Generator; size: number; randomState: number; values: Record<string, number> };
export type DatasetOutput = {
  generator: Generator;
  X: number[][];
  y: number[];
  testRows: number;
  /** Accuracy on held-out rows for the classification generators. */
  accuracy: { linear: number; neighbors: number } | null;
  /** True and refitted line for makeRegression. */
  line: { slope: number; estimate: number; intercept: number } | null;
};

export function initialValues(generator: Generator): Record<string, number> {
  return Object.fromEntries(generators[generator].options.map(option => [option.key, option.initial]));
}

/** The arguments that both the engine and the printed code use. */
export function datasetProps({ generator, size, randomState, values }: DatasetInput) {
  return { nSamples: size, ...generators[generator].fixed, ...values, randomState };
}

export function datasetCode(input: DatasetInput) {
  const props = Object.entries(datasetProps(input)).map(([key, value]) => `${key}: ${value}`).join(', ');
  return `const { X, y${input.generator === 'makeRegression' ? ', coef' : ''} } = Datasets.${input.generator}({ ${props} });`;
}

export type Input = ScaleInput | SplineInput | EncodeInput | SplitInput | DrawInput | ImpurityInput | SummaryInput | ImputeInput | DatasetInput;
export type Output = ScaleOutput | SplineOutput | EncodeOutput | SplitOutput | DrawOutput | ImpurityOutput | SummaryOutput | ImputeOutput | DatasetOutput;
