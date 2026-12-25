/** permutation-importance: y = 2 * x1 + 1.5 * x2^2 + noise. x3 has no effect. */
export const inspectionFeatures = [
  { name: 'x1', truth: '2 · x1' },
  { name: 'x2', truth: '1.5 · x2²' },
  { name: 'x3', truth: 'no effect' },
] as const;
export const inspectionTruth = (row: number[]) => 2 * row[0] + 1.5 * row[1] ** 2;
export const regressorNames = {
  forest: 'RandomForestRegressor',
  boosting: 'GradientBoostingRegressor',
  linear: 'LinearRegression',
} as const;
export const rowNames = { test: 'Held-out rows', train: 'Training rows' } as const;
export type RegressorName = keyof typeof regressorNames;
export type Rows = keyof typeof rowNames;
export type InspectionInput = { kind: 'inspection'; model: RegressorName; rows: Rows; feature: number; noise: number };
export type InspectionOutput = {
  /** Settings this result belongs to. The controls can already be ahead of it. */
  model: RegressorName;
  feature: number;
  /** Drop in R² when one column is shuffled, over the repeats. */
  importances: { mean: number; std: number }[];
  /** Average prediction of the model and of the true function on the same grid. */
  dependence: { grid: number[]; model: number[]; truth: number[] };
  score: Record<Rows, number>;
};
export const REPEATS = 10;

/** recursive-feature-elimination */
export const selectorNames = { sfm: 'SelectFromModel', rfe: 'RFE', rfecv: 'RFECV' } as const;
export const selectorModelNames = {
  ridge: 'RidgeRegression',
  lasso: 'LassoRegression',
  tree: 'DecisionTreeRegressor',
} as const;
export type SelectorName = keyof typeof selectorNames;
export type SelectorModel = keyof typeof selectorModelNames;
export const SELECTOR_FEATURES = 12;
export const SIGNALS = [
  { name: 'A', weight: 2 },
  { name: 'B', weight: 1.5 },
  { name: 'C', weight: 1 },
  { name: 'D', weight: 0.7 },
] as const;
/** Index into SIGNALS of the signal a feature measures, or -1 for noise. */
export function signalOf(feature: number, copies: boolean) {
  if (feature < SIGNALS.length) return feature;
  return copies && feature < 7 ? 0 : -1;
}
export type SelectorsInput = { kind: 'selectors'; model: SelectorModel; keep: number; copies: boolean; seed: number };
export type SelectorsOutput = {
  /** Whether the data of this result has the near-copies. */
  copies: boolean;
  /** What SelectFromModel ranks: importances of one fit on all features. */
  importances: number[];
  /** RFE ranking; 1 is kept, larger numbers were removed earlier. */
  ranking: number[];
  kept: Record<SelectorName, number[]>;
  /** R² on new rows of the same model, fitted on the kept features. */
  score: Record<SelectorName | 'all', number>;
  curve: { count: number; score: number }[];
};

/** select-k-best */
export const univariateFeatures = [
  { name: 'x1', truth: 'mean shifts a lot' },
  { name: 'x2', truth: 'mean shifts a little' },
  { name: 'x3', truth: 'class 1 on both sides' },
  { name: 'x4', truth: 'matters only with x5' },
  { name: 'x5', truth: 'matters only with x4' },
  { name: 'x6', truth: 'noise' },
  { name: 'x7', truth: 'noise' },
  { name: 'x8', truth: 'noise' },
] as const;
export type UnivariateInput = { kind: 'univariate'; keep: number; rows: number; seed: number };
export type UnivariateScore = { scores: number[]; kept: number[]; accuracy: number };
export type UnivariateOutput = {
  X: number[][];
  y: number[];
  f: UnivariateScore & { pValues: number[] };
  mutualInfo: UnivariateScore;
  /** Accuracy of the same tree with all eight features. */
  allFeatures: number;
};

/** pipeline-leakage */
export const leakNames = {
  selection: 'Feature selection',
  scaling: 'Scaling',
} as const;
export type Leak = keyof typeof leakNames;
export type LeakageInput = { kind: 'leakage'; leak: Leak; features: number; keep: number; informative: number };
export type LeakageOutput = {
  /** The step that was fitted outside the folds in this result. */
  leak: Leak;
  /** One cross-validated accuracy per simulated dataset. */
  outside: number[];
  inside: number[];
  /** Accuracy of the final model on new rows, per dataset. */
  actual: number[];
};
export const LEAK_ROWS = 60;
export const LEAK_DATASETS = 12;
export const LEAK_FOLDS = 5;
export const LEAK_NEW_ROWS = 200;

/** column-transformer */
export const CITIES = ['Berlin', 'Lima', 'Oslo'] as const;
export const tableColumns = ['age', 'member', 'income', 'city'] as const;
export type TableColumn = (typeof tableColumns)[number];
export const actionNames = {
  standard: 'StandardScaler',
  minmax: 'MinMaxScaler',
  onehot: 'OneHotEncoder',
  passthrough: "'passthrough'",
  drop: "'drop'",
  unlisted: 'Not listed (remainder)',
} as const;
export type Action = keyof typeof actionNames;
/** City as an index into CITIES, because ColumnTransformer takes a numeric matrix. */
export const TABLE: number[][] = [
  [23, 0, 31000, 0],
  [35, 1, 52000, 2],
  [41, 1, 78000, 1],
  [29, 0, 45000, 0],
  [52, 1, 96000, 2],
  [60, 0, 64000, 1],
];
/** Transformed with what was learned from TABLE. Its income is above every income there. */
export const NEW_ROW = [33, 1, 120000, 1];
export type Remainder = 'drop' | 'passthrough';
export type ColumnsInput = { kind: 'columns'; actions: Record<TableColumn, Action>; remainder: Remainder };
export type ColumnBlock = {
  /** Name of the transformer entry, or 'remainder'. */
  name: string;
  action: Action | Remainder;
  inputs: number[];
  outputs: { input: number; category?: number }[];
};
export type ColumnsOutput = {
  blocks: ColumnBlock[];
  matrix: number[][];
  newRow: number[];
  /** Part of the squared distance between rows that each input column makes up. Empty when nothing varies. */
  distance: { before: number[]; after: number[] };
};

/** feature-union */
export const GROUP_COLUMNS = 12;
export const SINGLE_COLUMN = GROUP_COLUMNS;
export const UNION_COLUMNS = 20;
export const UNION_DRAWS = 20;
export const branchNames = {
  pca: 'PCA only',
  best: 'SelectKBest only',
  union: 'FeatureUnion of both',
  raw: 'All 20 columns, no transformer',
} as const;
export type Branch = keyof typeof branchNames;
export type UnionInput = { kind: 'union'; components: number; keep: number; single: number; rows: number };
export type UnionOutput = {
  /** Mean R² on new rows over the simulated datasets. */
  scores: Record<Branch, number>;
  /** Datasets where the union beats both single branches. */
  wins: number;
  columns: { branch: 'pca' | 'best'; index: number }[];
  /** Coefficients of the final model per output column, in units of one standard deviation. */
  weights: number[];
  matrix: number[][];
};

export type Input = InspectionInput | SelectorsInput | UnivariateInput | LeakageInput | ColumnsInput | UnionInput;
export type Output = InspectionOutput | SelectorsOutput | UnivariateOutput | LeakageOutput | ColumnsOutput | UnionOutput;
