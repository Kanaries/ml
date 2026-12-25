import {
  ColumnTransformer, Decomposition, Ensemble, FeatureSelection, FeatureUnion, Linear, Pipeline, Tree, utils, type Base, type MLPipeline,
} from '@kanaries/ml';
import { createRandom, normal, type Random } from '../../data';
import {
  CITIES, GROUP_COLUMNS, LEAK_DATASETS, LEAK_FOLDS, LEAK_NEW_ROWS, LEAK_ROWS, NEW_ROW, REPEATS, SELECTOR_FEATURES, SIGNALS, SINGLE_COLUMN,
  TABLE, UNION_COLUMNS, UNION_DRAWS, inspectionTruth, regressorNames, selectorModelNames, signalOf, tableColumns, univariateFeatures,
  type Action, type ColumnBlock, type ColumnsInput, type ColumnsOutput, type Input, type InspectionInput, type InspectionOutput, type Leak,
  type LeakageInput, type LeakageOutput, type Output, type RegressorName, type SelectorModel, type SelectorsInput, type SelectorsOutput,
  type UnionInput, type UnionOutput, type UnivariateInput, type UnivariateOutput, type UnivariateScore,
} from './shared';

const { MinMaxScaler, OneHotEncoder, SelectKBest, StandardScaler } = utils.Preprocessing;
const { StratifiedKFold, crossValScore } = utils.ModelSelection;

type Data = { X: number[][]; y: number[] };

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
const pick = (X: number[][], columns: number[]) => X.map(row => columns.map(column => row[column]));

/** SelectKBest has no getSupport(): send the column indices through it and read which come out. */
const selectedColumns = (selector: InstanceType<typeof SelectKBest>, width: number) =>
  selector.transform([Array.from({ length: width }, (_, index) => index)])[0];

// permutation-importance

const INSPECTION_ROWS = 150;

function createRegressor(model: RegressorName) {
  switch (model) {
    case 'forest': return new Ensemble.RandomForestRegressor({ nEstimators: 60, randomState: 7 });
    case 'boosting': return new Ensemble.GradientBoostingRegressor({ nEstimators: 80, randomState: 7 });
    case 'linear': return new Linear.LinearRegression();
  }
}

function inspect(input: InspectionInput): InspectionOutput {
  const random = createRandom(3);
  const draw = (): Data => {
    const X = Array.from({ length: INSPECTION_ROWS }, () => [0, 0, 0].map(() => random() * 4 - 2));
    return { X, y: X.map(row => inspectionTruth(row) + input.noise * normal(random)) };
  };
  const data = { train: draw(), test: draw() };
  const model = createRegressor(input.model);
  model.fit(data.train.X, data.train.y);
  const { X, y } = data[input.rows];
  const importance = utils.permutationImportance(model, X, y, { nRepeats: REPEATS, randomState: 7 });
  const dependence = (predict: (rows: number[][]) => number[]) => utils.partialDependence({ predict }, X, [input.feature], { gridResolution: 40 });
  const curve = dependence(rows => model.predict(rows));
  return {
    model: input.model, feature: input.feature,
    importances: importance.importancesMean.map((value, index) => ({ mean: value, std: importance.importancesStd[index] })),
    dependence: {
      grid: curve.gridValues[0],
      model: curve.average[0] as number[],
      truth: dependence(rows => rows.map(inspectionTruth)).average[0] as number[],
    },
    score: { train: model.score(data.train.X, data.train.y), test: model.score(data.test.X, data.test.y) },
  };
}

// recursive-feature-elimination

function createSelectorModel(model: SelectorModel) {
  switch (model) {
    case 'ridge': return new Linear.RidgeRegression({ alpha: 1 });
    case 'lasso': return new Linear.LassoRegression({ alpha: 0.05 });
    case 'tree': return new Tree.DecisionTreeRegressor({ max_depth: 5, randomState: 7 });
  }
}

function drawSelectorData(random: Random, rows: number, copies: boolean): Data {
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < rows; i++) {
    const signals = SIGNALS.map(() => normal(random));
    X.push(Array.from({ length: SELECTOR_FEATURES }, (_, feature) => {
      const signal = signalOf(feature, copies);
      const own = normal(random);
      if (signal < 0) return own;
      return signal === 0 ? signals[0] + 0.3 * own : signals[signal];
    }));
    y.push(signals.reduce((sum, value, index) => sum + SIGNALS[index].weight * value, normal(random)));
  }
  return { X, y };
}

function compareSelectors({ model, keep, copies, seed }: SelectorsInput): SelectorsOutput {
  const random = createRandom(seed);
  const train = drawSelectorData(random, 100, copies);
  const test = drawSelectorData(random, 300, copies);
  const estimator = createSelectorModel(model);
  // Without a threshold, scikit-learn would also drop features below the mean importance. 0 leaves only the limit.
  const sfm = new FeatureSelection.SelectFromModel({ estimator, maxFeatures: keep, threshold: 0 });
  const rfe = new FeatureSelection.RFE({ estimator, nFeaturesToSelect: keep });
  const rfecv = new FeatureSelection.RFECV({ estimator, cv: 5 });
  for (const selector of [sfm, rfe, rfecv]) selector.fit(train.X, train.y);
  const fitted = sfm.fittedEstimator as Linear.RidgeRegression | Linear.LassoRegression | Tree.DecisionTreeRegressor;
  const score = (columns: number[]) => {
    const candidate = createSelectorModel(model);
    candidate.fit(pick(train.X, columns), train.y);
    return candidate.score(pick(test.X, columns), test.y);
  };
  const kept = {
    sfm: sfm.getSupport(true) as number[], rfe: rfe.getSupport(true) as number[], rfecv: rfecv.getSupport(true) as number[],
  };
  const { nFeatures, meanTestScore } = rfecv.cvResults;
  return {
    copies,
    importances: 'featureImportances' in fitted ? Array.from(fitted.featureImportances) : fitted.coef.map(Math.abs),
    ranking: rfe.ranking,
    kept,
    score: {
      sfm: score(kept.sfm), rfe: score(kept.rfe), rfecv: score(kept.rfecv),
      all: score(Array.from({ length: SELECTOR_FEATURES }, (_, index) => index)),
    },
    curve: nFeatures.map((count, index) => ({ count, score: meanTestScore[index] })),
  };
}

// select-k-best

function drawUnivariateData(random: Random, rows: number): Data {
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < rows; i++) {
    const label = i % 2;
    const side = random() < 0.5 ? -1 : 1;
    const x4 = normal(random);
    y.push(label);
    X.push([
      normal(random) + 1.2 * label,
      normal(random) + 0.5 * label,
      label ? side * 1.9 + 0.5 * normal(random) : 0.7 * normal(random),
      x4,
      // Same sign as x4 for class 1, opposite sign for class 0. Alone, both look alike in the two classes.
      Math.abs(normal(random)) * Math.sign(x4) * (label ? 1 : -1),
      normal(random), normal(random), normal(random),
    ]);
  }
  return { X, y };
}

function scoreUnivariate({ keep, rows, seed }: UnivariateInput): UnivariateOutput {
  const random = createRandom(seed);
  const train = drawUnivariateData(random, rows);
  const test = drawUnivariateData(random, 400);
  const createTree = () => new Tree.DecisionTreeClassifier({ criterion: 'gini', max_depth: 4, randomState: 7 });
  const evaluate = (scoreFunc: (X: number[][], y: number[]) => number[]): UnivariateScore => {
    const scores = scoreFunc(train.X, train.y);
    const selector = new SelectKBest({ k: keep, scoreFunc });
    selector.fit(train.X, train.y);
    const tree = createTree();
    tree.fit(selector.transform(train.X), train.y);
    return { scores, kept: selectedColumns(selector, univariateFeatures.length), accuracy: tree.score(selector.transform(test.X), test.y) };
  };
  const tree = createTree();
  tree.fit(train.X, train.y);
  return {
    ...train,
    f: { ...evaluate((X, y) => FeatureSelection.fClassif(X, y)[0]), pValues: FeatureSelection.fClassif(train.X, train.y)[1] },
    mutualInfo: evaluate((X, y) => FeatureSelection.mutualInfoClassif(X, y, { randomState: 7 })),
    allFeatures: tree.score(test.X, test.y),
  };
}

// pipeline-leakage

function measureLeakage({ leak, features, keep, informative }: LeakageInput): LeakageOutput {
  const output: LeakageOutput = { leak, outside: [], inside: [], actual: [] };
  const createScaler = () => new StandardScaler();
  const createSelector = () => new SelectKBest({ k: Math.min(keep, features), scoreFunc: (X, y) => FeatureSelection.fClassif(X, y)[0] });
  const createClassifier = () => new Linear.LogisticRegression({ C: 1, maxIter: 200 });
  const createPipeline = () => new Pipeline({ steps: [['scale', createScaler()], ['select', createSelector()], ['model', createClassifier()]] });
  // The same three steps, without the one that was already fitted on all rows.
  const createRest = () => leak === 'selection'
    ? new Pipeline({ steps: [['scale', createScaler()], ['model', createClassifier()]] })
    : new Pipeline({ steps: [['select', createSelector()], ['model', createClassifier()]] });
  const cv = new StratifiedKFold({ nSplits: LEAK_FOLDS });
  for (let dataset = 0; dataset < LEAK_DATASETS; dataset++) {
    const random = createRandom(100 + dataset);
    const draw = (rows: number): Data => {
      const y = Array.from({ length: rows }, (_, index) => index % 2);
      return {
        y,
        X: y.map(label => Array.from({ length: features }, (_, column) =>
          (normal(random) + (column < informative ? 1.2 * label : 0)) * 10 ** (column % 3))),
      };
    };
    const { X, y } = draw(LEAK_ROWS);
    const prepared = leak === 'selection' ? createSelector().fitTransform(X, y) : createScaler().fitTransform(X);
    output.outside.push(mean(crossValScore(createRest, prepared, y, { cv })));
    output.inside.push(mean(crossValScore(createPipeline, X, y, { cv })));
    const final = createPipeline();
    final.fit(X, y);
    const fresh = draw(LEAK_NEW_ROWS);
    output.actual.push(final.score(fresh.X, fresh.y));
  }
  return output;
}

// column-transformer

const createAction = {
  standard: () => new StandardScaler(),
  minmax: () => new MinMaxScaler(),
  onehot: () => new OneHotEncoder(),
  passthrough: () => 'passthrough' as const,
  drop: () => 'drop' as const,
};
const entryNames: Record<Exclude<Action, 'unlisted'>, string> = {
  standard: 'scale', minmax: 'range', onehot: 'encode', passthrough: 'keep', drop: 'skip',
};

const variance = (values: number[]) => {
  const center = mean(values);
  return mean(values.map(value => (value - center) ** 2));
};

function transformColumns({ actions, remainder }: ColumnsInput): ColumnsOutput {
  const groups = new Map<Exclude<Action, 'unlisted'>, number[]>();
  const rest: number[] = [];
  tableColumns.forEach((column, index) => {
    const action = actions[column];
    if (action === 'unlisted') rest.push(index);
    else groups.set(action, [...groups.get(action) ?? [], index]);
  });
  const transformers = Array.from(groups, ([action, inputs]): MLPipeline.ColumnTransformerEntry =>
    [entryNames[action], createAction[action]() as Base.BaseEstimator | 'passthrough' | 'drop', inputs]);
  const transformer = new ColumnTransformer({ transformers, remainder });
  const matrix = transformer.fitTransform(TABLE);
  const blocks = Array.from(groups, ([action, inputs]): ColumnBlock => ({
    name: entryNames[action], action, inputs,
    outputs: action === 'drop' ? [] : inputs.flatMap(input => action === 'onehot'
      ? CITIES.map((_, category) => ({ input, category }))
      : [{ input }]),
  }));
  if (rest.length) {
    blocks.push({ name: 'remainder', action: remainder, inputs: rest, outputs: remainder === 'drop' ? [] : rest.map(input => ({ input })) });
  }
  const outputs = blocks.flatMap(block => block.outputs);
  if (outputs.length !== matrix[0].length) throw new Error(`Expected ${outputs.length} output columns, got ${matrix[0].length}.`);

  // The mean squared distance between two rows is twice the sum of the column variances.
  // The city code is not a quantity, so before encoding it is left out.
  const share = (parts: number[]) => {
    const total = parts.reduce((sum, value) => sum + value, 0);
    return total > 0 ? parts.map(part => part / total) : [];
  };
  const numeric = tableColumns.map((column, index) => column === 'city' ? 0 : variance(TABLE.map(row => row[index])));
  const transformed = tableColumns.map((_, input) =>
    outputs.reduce((sum, output, index) => output.input === input ? sum + variance(matrix.map(row => row[index])) : sum, 0));
  return {
    blocks, matrix,
    newRow: transformer.transform([NEW_ROW])[0],
    distance: { before: share(numeric), after: share(transformed) },
  };
}

// feature-union

function drawUnionData(random: Random, rows: number, single: number): Data {
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < rows; i++) {
    const shared = normal(random);
    const row = Array.from({ length: UNION_COLUMNS }, (_, column) => column < GROUP_COLUMNS ? shared + 2 * normal(random) : normal(random));
    X.push(row);
    y.push(Math.sqrt(2) * (Math.sqrt(1 - single) * shared + Math.sqrt(single) * row[SINGLE_COLUMN]) + 0.5 * normal(random));
  }
  return { X, y };
}

function compareUnion({ components, keep, single, rows }: UnionInput): UnionOutput {
  const createPca = () => new Decomposition.PCA({ nComponents: components });
  const createSelector = () => new SelectKBest({ k: keep });
  const createUnion = () => new FeatureUnion({ transformerList: [['pca', createPca()], ['best', createSelector()]] });
  const fit = (features: Base.BaseEstimator[], { X, y }: Data) => {
    const pipeline = new Pipeline({ steps: [
      ...features.map(step => ['features', step] as const),
      ['scale', new StandardScaler()], ['model', new Linear.RidgeRegression({ alpha: 1 })],
    ] });
    pipeline.fit(X, y);
    return pipeline;
  };
  const scores = { pca: [] as number[], best: [] as number[], union: [] as number[], raw: [] as number[] };
  let shown: Omit<UnionOutput, 'scores' | 'wins'> | undefined;
  for (let draw = 0; draw < UNION_DRAWS; draw++) {
    const random = createRandom(draw + 1);
    const train = drawUnionData(random, rows, single);
    const test = drawUnionData(random, 200, single);
    const union = createUnion();
    const pipeline = fit([union], train);
    scores.union.push(pipeline.score(test.X, test.y));
    scores.pca.push(fit([createPca()], train).score(test.X, test.y));
    scores.best.push(fit([createSelector()], train).score(test.X, test.y));
    scores.raw.push(fit([], train).score(test.X, test.y));
    shown ??= {
      columns: [
        ...Array.from({ length: components }, (_, index) => ({ branch: 'pca' as const, index })),
        ...selectedColumns(union.getTransformer('best') as InstanceType<typeof SelectKBest>, UNION_COLUMNS)
          .map(index => ({ branch: 'best' as const, index })),
      ],
      weights: (pipeline.getStep('model') as Linear.RidgeRegression).coef,
      matrix: union.transform(train.X.slice(0, 5)),
    };
  }
  return {
    ...shown!,
    scores: { pca: mean(scores.pca), best: mean(scores.best), union: mean(scores.union), raw: mean(scores.raw) },
    wins: scores.union.filter((score, index) => score > Math.max(scores.pca[index], scores.best[index])).length,
  };
}

export function run(input: InspectionInput): InspectionOutput;
export function run(input: SelectorsInput): SelectorsOutput;
export function run(input: UnivariateInput): UnivariateOutput;
export function run(input: LeakageInput): LeakageOutput;
export function run(input: ColumnsInput): ColumnsOutput;
export function run(input: UnionInput): UnionOutput;
export function run(input: Input): Output;
export function run(input: Input): Output {
  switch (input.kind) {
    case 'inspection': return inspect(input);
    case 'selectors': return compareSelectors(input);
    case 'univariate': return scoreUnivariate(input);
    case 'leakage': return measureLeakage(input);
    case 'columns': return transformColumns(input);
    case 'union': return compareUnion(input);
  }
}

export function smokeInputs(id: string): Input[] {
  switch (id) {
    case 'permutation-importance':
      return (Object.keys(regressorNames) as RegressorName[]).flatMap(model => ([['test', 0, 1], ['train', 1, 0], ['test', 1, 2], ['train', 2, 3]] as const)
        .map(([rows, feature, noise]) => ({ kind: 'inspection' as const, model, rows, feature, noise })));
    case 'recursive-feature-elimination':
      return (Object.keys(selectorModelNames) as SelectorModel[]).flatMap(model => [true, false].flatMap(copies =>
        [1, 2, SELECTOR_FEATURES].map(keep => ({ kind: 'selectors' as const, model, keep, copies, seed: keep }))));
    case 'select-k-best':
      return [40, 200, 400].flatMap(rows => [1, 3, 8].map(keep => ({ kind: 'univariate' as const, keep, rows, seed: keep })));
    case 'pipeline-leakage':
      return (['selection', 'scaling'] as Leak[]).flatMap(leak => [[500, 10, 0], [50, 1, 0], [1000, 30, 0], [1000, 30, 5], [50, 30, 5]]
        .map(([features, keep, informative]) => ({ kind: 'leakage' as const, leak, features, keep, informative })));
    case 'column-transformer': {
      const all: Record<string, Action[]> = {
        age: ['standard', 'minmax', 'passthrough', 'drop', 'unlisted'], member: ['unlisted', 'passthrough', 'drop'],
        income: ['standard', 'minmax', 'passthrough', 'drop'], city: ['onehot', 'passthrough', 'drop'],
      };
      return all.age.flatMap(age => all.member.flatMap(member => all.income.flatMap(income => all.city.flatMap(city =>
        (['passthrough', 'drop'] as const).map(remainder => ({ kind: 'columns' as const, actions: { age, member, income, city }, remainder }))))));
    }
    default:
      return [[1, 2, 0.5, 40], [1, 1, 0, 30], [4, 6, 1, 120], [4, 1, 0, 120], [1, 6, 1, 30]]
        .map(([components, keep, single, rows]) => ({ kind: 'union' as const, components, keep, single, rows }));
  }
}
