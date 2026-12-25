import {
  Compose,
  CrossDecomposition,
  Ensemble,
  GaussianProcess,
  Isotonic,
  Kernel,
  Linear,
  MultiOutput,
  Neighbors,
  NeuralNetwork,
  SVM,
} from '@kanaries/ml';
import {
  ALGORITHM_LABELS, datasetsFor, generateSamples, INITIAL_SEED, MAX_TARGET, needsPositiveTargets, NOISE_RANGE, SAMPLE_RANGE, tuningConfig, VARIANTS, X_DOMAIN,
  type FitDetail, type RegressionInput, type RegressionOutput, type RegressionPlaygroundAlgorithm, type Sample,
} from './regressionShared';

type RuntimeModel = {
  fit(features: number[][], targets: number[] | number[][]): void;
  predict(features: number[][]): number[] | number[][];
};

const MLP_EPOCHS = 600;
// The same kernel and penalty for the exact fit and for both approximations.
const KERNEL_GAMMA = 0.8;
const KERNEL_ALPHA = 0.18;
const GRID = Array.from({ length: 181 }, (_, index) => X_DOMAIN[0] + index / 180 * (X_DOMAIN[1] - X_DOMAIN[0]));
const X_GRID = GRID.map(x => [x]);

function createModel({ algorithm, variant, tuning, seed }: RegressionInput) {
  switch (algorithm) {
    case 'linear':
      return new Linear.LinearRegression();
    case 'polynomial':
      return new Linear.PolynomialRegression({ degree: Math.round(tuning) });
    case 'ridge':
      return new Linear.RidgeRegression({ alpha: tuning });
    case 'lasso':
      return new Linear.LassoRegression({ alpha: tuning, maxIter: 800, tol: 1e-6 });
    case 'elasticNet':
      return new Linear.ElasticNet({ alpha: tuning, l1Ratio: 0.5, maxIter: 800, tol: 1e-6 });
    case 'robust':
      if (variant === 'ransac') return new Linear.RANSACRegressor({ residualThreshold: tuning, maxTrials: 60, randomState: seed });
      if (variant === 'theilSen') return new Linear.TheilSenRegressor({ maxSubpopulation: Math.round(tuning), randomState: seed });
      if (variant === 'quantile') return new Linear.QuantileRegressor({ quantile: tuning, alpha: 0.02, maxIter: 900, tol: 1e-5 });
      return new Linear.HuberRegressor({ epsilon: tuning, maxIter: 180 });
    case 'bayesian':
      return variant === 'ard'
        ? new Linear.ARDRegression({ maxIter: Math.round(tuning) })
        : new Linear.BayesianRidge({ maxIter: Math.round(tuning) });
    case 'glm':
      if (variant === 'gamma') return new Linear.GammaRegressor({ alpha: tuning, maxIter: 120 });
      if (variant === 'tweedie') return new Linear.TweedieRegressor({ power: 1.5, alpha: tuning, link: 'log', maxIter: 120 });
      return new Linear.PoissonRegressor({ alpha: tuning, maxIter: 120 });
    case 'randomForest':
      return new Ensemble.RandomForestRegressor({ nEstimators: Math.round(tuning), maxDepth: 5, randomState: seed });
    case 'bagging':
      return new Ensemble.BaggingRegressor({ nEstimators: Math.round(tuning), maxSamples: 0.82, randomState: seed });
    case 'extraTrees':
      return new Ensemble.ExtraTreesRegressor({ nEstimators: Math.round(tuning), max_depth: 5, randomState: seed });
    case 'adaBoost':
      return new Ensemble.AdaBoostRegressor({ nEstimators: Math.round(tuning), learningRate: 0.7, randomState: seed });
    case 'gradientBoosting':
      return new Ensemble.GradientBoostingRegressor({ nEstimators: Math.round(tuning), learningRate: 0.08, maxDepth: 3, randomState: seed });
    case 'xgboost':
      return new Ensemble.XGBoostRegressor({ nEstimators: Math.round(tuning), learningRate: 0.18, maxDepth: 3, randomState: seed });
    case 'knn':
      return new Neighbors.KNeighborsRegressor({ nNeighbors: Math.round(tuning), weights: 'distance' });
    case 'radiusNeighbors':
      return new Neighbors.RadiusNeighborsRegressor({ radius: tuning, weights: 'distance' });
    case 'linearSvr':
      return new SVM.LinearSVR({ C: tuning, epsilon: 0.08, maxIter: 500, randomState: seed });
    case 'kernelRidge':
      return new Kernel.KernelRidge({ kernel: 'rbf', gamma: tuning, alpha: KERNEL_ALPHA });
    case 'pls':
      return new CrossDecomposition.PLSRegression({ nComponents: Math.round(tuning) });
    case 'transformedTarget':
      return variant === 'identity'
        ? new Compose.TransformedTargetRegressor({ regressor: new Linear.RidgeRegression({ alpha: 0.08 }) })
        : new Compose.TransformedTargetRegressor({
            regressor: new Linear.RidgeRegression({ alpha: 0.08 }),
            func: 'log1p',
            inverseFunc: 'expm1',
          });
    case 'regressorChain':
      return new MultiOutput.RegressorChain({
        estimator: new Linear.RidgeRegression({ alpha: tuning }),
        order: [0, 1],
      });
    case 'mlp':
      return new NeuralNetwork.MLPRegressor({
        hiddenLayerSizes: [Math.round(tuning)],
        activation: variant as 'tanh' | 'relu' | 'logistic',
        learningRateInit: 0.03,
        maxIter: MLP_EPOCHS,
        nIterNoChange: 30,
        randomState: seed,
      });
    case 'gaussianProcess':
      return new GaussianProcess.GaussianProcessRegressor({
        lengthScale: variant === 'optimized' ? 0.8 : tuning,
        // In units of the target variance: about twice the default noise. It stays the same when the reader changes the noise.
        alpha: 0.1,
        normalizeY: true,
        optimizer: variant === 'optimized' ? { lengthScaleBounds: [0.1, 10], signalVarianceBounds: [0.01, 100] } : null,
      });
    case 'isotonic':
      return new Isotonic.IsotonicRegression({ increasing: variant === 'auto' ? 'auto' : variant === 'increasing' });
    case 'nystroem':
      return new Kernel.Nystroem({ kernel: 'rbf', gamma: KERNEL_GAMMA, nComponents: Math.round(tuning), randomState: seed });
    case 'rbfSampler':
      return new Kernel.RBFSampler({ gamma: KERNEL_GAMMA, nComponents: Math.round(tuning), randomState: seed });
  }
}

function featureRows(algorithm: RegressionPlaygroundAlgorithm, values: number[]) {
  if (algorithm === 'pls') return values.map(x => [x, x * x / 3]);
  return values.map(x => [x]);
}

function targetsFor(algorithm: RegressionPlaygroundAlgorithm, samples: Sample[]) {
  if (algorithm === 'pls' || algorithm === 'regressorChain') {
    return samples.map(sample => [
      sample.target,
      0.62 * sample.target + 0.34 * sample.x + 0.12 * Math.sin(sample.x),
    ]);
  }
  return samples.map(sample => sample.target);
}

function firstOutput(prediction: number[] | number[][]) {
  return Array.isArray(prediction[0])
    ? (prediction as number[][]).map(row => row[0])
    : prediction as number[];
}

function rmse(expected: number[], predicted: number[]) {
  return Math.sqrt(expected.reduce((sum, value, index) => sum + (value - predicted[index]) ** 2, 0) / expected.length);
}

function r2(expected: number[], predicted: number[]) {
  const mean = expected.reduce((sum, value) => sum + value, 0) / expected.length;
  const total = expected.reduce((sum, value) => sum + (value - mean) ** 2, 0);
  return total === 0 ? null : 1 - expected.length * rmse(expected, predicted) ** 2 / total;
}

/** Only a radius query can stay without a prediction. Any other non-finite value is a failed fit. */
function checked(algorithm: RegressionPlaygroundAlgorithm, prediction: number[]) {
  if (algorithm !== 'radiusNeighbors' && !prediction.every(Number.isFinite)) {
    throw new Error('The model returned a prediction that is not a finite number.');
  }
  return prediction;
}

/** A linear model on the feature map, next to the exact kernel fit it approximates. */
function approximateKernel(map: Kernel.Nystroem | Kernel.RBFSampler, X: number[][], y: number[]) {
  // KernelRidge has no intercept, so the linear model gets none either.
  const ridge = new Linear.Ridge({ alpha: KERNEL_ALPHA, fitIntercept: false });
  const features = map.fitTransform(X);
  ridge.fit(features, y);
  const exact = new Kernel.KernelRidge({ kernel: 'rbf', gamma: KERNEL_GAMMA, alpha: KERNEL_ALPHA });
  exact.fit(X, y);
  return {
    predict: (rows: number[][]) => ridge.predict(map.transform(rows)),
    reference: exact.predict(X_GRID),
    landmarks: map instanceof Kernel.Nystroem ? map.components.map(row => row[0]) : [],
    width: features[0].length,
  };
}

export function run(input: RegressionInput): RegressionOutput {
  const { algorithm, samples } = input;
  const train = samples.filter(sample => sample.custom || !sample.holdout);
  const holdout = samples.filter(sample => !sample.custom && sample.holdout);
  const trainX = train.map(sample => sample.x);
  const X = featureRows(algorithm, trainX);
  const y = train.map(sample => sample.target);
  const model = createModel(input);

  let gridX = GRID;
  let predictRows: (rows: number[][]) => number[];
  let reference: number[] | null = null;
  let landmarks: number[] = [];
  let band: RegressionOutput['band'] = null;
  let detail: FitDetail | null = null;

  if (model instanceof Kernel.Nystroem || model instanceof Kernel.RBFSampler) {
    const fit = approximateKernel(model, X, y);
    ({ reference, landmarks, predict: predictRows } = fit);
    detail = { kind: 'kernelGap', gap: rmse(reference, predictRows(X_GRID)), width: fit.width, rows: train.length };
  } else {
    const estimator = model as RuntimeModel;
    estimator.fit(X, targetsFor(algorithm, train));
    predictRows = rows => firstOutput(estimator.predict(rows));
  }
  if (model instanceof GaussianProcess.GaussianProcessRegressor) {
    const { mean, std } = model.predict(X_GRID, { returnStd: true });
    const atData = model.predict(X, { returnStd: true }).std;
    band = { low: mean.map((value, index) => value - 2 * std[index]), high: mean.map((value, index) => value + 2 * std[index]) };
    detail = {
      kind: 'band',
      atData: 2 * atData.reduce((sum, value) => sum + value, 0) / atData.length,
      widest: 2 * Math.max(...std),
      lengthScale: model.fittedKernel.lengthScale as number,
    };
  }
  if (model instanceof Isotonic.IsotonicRegression) {
    // The fit bends only at training points, so with them the drawn line is exact.
    gridX = [...GRID, ...trainX].sort((a, b) => a - b);
    detail = {
      kind: 'levels',
      levels: new Set(model.predict(trainX).map(value => value.toPrecision(10))).size,
      rows: train.length,
      increasing: model.increasingFitted === true,
    };
  }
  if (model instanceof NeuralNetwork.MLPRegressor) {
    detail = { kind: 'epochs', epochs: model.nIter, limit: MLP_EPOCHS };
  }

  const predictAt = (values: number[]) => checked(algorithm, predictRows(featureRows(algorithm, values)));
  // A metric covers the points that have a prediction.
  const score = (points: Sample[]) => {
    const prediction = predictAt(points.map(sample => sample.x));
    const scored = points.map((sample, index) => [sample.target, prediction[index]]).filter(([, value]) => Number.isFinite(value));
    return { expected: scored.map(([target]) => target), predicted: scored.map(([, value]) => value) };
  };
  const onTrain = score(train);
  const onHoldout = score(holdout);
  const scored = onHoldout.expected.length;

  return {
    gridX,
    gridPrediction: predictAt(gridX).map(value => Number.isFinite(value) ? value : null),
    band,
    reference,
    landmarks,
    trainRmse: onTrain.expected.length ? rmse(onTrain.expected, onTrain.predicted) : null,
    validationRmse: scored ? rmse(onHoldout.expected, onHoldout.predicted) : null,
    validationR2: scored > 1 ? r2(onHoldout.expected, onHoldout.predicted) : null,
    validationScored: scored,
    validationTotal: holdout.length,
    detail,
  };
}

export function smokeInputs(): RegressionInput[] {
  return (Object.keys(ALGORITHM_LABELS) as RegressionPlaygroundAlgorithm[]).flatMap(algorithm => {
    const datasets = datasetsFor(algorithm).map(option => option.value);
    const make = (variant: string, tuning: number, dataset = datasets[0], count = SAMPLE_RANGE.initial, noise = NOISE_RANGE.initial, seed = INITIAL_SEED) => ({
      algorithm, variant, tuning, seed, samples: generateSamples(dataset, count, noise, seed, needsPositiveTargets(algorithm)),
    });
    const withPoints = (input: RegressionInput, points: Sample[]) => ({
      ...input, samples: [...input.samples, ...points.map(point => ({ ...point, custom: true }))].sort((a, b) => a.x - b.x),
    });
    return (VARIANTS[algorithm]?.map(option => option.value) ?? [algorithm]).flatMap(variant => {
      const tune = tuningConfig(algorithm, variant);
      const initial = tune?.initial ?? 1;
      return [
        ...datasets.map(dataset => make(variant, initial, dataset)),
        ...(tune ? [tune.min, tune.max] : []).flatMap(tuning => [make(variant, tuning), make(variant, tuning, datasets[0], SAMPLE_RANGE.min)]),
        make(variant, initial, datasets[0], SAMPLE_RANGE.max, NOISE_RANGE.max, INITIAL_SEED + 1),
        make(variant, initial, datasets[0], SAMPLE_RANGE.min, NOISE_RANGE.min),
        withPoints(make(variant, initial), [{ x: 0, target: 1 }, { x: 0, target: MAX_TARGET }]),
      ];
    });
  });
}
