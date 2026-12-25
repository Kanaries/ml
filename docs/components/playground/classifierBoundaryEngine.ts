import {
  Bayes, DiscriminantAnalysis, Dummy, Ensemble, GaussianProcess, Linear, Neighbors, NeuralNetwork, SVM,
} from '@kanaries/ml';
import { gridPoints } from '../demo/data';
import {
  boundaryDatasetNames, CERTAIN, choices, classifierNames, defaultBoundaryOptions, initialDatasets, largestUsableNu,
  makeBoundaryDataset, modelChoices, modelControls, NO_LABEL, numericRanges, references,
  type BoundaryDataset, type BoundaryDetail, type BoundaryInput, type BoundaryOptions, type BoundaryOutput,
  type BoundaryPoint, type ClassifierId,
} from './classifierBoundaryShared';

export { classifierNames, defaultBoundaryOptions, makeBoundaryDataset };

// Enough for every setting here to converge, but a bound in case an edited sample does not.
const SVM_ITERATIONS = 20_000;

function ensembleMembers(depth: number): Ensemble.NamedEstimator<Ensemble.ClassifierLike>[] {
  return [
    ['gaussianNB', new Bayes.GaussianNB()],
    ['lda', new DiscriminantAnalysis.LinearDiscriminantAnalysis()],
    ['extraTrees', new Ensemble.ExtraTreesClassifier({ nEstimators: 9, max_depth: depth, randomState: 42 })],
  ];
}

function createClassifier(id: ClassifierId, options: BoundaryOptions) {
  const { depth, estimators, learningRate, regularization } = options;
  switch (id) {
    case 'svc':
      return new SVM.SVC({ kernel: options.kernel, C: options.c, gamma: options.gamma, maxIter: SVM_ITERATIONS });
    case 'lda':
      return new DiscriminantAnalysis.LinearDiscriminantAnalysis({ solver: 'eigen', shrinkage: regularization });
    case 'qda':
      return new DiscriminantAnalysis.QuadraticDiscriminantAnalysis({ regParam: regularization });
    case 'ridge':
      return new Linear.RidgeClassifier({ alpha: 10 ** options.alphaPower });
    case 'nuSvc':
      return new SVM.NuSVC({ kernel: options.kernel, nu: options.nu, gamma: options.gamma, maxIter: SVM_ITERATIONS });
    case 'linearSvc':
      return new SVM.LinearSVC({ C: 10 ** options.linearCPower, maxIter: 5000, tol: 1e-7, randomState: 42 });
    case 'knn':
      return new Neighbors.KNearestNeighbors({ kNeighbors: options.neighbors, weightType: options.weights });
    case 'radiusNeighbors':
      return new Neighbors.RadiusNeighborsClassifier({ radius: options.radius, weights: options.weights, outlierLabel: NO_LABEL });
    case 'nearestCentroid':
      return new Neighbors.NearestCentroid({ metric: options.metric });
    case 'gaussianNB':
      return new Bayes.GaussianNB({ priors: [1 - options.prior, options.prior], varSmoothing: options.varSmoothing });
    case 'gaussianProcess':
      return new GaussianProcess.GaussianProcessClassifier({ lengthScale: options.lengthScale, signalVariance: options.signalVariance });
    case 'mlp':
      return new NeuralNetwork.MLPClassifier({
        hiddenLayerSizes: [options.hiddenUnits], activation: options.activation, maxIter: options.epochs,
        learningRateInit: 0.02, randomState: 42,
      });
    case 'dummy':
      return new Dummy.DummyClassifier({ strategy: options.strategy, constant: options.strategy === 'constant' ? 1 : undefined, randomState: 42 });
    case 'bagging':
      return new Ensemble.BaggingClassifier({ nEstimators: estimators, max_depth: depth, randomState: 42 });
    case 'extraTrees':
      return new Ensemble.ExtraTreesClassifier({ nEstimators: estimators, max_depth: depth, randomState: 42 });
    case 'adaBoost':
      return new Ensemble.AdaBoostClassifier({ nEstimators: estimators, learningRate });
    case 'gradientBoosting':
      return new Ensemble.GradientBoostingClassifier({ nEstimators: estimators, maxDepth: depth, learningRate, randomState: 42 });
    case 'xgboost':
      return new Ensemble.XGBoostClassifier({ nEstimators: estimators, maxDepth: depth, learningRate, randomState: 42 });
    case 'histGradientBoosting':
      return new Ensemble.HistGradientBoostingClassifier({
        maxIter: estimators, maxDepth: depth, learningRate, maxBins: 24, minSamplesLeaf: 3,
      });
    case 'voting':
      return new Ensemble.VotingClassifier({ estimators: ensembleMembers(depth), voting: options.voting });
    case 'stacking':
      return new Ensemble.StackingClassifier({
        estimators: ensembleMembers(depth), cv: options.folds, stackMethod: 'predictProba',
        finalEstimator: new Linear.LogisticRegression({ C: 1, maxIter: 3000 }),
      });
  }
}

const COLUMNS = 40;
const ROWS = 36;
const DOMAIN = [-3, 3] as const;
const GRID = gridPoints(DOMAIN, DOMAIN, COLUMNS, ROWS);

const toFeatures = (points: BoundaryPoint[]) => points.map(({ x, y }) => [x, y]);
const percent = (share: number) => `${Math.round(share * 100)}%`;
const share = (flags: boolean[]) => flags.filter(Boolean).length / flags.length;

function accuracy(points: BoundaryPoint[], predictions: number[]) {
  return points.reduce((correct, point, i) => correct + Number(point.label === predictions[i]), 0) / points.length;
}

export function fitBoundary(id: ClassifierId, options: BoundaryOptions, train: BoundaryPoint[], holdout: BoundaryPoint[]) {
  const model = createClassifier(id, options);
  const X = toFeatures(train);
  const y = train.map(point => point.label);
  model.fit(X, y);
  const grid = model.predict(GRID);
  const holdoutPredictions = model.predict(toFeatures(holdout));

  const details: BoundaryDetail[] = [];
  let uncertain: boolean[] | null = null;
  let ringed: BoundaryOutput['ringed'] = null;
  let centers: BoundaryPoint[] | null = null;
  let notice: string | null = null;

  // NuSVC extends SVC.
  if (model instanceof SVM.SVC) {
    const points = model.getSupportVectors().map(index => train[index]);
    ringed = { name: 'Support vector', points };
    details.push({ label: 'Support vectors', value: `${points.length} of ${train.length} (${percent(points.length / train.length)})` });
    if (!points.length) {
      notice = `${classifierNames[id]} kept no support vectors with these settings, so every cell gets the same label. Raise ν or choose another kernel.`;
    }
  } else if (model instanceof SVM.LinearSVC) {
    // 1.x keeps one weight row per class and 2.0 one row in all; the last one scores class 1 in both.
    const { weights, biases } = model.toJSON().state as { weights: number[][]; biases: number[] };
    const [wx, wy] = weights[weights.length - 1];
    const bias = biases[biases.length - 1];
    const points = train.filter(({ x, y: height, label }) => (label === 1 ? 1 : -1) * (wx * x + wy * height + bias) < 1);
    ringed = { name: 'Adds loss', points };
    details.push({ label: 'Points that add loss', value: `${points.length} of ${train.length} (${percent(points.length / train.length)})` });
  } else if (model instanceof Neighbors.RadiusNeighborsClassifier) {
    const unlabeled = holdoutPredictions.filter(label => label === NO_LABEL).length;
    details.push({ label: 'Map without a label', value: percent(share(grid.map(label => label === NO_LABEL))) });
    details.push({ label: 'Held-out points without a label', value: `${unlabeled} of ${holdout.length}` });
  } else if (model instanceof Neighbors.NearestCentroid) {
    const { classes, centroids } = model.toJSON().state as { classes: number[]; centroids: number[][] };
    centers = centroids.map(([x, y], index) => ({ x, y, label: classes[index] }));
  } else if (
    model instanceof Bayes.GaussianNB || model instanceof GaussianProcess.GaussianProcessClassifier
    || model instanceof NeuralNetwork.MLPClassifier
  ) {
    uncertain = model.predictProba(GRID).map(row => Math.max(...row) < CERTAIN);
    details.push({ label: 'Uncertain map area', value: percent(share(uncertain)) });
  }
  if (model instanceof NeuralNetwork.MLPClassifier) {
    details.push({ label: 'Training loss', value: model.lossCurve[model.lossCurve.length - 1].toFixed(3) });
    details.push({ label: 'Epochs run', value: `${model.nIter} of ${options.epochs}` });
  }
  if (id === 'dummy') {
    const lda = new DiscriminantAnalysis.LinearDiscriminantAnalysis();
    lda.fit(X, y);
    details.push({ label: 'LDA on the held-out points', value: percent(accuracy(holdout, lda.predict(toFeatures(holdout)))) });
  }
  const reference = references[id];
  if (reference) {
    const other = createClassifier(reference, options);
    other.fit(X, y);
    const otherGrid = other.predict(GRID);
    details.push({ label: `Map where ${classifierNames[reference]} disagrees`, value: percent(share(grid.map((label, i) => label !== otherGrid[i]))) });
  }
  return {
    columns: COLUMNS, rows: ROWS, grid, uncertain, ringed, centers, details, notice,
    trainAccuracy: accuracy(train, model.predict(X)),
    holdoutAccuracy: accuracy(holdout, holdoutPredictions),
    holdoutPredictions,
  };
}

export function run({ model, options, dataset, train, holdout }: BoundaryInput): BoundaryOutput {
  return { model, dataset, ...fitBoundary(model, options, train, holdout) };
}

export function smokeInputs(): BoundaryInput[] {
  const input = (model: ClassifierId, dataset: BoundaryDataset, changes: Partial<BoundaryOptions> = {}): BoundaryInput => {
    const sample = makeBoundaryDataset(dataset);
    const options = { ...defaultBoundaryOptions, ...changes };
    options.nu = Math.min(options.nu, largestUsableNu(sample.train));
    return { model, options, dataset, ...sample };
  };
  return (Object.keys(classifierNames) as ClassifierId[]).flatMap(model => {
    const ends = (['min', 'max'] as const).map(end => Object.fromEntries(modelControls[model].map(key => [key, numericRanges[key][end]])));
    const choice = modelChoices[model];
    const variants = choice ? Object.keys(choices[choice].values).map(value => ({ [choice]: value })) : [{}];
    const changes = variants.flatMap(variant => [variant, ...ends.map(end => ({ ...variant, ...end }))]);
    return [
      ...(Object.keys(boundaryDatasetNames) as BoundaryDataset[]).map(dataset => input(model, dataset)),
      ...changes.map(change => input(model, initialDatasets[model], change)),
    ];
  });
}
