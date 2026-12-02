import { Bayes, DiscriminantAnalysis, Ensemble, Linear, SVM } from '@kanaries/ml';
import { makeBlobs, makeMoons, makeXor, type Point2D } from './data';

export const classifierNames = {
  svc: 'SVC',
  lda: 'Linear Discriminant Analysis',
  qda: 'Quadratic Discriminant Analysis',
  bagging: 'Bagging Classifier',
  extraTrees: 'Extra Trees Classifier',
  adaBoost: 'AdaBoost Classifier',
  gradientBoosting: 'Gradient Boosting Classifier',
  xgboost: 'XGBoost Classifier',
  histGradientBoosting: 'Histogram Gradient Boosting Classifier',
  voting: 'Voting Classifier',
  stacking: 'Stacking Classifier',
} as const;

export type ClassifierId = keyof typeof classifierNames;
export type BoundaryDataset = 'blobs' | 'moons' | 'xor';
export type BoundaryPoint = { x: number; y: number; label: number };
export type BoundaryOptions = {
  kernel: 'linear' | 'rbf' | 'poly' | 'sigmoid';
  c: number;
  gamma: number;
  regularization: number;
  estimators: number;
  depth: number;
  learningRate: number;
  voting: 'hard' | 'soft';
  folds: number;
};

export const defaultBoundaryOptions: BoundaryOptions = {
  kernel: 'rbf', c: 1, gamma: 1, regularization: 0.1,
  estimators: 15, depth: 3, learningRate: 0.15, voting: 'soft', folds: 3,
};

function makePreset(dataset: BoundaryDataset, seed: number): Point2D[] {
  const count = 80;
  if (dataset === 'xor') return makeXor(count, seed);
  if (dataset === 'moons') {
    return makeMoons(count, 0.14, seed).map(({ x, y, label }) => ({
      x: (x - 0.5) * 1.3, y: (y - 0.2) * 1.8, label,
    }));
  }
  // Give the classes different covariance orientations so QDA and LDA can disagree.
  return makeBlobs(count, [[0, 0], [0, 0]], 0.75, seed).map(({ x, y, label }) => {
    const direction = label === 0 ? -1 : 1;
    return {
      x: direction * 0.75 + x, y: direction * 0.95 * x + 0.65 * y, label,
    };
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
      return new SVM.SVC({ kernel: options.kernel, C: options.c, gamma: options.gamma, maxIter: 2000 });
    case 'lda':
      return new DiscriminantAnalysis.LinearDiscriminantAnalysis({ solver: 'eigen', shrinkage: regularization });
    case 'qda':
      return new DiscriminantAnalysis.QuadraticDiscriminantAnalysis({ regParam: regularization });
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
        finalEstimator: new Linear.LogisticRegression({ learningRate: 0.25, maxIter: 300 }),
      });
  }
}

const columns = 40;
const rows = 36;
const gridFeatures = Array.from({ length: columns * rows }, (_, index) => [
  -3 + (index % columns + 0.5) * 6 / columns,
  3 - (Math.floor(index / columns) + 0.5) * 6 / rows,
]);

function accuracy(points: BoundaryPoint[], predictions: number[]) {
  return points.reduce((correct, point, i) => correct + Number(point.label === predictions[i]), 0) / points.length;
}

export function fitBoundary(id: ClassifierId, options: BoundaryOptions, train: BoundaryPoint[], holdout: BoundaryPoint[]) {
  const model = createClassifier(id, options);
  const trainFeatures = train.map(({ x, y }) => [x, y]);
  model.fit(trainFeatures, train.map(point => point.label));
  const holdoutPredictions = model.predict(holdout.map(({ x, y }) => [x, y]));
  return {
    columns, rows, grid: model.predict(gridFeatures),
    trainAccuracy: accuracy(train, model.predict(trainFeatures)),
    holdoutAccuracy: accuracy(holdout, holdoutPredictions),
    holdoutPredictions,
  };
}
