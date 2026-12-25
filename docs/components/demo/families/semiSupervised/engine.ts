import { Bayes, GaussianProcess, Neighbors, SemiSupervised } from '@kanaries/ml';
import { gridPoints } from '../../data';
import {
  ALPHAS, STEPS, baseNames, datasetNames, domains, graphNames, makeSamples,
  type Base, type Dataset, type Fitted, type Graph, type Input, type PropagateInput, type PropagateOutput, type Round, type Sample,
  type SelfTrainInput, type SelfTrainOutput, type SpreadInput, type SpreadOutput,
} from './shared';

const COLUMNS = 44;
const ROWS = 36;
const GRAPHS: Record<Graph, { kernel: 'rbf' | 'knn'; gamma?: number; nNeighbors?: number }> = {
  knn7: { kernel: 'knn', nNeighbors: 7 },
  rbf5: { kernel: 'rbf', gamma: 5 },
  rbf20: { kernel: 'rbf', gamma: 20 },
  rbf100: { kernel: 'rbf', gamma: 100 },
};

function prepare(dataset: Dataset, samples: Sample[]) {
  const { x, y } = domains(dataset);
  const labeled = samples.filter(sample => sample.given !== -1);
  return {
    X: samples.map(sample => [sample.x, sample.y]),
    given: samples.map(sample => sample.given),
    labeledX: labeled.map(sample => [sample.x, sample.y]),
    labeledY: labeled.map(sample => sample.given),
    grid: gridPoints(x, y, COLUMNS, ROWS),
    common: { dataset, samples, columns: COLUMNS, rows: ROWS, unlabeled: samples.length - labeled.length },
  };
}

function evaluate(samples: Sample[], predicted: number[], grid: number[]): Fitted {
  const correct = samples.filter((sample, index) => sample.given === -1 && predicted[index] === sample.label).length;
  return { predicted, grid, correct };
}

/** A row of zeros means that no label reaches the point; predict() would call it class 0. */
function reachedLabels(probabilities: number[][]) {
  return probabilities.map(([first, second]) => first + second > 0 ? Number(second > first) : -1);
}

function fitNearest(X: number[][], y: number[]) {
  const model = new Neighbors.KNearestNeighbors({ kNeighbors: 1 });
  model.fit(X, y);
  return model;
}

function propagate({ dataset, graph, perClass, steps, seed }: PropagateInput): PropagateOutput {
  const samples = makeSamples(dataset, perClass, 0, seed);
  const { X, given, labeledX, labeledY, grid, common } = prepare(dataset, samples);
  const fit = (maxIter: number) => {
    const fitted = new SemiSupervised.LabelPropagation({ ...GRAPHS[graph], maxIter });
    fitted.fit(X, given);
    return fitted;
  };
  const model = fit(steps);
  // getTransduction() also says class 0 where no label has arrived. predictProba() averages the neighbors once more
  // than fit(), so one step less shows which points have a label now. No path is longer than the number of points.
  const reached = reachedLabels(fit(Math.min(steps, samples.length) - 1).predictProba(X));
  const labels = model.getTransduction().map((label, index) => reached[index] === -1 ? -1 : label);
  const nearest = fitNearest(labeledX, labeledY);
  return {
    ...common,
    model: evaluate(samples, labels, reachedLabels(model.predictProba(grid))),
    baseline: evaluate(samples, nearest.predict(X), nearest.predict(grid)),
    steps: model.getNIter(),
  };
}

function spread({ dataset, perClass, alpha, wrong, seed }: SpreadInput): SpreadOutput {
  const samples = makeSamples(dataset, perClass, wrong, seed);
  const { X, given, labeledX, labeledY, grid, common } = prepare(dataset, samples);
  // The default of 30 steps ends before labels settle when alpha is close to 1.
  const spreading = new SemiSupervised.LabelSpreading({ kernel: 'rbf', gamma: 20, alpha, maxIter: 1000 });
  const propagation = new SemiSupervised.LabelPropagation({ kernel: 'rbf', gamma: 20 });
  spreading.fit(X, given);
  propagation.fit(X, given);
  const nearest = fitNearest(labeledX, labeledY);
  // Every point of an rbf graph is a neighbor of every other one, so all of them have a label.
  const final = spreading.getTransduction();
  const overruled = samples.filter((sample, index) => sample.given !== -1 && final[index] !== sample.given);
  return {
    ...common,
    model: evaluate(samples, final, spreading.predict(grid)),
    propagation: evaluate(samples, propagation.getTransduction(), propagation.predict(grid)),
    baselineCorrect: evaluate(samples, nearest.predict(X), []).correct,
    repaired: overruled.filter(sample => sample.given !== sample.label).length,
    damaged: overruled.filter(sample => sample.given === sample.label).length,
  };
}

function createBase(base: Base) {
  return base === 'bayes'
    ? new Bayes.GaussianNB()
    : new GaussianProcess.GaussianProcessClassifier({ lengthScale: 0.3, signalVariance: 5 });
}

function selfTrain({ dataset, base, perClass, threshold, seed }: SelfTrainInput): SelfTrainOutput {
  const samples = makeSamples(dataset, perClass, 0, seed);
  const { X, given, labeledX, labeledY, grid, common } = prepare(dataset, samples);
  const model = new SemiSupervised.SelfTrainingClassifier({ estimator: createBase(base), threshold, maxIter: 10 });
  model.fit(X, given);
  const baseline = createBase(base);
  baseline.fit(labeledX, labeledY);
  const { labeledIteration, transduction } = model;
  const rounds = Array.from({ length: Math.max(...labeledIteration, 0) }, (_, index): Round => {
    const added = samples.map((sample, i) => ({ sample, i })).filter(({ i }) => labeledIteration[i] === index + 1);
    return { added: added.length, correct: added.filter(({ sample, i }) => transduction[i] === sample.label).length };
  });
  return {
    ...common,
    model: evaluate(samples, model.predict(X), model.predict(grid)),
    baseline: evaluate(samples, baseline.predict(X), baseline.predict(grid)),
    rounds,
    left: transduction.filter(label => label === -1).length,
    termination: model.terminationCondition,
  };
}

export function run(input: PropagateInput): PropagateOutput;
export function run(input: SpreadInput): SpreadOutput;
export function run(input: SelfTrainInput): SelfTrainOutput;
export function run(input: Input): PropagateOutput | SpreadOutput | SelfTrainOutput;
export function run(input: Input) {
  if (input.kind === 'propagate') return propagate(input);
  if (input.kind === 'spread') return spread(input);
  return selfTrain(input);
}

export function smokeInputs(id: string): Input[] {
  const datasets = Object.keys(datasetNames) as Dataset[];
  if (id === 'label-spreading') {
    return datasets.flatMap(dataset => [[8, 0.99, 3], [8, ALPHAS[0], 3], [4, 0.99, 3], [4, ALPHAS[0], 0], [15, 0.99, 0]]
      .map(([perClass, alpha, wrong]) => ({ kind: 'spread' as const, dataset, perClass, alpha, wrong, seed: 1 })));
  }
  if (id === 'self-training-classifier') {
    return datasets.flatMap(dataset => (Object.keys(baseNames) as Base[]).flatMap(base =>
      [[4, 0.6], [2, 0.5], [2, 0.95], [15, 0.5], [15, 0.95]]
        .map(([perClass, threshold]) => ({ kind: 'selfTrain' as const, dataset, base, perClass, threshold, seed: 1 }))));
  }
  return datasets.flatMap(dataset => (Object.keys(graphNames) as Graph[]).flatMap(graph =>
    [[2, 1000], [1, STEPS[0]], [1, 1000], [15, STEPS[0]], [15, 1000]]
      .map(([perClass, steps]) => ({ kind: 'propagate' as const, dataset, graph, perClass, steps, seed: 1 }))));
}
