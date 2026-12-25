import { Bayes, Calibration as CalibrationModels, Ensemble, Linear, Metrics, Multiclass, SVM } from '@kanaries/ml';
import { createRandom, gridPoints, normal } from '../../data';
import {
  DOMAIN, MIN_BIN, SURE, arrangementNames, baseNames, calibratedBaseNames, makeClasses,
  type Arrangement, type Base, type CalibratedBase, type Calibration, type CalibrationInput, type CalibrationOutput, type Input,
  type Quality, type StrategyInput, type StrategyOutput, type StrategyResult,
} from './shared';

const COLUMNS = 48;
const ROWS = 40;
const GRID = gridPoints(DOMAIN, DOMAIN, COLUMNS, ROWS);
const TRAIN_PER_CLASS = 30;
const TEST_PER_CLASS = 100;
/** Scores closer than this differ by little more than the tolerance of the solver. The margins of an SVC are at -1 and 1. */
const FLAT_SPAN = 0.01;

function createBase(base: Base) {
  switch (base) {
    case 'svcLinear': return new SVM.SVC({ C: 1, kernel: 'linear' });
    case 'svcRbf': return new SVM.SVC({ C: 1, kernel: 'rbf', gamma: 0.5 });
    case 'logistic': return new Linear.LogisticRegression({ C: 1 });
    case 'linearSvc': return new SVM.LinearSVC({ C: 1, randomState: 7 });
  }
}

function compareStrategies({ arrangement, classes, base, spread }: StrategyInput): StrategyOutput {
  const samples = makeClasses(arrangement, classes, spread, TRAIN_PER_CLASS, 3);
  const test = makeClasses(arrangement, classes, spread, TEST_PER_CLASS, 99);
  const X = samples.map(({ x, y }) => [x, y]);
  const y = samples.map(({ label }) => label);
  const testX = test.map(({ x, y }) => [x, y]);
  const rest = new Multiclass.OneVsRestClassifier({ estimator: createBase(base) });
  const one = new Multiclass.OneVsOneClassifier({ estimator: createBase(base) });
  rest.fit(X, y);
  one.fit(X, y);
  const describe = (model: typeof rest | typeof one, rowsPerModel: number): StrategyResult => ({
    models: model.estimators.length,
    rowsPerModel,
    correct: model.predict(testX).filter((label, index) => label === test[index].label).length,
    grid: model.predict(GRID),
  });
  const members = rest.estimators;
  const votes = members.map(member => member.predict(testX));
  const claims = { none: 0, one: 0, several: 0 };
  test.forEach((_, index) => {
    const yes = votes.filter(vote => vote[index] === 1).length;
    claims[yes === 0 ? 'none' : yes === 1 ? 'one' : 'several']++;
  });
  const flat = members.filter(member => {
    if (typeof member.decisionFunction !== 'function') return false;
    const scores = member.decisionFunction(testX).flat();
    return Math.max(...scores) - Math.min(...scores) < FLAT_SPAN;
  }).length;
  return {
    arrangement, classes, base, samples, heldOut: test.length, columns: COLUMNS, rows: ROWS, claims, flat,
    rest: describe(rest, X.length),
    one: describe(one, 2 * TRAIN_PER_CLASS),
    // The same test that OneVsRestClassifier makes.
    hasScores: typeof members[0].decisionFunction === 'function' || typeof members[0].predictProba === 'function',
  };
}

const SEPARATION = 0.6;
const HELD_OUT = 3000;
const BINS = 10;

/** Two informative features whose class probabilities are known, and noisy copies of them. */
function drawCalibration(size: number, redundant: number, seed: number) {
  const random = createRandom(seed);
  const X: number[][] = [];
  const y: number[] = [];
  const truth: number[] = [];
  for (let i = 0; i < size; i++) {
    const label = random() < 0.5 ? 0 : 1;
    const center = label ? SEPARATION : -SEPARATION;
    const row = [center + normal(random), center + normal(random)];
    truth.push(1 / (1 + Math.exp(-2 * SEPARATION * (row[0] + row[1]))));
    for (let copy = 0; copy < redundant; copy++) row.push(row[copy % 2] + 0.3 * normal(random));
    X.push(row);
    y.push(label);
  }
  return { X, y, truth };
}

function createCalibratedBase(base: CalibratedBase) {
  switch (base) {
    case 'bayes': return new Bayes.GaussianNB();
    case 'boosting': return new Ensemble.HistGradientBoostingClassifier({ maxIter: 50 });
    case 'svc': return new SVM.SVC({ C: 1 });
  }
}

function measure(y: number[], probabilities: number[]): Quality {
  const right = probabilities.map((value, index) => Number(value > 0.5) === y[index]);
  const sure = right.filter((_, index) => Math.max(probabilities[index], 1 - probabilities[index]) >= SURE);
  return {
    brier: Metrics.brierScoreLoss(y, probabilities),
    logLoss: Metrics.logLoss(y, probabilities),
    accuracy: right.filter(Boolean).length / y.length,
    sure: sure.length,
    sureRight: sure.filter(Boolean).length,
  };
}

function reliability(y: number[], probabilities: number[]) {
  const bins = Array.from({ length: BINS }, () => ({ predicted: 0, observed: 0, count: 0 }));
  probabilities.forEach((value, index) => {
    const bin = bins[Math.min(BINS - 1, Math.floor(value * BINS))];
    bin.predicted += value;
    bin.observed += y[index];
    bin.count++;
  });
  return bins.filter(bin => bin.count >= MIN_BIN)
    .map(({ predicted, observed, count }) => ({ predicted: predicted / count, observed: observed / count, count }));
}

function calibrate({ base, redundant, size, seed }: CalibrationInput): CalibrationOutput {
  const train = drawCalibration(size, redundant, seed);
  const test = drawCalibration(HELD_OUT, redundant, seed + 1000);
  const results: CalibrationOutput['results'] = [];
  const add = (calibration: Calibration, rows: number[][]) => {
    const probabilities = rows.map(row => row[1]);
    results.push({ calibration, quality: measure(test.y, probabilities), curve: reliability(test.y, probabilities) });
  };
  const raw = createCalibratedBase(base);
  if (!(raw instanceof SVM.SVC)) {
    raw.fit(train.X, train.y);
    add('none', raw.predictProba(test.X));
  }
  for (const method of ['sigmoid', 'isotonic'] as const) {
    const model = new CalibrationModels.CalibratedClassifierCV({ estimator: createCalibratedBase(base), method, cv: 5 });
    model.fit(train.X, train.y);
    add(method, model.predictProba(test.X));
  }
  return { heldOut: HELD_OUT, truth: measure(test.y, test.truth), results };
}

export function run(input: StrategyInput): StrategyOutput;
export function run(input: CalibrationInput): CalibrationOutput;
export function run(input: Input): StrategyOutput | CalibrationOutput;
export function run(input: Input) {
  return input.kind === 'strategy' ? compareStrategies(input) : calibrate(input);
}

export function smokeInputs(id: string): Input[] {
  if (id === 'probability-calibration') {
    return (Object.keys(calibratedBaseNames) as CalibratedBase[]).flatMap(base =>
      [[4, 600], [0, 100], [10, 100], [0, 1000], [10, 1000]].map(([redundant, size]) => ({ kind: 'calibration' as const, base, redundant, size, seed: 1 })));
  }
  return (Object.keys(arrangementNames) as Arrangement[]).flatMap(arrangement => (Object.keys(baseNames) as Base[]).flatMap(base =>
    [[4, 0.45], [3, 0.2], [6, 0.2], [3, 0.9], [6, 0.9]].map(([classes, spread]) => ({ kind: 'strategy' as const, arrangement, classes, base, spread }))));
}
