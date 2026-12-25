import { SVM } from '@kanaries/ml';
import { areaAbove, contour, fieldPoints } from './contours';
import {
  HOLDOUT_SIZE, X_DOMAIN, Y_DOMAIN, cValues, datasetNames, gammaValues, kernelNames, makeSamples, trainingSamples,
  type Boundary, type Dataset, type Input, type Kernel, type Output, type Refit, type Removal, type Sample,
} from './shared';

const GRID = { xDomain: X_DOMAIN, yDomain: Y_DOMAIN, columns: 96, rows: 72 };
const GRID_POINTS = fieldPoints(GRID);
// Tighter than the default 0.001, so that a comparison of two fits shows the models and not the solver.
const TOLERANCE = 1e-5;
const MAX_ITERATIONS = 1e6;
const toRow = ({ x, y }: Sample) => [x, y];

function fit(samples: Sample[], indices: number[], holdout: Sample[], { kernel, c, gamma }: Input) {
  const train = indices.map(index => samples[index]);
  // coef0 = 1 gives the polynomial its lower powers. With the default 0 it has cubic terms only.
  const model = new SVM.SVC({ kernel, C: c, gamma, degree: 3, coef0: 1, tol: TOLERANCE, maxIter: MAX_ITERATIONS });
  model.fit(train.map(toRow), train.map(({ label }) => label));
  const values = model.decisionFunction(GRID_POINTS);
  const field = { ...GRID, values };

  // A linear decision function is w1 x + w2 y + b, so three values give w.
  const [origin, unitX, unitY] = model.decisionFunction([[0, 0], [1, 0], [0, 1]]);
  const trainValues = model.decisionFunction(train.map(toRow));
  const predictions = model.predict(holdout.map(toRow));
  const boundary: Boundary = {
    lower: contour(field, -1),
    zero: contour(field, 0),
    upper: contour(field, 1),
    positive: areaAbove(field, 0),
    support: model.getSupportVectors().map(index => indices[index]),
    marginWidth: kernel === 'linear' ? 2 / Math.hypot(unitX - origin, unitY - origin) : null,
    violations: train.filter(({ label }, index) => (label ? 1 : -1) * trainValues[index] < 0.999).length,
    holdoutAccuracy: holdout.filter(({ label }, index) => label === predictions[index]).length / holdout.length,
  };
  return { boundary, values, trainValues };
}

function removedBy(removal: Removal, support: number[], count: number) {
  if (removal === 'last') return [count - 1];
  const vectors = new Set(support);
  return Array.from({ length: count }, (_, index) => index).filter(index => vectors.has(index) === (removal === 'support'));
}

export function run(input: Input): Output {
  const samples = trainingSamples(input.dataset, input.added);
  const holdout = makeSamples(input.dataset, HOLDOUT_SIZE, 99);
  const all = samples.map((_, index) => index);
  const full = fit(samples, all, holdout, input);
  const summary = { input, count: samples.length, full: full.boundary };
  if (input.removal === 'none') return { ...summary, refit: null };

  const removed = removedBy(input.removal, full.boundary.support, samples.length);
  const left = all.filter(index => !removed.includes(index));
  if (new Set(left.map(index => samples[index].label)).size < 2) return { ...summary, refit: null };
  const second = fit(samples, left, holdout, input);
  const changes = full.values.flatMap((value, index) => Math.abs(value) <= 1 ? [second.values[index] - value] : []);
  // A narrow margin can fall between the grid points, but its support vectors are on it.
  left.forEach((sample, index) => {
    if (Math.abs(full.trainValues[sample]) <= 1.001) changes.push(second.trainValues[index] - full.trainValues[sample]);
  });
  const largestChange = Math.max(0, ...changes.map(Math.abs));
  const refit: Refit = {
    ...second.boundary,
    removed,
    largestChange,
    interceptOnly: Math.max(...changes) - Math.min(...changes) < 0.05 * largestChange,
    changedArea: full.values.filter((value, index) => value > 0 !== second.values[index] > 0).length / full.values.length,
  };
  return { ...summary, refit };
}

export function smokeInputs(_id: string): Input[] {
  const inputs: Input[] = [];
  for (const dataset of Object.keys(datasetNames) as Dataset[]) {
    for (const kernel of Object.keys(kernelNames) as Kernel[]) {
      const cs = cValues(kernel);
      const gammas = gammaValues(kernel);
      const largestGamma = gammas[gammas.length - 1];
      for (const gamma of kernel === 'linear' ? [1] : [gammas[0], Math.min(1, largestGamma), largestGamma]) {
        for (const c of [1, cs[0], cs[cs.length - 1]]) inputs.push({ dataset, added: [], kernel, c, gamma, removal: 'others' });
      }
      const added: Sample[] = [{ x: 1.5, y: 1, label: 0 }, { x: -3.5, y: -2.5, label: 0 }];
      for (const removal of ['none', 'support', 'last'] as const) {
        inputs.push({ dataset, added, kernel, c: 1, gamma: Math.min(1, largestGamma), removal });
      }
    }
  }
  return inputs;
}
