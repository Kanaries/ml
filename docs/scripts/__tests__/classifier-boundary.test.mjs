import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as ml from '@kanaries/ml';
import { loadEngine } from './loadEngine.mjs';

const { classifierNames, defaultBoundaryOptions, fitBoundary, makeBoundaryDataset } =
  await loadEngine('components/playground/classifierBoundaryEngine.ts');
const { SVM } = process.env.KANARIES_ML_ENTRY ? await import(process.env.KANARIES_ML_ENTRY) : ml;

test('every classifier fits the editable point data and produces labeled holdout and grid predictions', () => {
  for (const dataset of ['blobs', 'moons', 'xor']) {
    const { train, holdout } = makeBoundaryDataset(dataset, 42);
    train.push({ x: 0.2, y: 0.3, label: 1 });
    for (const id of Object.keys(classifierNames)) {
      const result = fitBoundary(id, defaultBoundaryOptions, train, holdout);
      assert.equal(result.grid.length, result.rows * result.columns, id);
      // Only the radius model may leave a cell without a label.
      const labels = id === 'radiusNeighbors' ? [-1, 0, 1] : [0, 1];
      assert.ok(result.grid.every(label => labels.includes(label)), id);
      assert.equal(result.holdoutPredictions.length, holdout.length, id);
      const correct = holdout.filter((point, i) => point.label === result.holdoutPredictions[i]).length;
      assert.equal(result.holdoutAccuracy, correct / holdout.length, id);
      assert.ok(result.trainAccuracy >= 0 && result.trainAccuracy <= 1, id);
    }
  }
});

test('SVC paints the public estimator predictions with the positive y axis at the top', () => {
  const { train, holdout } = makeBoundaryDataset('moons');
  const options = { ...defaultBoundaryOptions, kernel: 'linear', c: 0.5 };
  const { grid, rows, columns } = fitBoundary('svc', options, train, holdout);
  const model = new SVM.SVC({ kernel: 'linear', C: 0.5, maxIter: 2000 });
  model.fit(train.map(({ x, y }) => [x, y]), train.map(({ label }) => label));
  const cells = [0, Math.floor(columns / 2), rows * columns - 1];
  const coordinates = cells.map(index => [
    6 * ((index % columns + 0.5) / columns) - 3,
    3 - 6 * ((Math.floor(index / columns) + 0.5) / rows),
  ]);
  assert.deepEqual(cells.map(index => grid[index]), model.predict(coordinates));
});

test('hard and soft voting paint different regions on the same seeded sample', () => {
  const { train, holdout } = makeBoundaryDataset('moons');
  const hard = fitBoundary('voting', { ...defaultBoundaryOptions, voting: 'hard' }, train, holdout);
  const soft = fitBoundary('voting', { ...defaultBoundaryOptions, voting: 'soft' }, train, holdout);
  assert.notDeepEqual(hard.grid, soft.grid);
});

const count = (values, wanted) => values.filter(value => value === wanted).length;
const changed = (a, b) => a.grid.filter((label, i) => label !== b.grid[i]).length / a.grid.length;

test('the radius classifier leaves cells and held-out points without neighbors unlabeled and counts them as errors', () => {
  const { train, holdout } = makeBoundaryDataset('moons');
  const near = fitBoundary('radiusNeighbors', { ...defaultBoundaryOptions, radius: 0.1 }, train, holdout);
  const far = fitBoundary('radiusNeighbors', { ...defaultBoundaryOptions, radius: 2 }, train, holdout);
  assert.ok(count(near.grid, -1) > count(far.grid, -1));
  const unlabeled = count(near.holdoutPredictions, -1);
  assert.ok(unlabeled > 0);
  assert.ok(near.holdoutAccuracy <= 1 - unlabeled / holdout.length);
});

test('a strong ridge penalty turns the boundary into the one between the class centers', () => {
  const { train, holdout } = makeBoundaryDataset('blobs');
  const centroid = fitBoundary('nearestCentroid', defaultBoundaryOptions, train, holdout);
  const weak = fitBoundary('ridge', { ...defaultBoundaryOptions, alphaPower: -1 }, train, holdout);
  const strong = fitBoundary('ridge', { ...defaultBoundaryOptions, alphaPower: 4 }, train, holdout);
  assert.ok(changed(weak, centroid) > 0.1);
  assert.ok(changed(strong, centroid) < 0.01);
});

test('points far on their own side pull Ridge Classifier but hardly move LinearSVC', () => {
  const { train, holdout } = makeBoundaryDataset('blobs');
  const edited = [...train, ...[2.5, 2.6, 2.7].map(x => ({ x, y: -2.5, label: 1 }))];
  const moved = id => changed(fitBoundary(id, defaultBoundaryOptions, train, holdout), fitBoundary(id, defaultBoundaryOptions, edited, holdout));
  assert.ok(moved('ridge') > 0.05);
  assert.ok(moved('linearSvc') < 0.02);
});

test('LinearSVC circles every misclassified training point and no point far on its own side', () => {
  const { train, holdout } = makeBoundaryDataset('blobs');
  const far = { x: 2.6, y: -2.5, label: 1 };
  const { ringed, trainAccuracy } = fitBoundary('linearSvc', defaultBoundaryOptions, [...train, far], holdout);
  assert.ok(!ringed.points.includes(far));
  assert.ok(ringed.points.length < train.length);
  assert.ok(ringed.points.length >= Math.round((1 - trainAccuracy) * (train.length + 1)));
});

test('the support vector share of NuSVC stays at or above nu', () => {
  const { train, holdout } = makeBoundaryDataset('moons');
  for (const nu of [0.1, 0.3, 0.5, 0.9]) {
    const { points } = fitBoundary('nuSvc', { ...defaultBoundaryOptions, nu }, train, holdout).ringed;
    assert.ok(points.length / train.length >= nu, `nu ${nu}: ${points.length} support vectors`);
  }
});

test('the Gaussian process is uncertain far from the data and the neural network is not', () => {
  const { train, holdout } = makeBoundaryDataset('moons');
  const [process, network] = ['gaussianProcess', 'mlp'].map(id => fitBoundary(id, defaultBoundaryOptions, train, holdout));
  assert.ok(count(process.uncertain, true) > 3 * count(network.uncertain, true));
});
