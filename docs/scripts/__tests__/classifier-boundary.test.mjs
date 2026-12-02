import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { SVM } from '@kanaries/ml';

const { outputFiles } = await build({
  entryPoints: [fileURLToPath(new URL('../../components/playground/classifierBoundaryEngine.ts', import.meta.url))],
  bundle: true, write: false, platform: 'node', format: 'esm', mainFields: ['module', 'main'],
});
const { classifierNames, defaultBoundaryOptions, fitBoundary, makeBoundaryDataset } = await import(
  'data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64')
);

test('every classifier fits the editable point data and produces labeled holdout and grid predictions', () => {
  for (const dataset of ['blobs', 'moons', 'xor']) {
    const { train, holdout } = makeBoundaryDataset(dataset, 42);
    train.push({ x: 0.2, y: 0.3, label: 1 });
    for (const id of Object.keys(classifierNames)) {
      const result = fitBoundary(id, defaultBoundaryOptions, train, holdout);
      assert.equal(result.grid.length, result.rows * result.columns, id);
      assert.ok(result.grid.every(label => label === 0 || label === 1), id);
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
