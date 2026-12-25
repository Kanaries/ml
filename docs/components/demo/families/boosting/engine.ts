import { Ensemble } from '@kanaries/ml';
import { DEFAULTS, GRID, makeData, ROUNDS, type Input, type Output, type Point, type Round } from './shared';

function rmse(points: Point[], prediction: number[]) {
  return Math.sqrt(points.reduce((sum, { y }, index) => sum + (y - prediction[index]) ** 2, 0) / points.length);
}

export function run({ model, learningRate, maxDepth, lambda, seed }: Input): Output {
  const { training, holdout } = makeData(seed);
  const X = training.map(({ x }) => [x]);
  const y = training.map(point => point.y);
  const query = [...GRID, ...training.map(({ x }) => x), ...holdout.map(({ x }) => x)].map(x => [x]);

  function create(nEstimators: number) {
    const props = { nEstimators, learningRate, maxDepth, randomState: 7 };
    return model === 'xgboost'
      ? new Ensemble.XGBoostRegressor({ ...props, lambda })
      : new Ensemble.GradientBoostingRegressor(props);
  }

  // Both models start from a constant: the mean of the targets, or baseScore.
  const start = model === 'xgboost'
    ? create(1).getParams().baseScore as number
    : y.reduce((sum, value) => sum + value, 0) / y.length;

  const rounds: Round[] = [];
  let previous = query.map(() => start);
  for (let round = 0; round <= ROUNDS; round++) {
    let current = previous;
    if (round > 0) {
      // The library has no staged predictions. A fit with one more round repeats the earlier trees and adds one.
      const ensemble = create(round);
      ensemble.fit(X, y);
      current = ensemble.predict(query);
    }
    const fitted = current.slice(GRID.length, GRID.length + training.length);
    let tree: Round['tree'] = null;
    if (round > 0) {
      const added = current.map((value, index) => (value - previous[index]) / learningRate);
      // Every leaf holds a training observation, so these are all the leaves.
      const atTraining = added.slice(GRID.length, GRID.length + training.length);
      tree = {
        values: added.slice(0, GRID.length),
        leafValues: new Set(atTraining.map(value => Math.round(value * 1e9))).size,
        largest: Math.max(...atTraining.map(Math.abs)),
      };
    }
    rounds.push({
      prediction: current.slice(0, GRID.length),
      residuals: y.map((value, index) => value - fitted[index]),
      trainingError: rmse(training, fitted),
      holdoutError: rmse(holdout, current.slice(GRID.length + training.length)),
      tree,
    });
    previous = current;
  }
  const best = rounds.reduce((lowest, round, index) => round.holdoutError < rounds[lowest].holdoutError ? index : lowest, 0);
  return { training, holdout, learningRate, rounds, best };
}

export function smokeInputs(_id: string): Input[] {
  const initial = DEFAULTS;
  const xgboost: Input = { ...initial, model: 'xgboost' };
  return [
    initial,
    { ...initial, learningRate: 0.05 },
    { ...initial, learningRate: 1 },
    { ...initial, maxDepth: 1 },
    { ...initial, maxDepth: 6 },
    { ...initial, learningRate: 1, maxDepth: 6 },
    { ...initial, seed: 4 },
    xgboost,
    { ...xgboost, lambda: 0 },
    { ...xgboost, lambda: 20 },
    { ...xgboost, learningRate: 0.05, lambda: 20 },
    { ...xgboost, learningRate: 1, maxDepth: 6, lambda: 0 },
    { ...xgboost, maxDepth: 1 },
  ];
}
