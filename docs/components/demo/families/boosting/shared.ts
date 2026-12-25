import { createRandom, normal, type Random } from '../../data';

export const modelNames = {
  gradientBoosting: 'GradientBoostingRegressor',
  xgboost: 'XGBoostRegressor',
} as const;
export type Model = keyof typeof modelNames;

/** The most trees that the demo adds. Round r is the model with `nEstimators: r`. */
export const ROUNDS = 100;
/** Training and holdout observations have x below DATA_END. The plot continues to X_DOMAIN[1]. */
export const X_DOMAIN = [0, 12] as const;
export const DATA_END = 10;
export const NOISE_LEVEL = 0.5;
export const TRAINING_SIZE = 50;
export const HOLDOUT_SIZE = 150;
/** Width of one step of the plotted prediction. */
export const CELL = 0.05;
export const GRID = Array.from({ length: Math.round((X_DOMAIN[1] - X_DOMAIN[0]) / CELL) }, (_, index) => X_DOMAIN[0] + (index + 0.5) * CELL);

export type Input = { model: Model; learningRate: number; maxDepth: number; lambda: number; seed: number };
export const DEFAULTS: Input = { model: 'gradientBoosting', learningRate: 0.3, maxDepth: 3, lambda: 1, seed: 3 };
export type Point = { x: number; y: number };
export type Round = {
  /** Ensemble prediction on GRID. */
  prediction: number[];
  /** Training target minus ensemble prediction, in the order of `training`. */
  residuals: number[];
  trainingError: number;
  holdoutError: number;
  /** The tree added in this round, before the learning rate. Null in round 0, which has no tree. */
  tree: { values: number[]; leafValues: number; largest: number } | null;
};
export type Output = {
  training: Point[];
  holdout: Point[];
  /** The learning rate of this result. The control can already show the next one. */
  learningRate: number;
  /** Index r holds the ensemble of r trees, so the length is ROUNDS + 1. */
  rounds: Round[];
  /** Number of trees with the lowest holdout error. */
  best: number;
};

/** A wave with a jump at x = 6. The jump suits trees, the wave does not. */
export const truth = (x: number) => 2 + 1.5 * Math.sin(0.9 * x) + (x > 6 ? 1.5 : 0);

export function makeData(seed: number): Pick<Output, 'training' | 'holdout'> {
  const random = createRandom(seed);
  const draw = (size: number, source: Random) => Array.from({ length: size }, (): Point => {
    const x = DATA_END * source();
    return { x, y: truth(x) + NOISE_LEVEL * normal(source) };
  });
  return { training: draw(TRAINING_SIZE, random), holdout: draw(HOLDOUT_SIZE, random) };
}
