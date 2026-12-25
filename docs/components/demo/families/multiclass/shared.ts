import { createRandom, normal } from '../../data';

export const DOMAIN = [-4, 4] as const;
export const arrangementNames = {
  row: 'In a row',
  circle: 'Around a circle',
} as const;
export const baseNames = {
  svcLinear: 'SVC, linear kernel',
  svcRbf: 'SVC, RBF kernel',
  logistic: 'LogisticRegression',
  linearSvc: 'LinearSVC',
} as const;
export const calibratedBaseNames = {
  bayes: 'GaussianNB',
  boosting: 'HistGradientBoostingClassifier',
  svc: 'SVC (no probabilities of its own)',
} as const;
export const classNames = ['A', 'B', 'C', 'D', 'E', 'F'];

export type Arrangement = keyof typeof arrangementNames;
export type Base = keyof typeof baseNames;
export type CalibratedBase = keyof typeof calibratedBaseNames;
export type Sample = { x: number; y: number; label: number };

export type StrategyInput = { kind: 'strategy'; arrangement: Arrangement; classes: number; base: Base; spread: number };
export type StrategyResult = {
  models: number;
  /** Training rows that one binary model sees, averaged over the models. */
  rowsPerModel: number;
  /** Held-out points predicted correctly. */
  correct: number;
  grid: number[];
};
export type StrategyOutput = {
  arrangement: Arrangement;
  classes: number;
  base: Base;
  samples: Sample[];
  heldOut: number;
  columns: number;
  rows: number;
  rest: StrategyResult;
  one: StrategyResult;
  /** Held-out points by the number of one-vs-rest models that claim them. */
  claims: { none: number; one: number; several: number };
  /** False if the binary models return only labels, so that OneVsRestClassifier has no scores to compare. */
  hasScores: boolean;
  /** One-vs-rest models whose scores are nearly the same for every held-out point. */
  flat: number;
};

export type CalibrationInput = { kind: 'calibration'; base: CalibratedBase; redundant: number; size: number; seed: number };
export const calibrationNames = {
  none: 'Before calibration',
  sigmoid: 'Sigmoid',
  isotonic: 'Isotonic',
} as const;
export type Calibration = keyof typeof calibrationNames;
export type Quality = {
  brier: number;
  logLoss: number;
  accuracy: number;
  /** Points whose predicted class has a probability of at least SURE, and how many of those are right. */
  sure: number;
  sureRight: number;
};
export type CalibrationOutput = {
  heldOut: number;
  /** Scores of the probabilities that generated the labels. */
  truth: Quality;
  results: { calibration: Calibration; quality: Quality; curve: { predicted: number; observed: number; count: number }[] }[];
};
export type Input = StrategyInput | CalibrationInput;

export const SURE = 0.95;
/** Bins of the reliability diagram with fewer held-out points are left out. */
export const MIN_BIN = 20;

export function classCenter(arrangement: Arrangement, index: number, classes: number): [number, number] {
  if (arrangement === 'row') {
    const x = -3 + 6 * index / (classes - 1);
    return [x, x / 2];
  }
  const angle = Math.PI / 2 - 2 * Math.PI * index / classes;
  return [2.4 * Math.cos(angle), 2.4 * Math.sin(angle)];
}

export function makeClasses(arrangement: Arrangement, classes: number, spread: number, perClass: number, seed: number): Sample[] {
  const random = createRandom(seed);
  return Array.from({ length: perClass * classes }, (_, index) => {
    const label = index % classes;
    const [x, y] = classCenter(arrangement, label, classes);
    return { x: x + normal(random) * spread, y: y + normal(random) * spread, label };
  });
}
