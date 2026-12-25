import { createRandom, normal, type Random } from '../../data';

/** The two spans have the ratio of the plot area, so a round cluster looks round. */
export const X_DOMAIN = [-6.5, 6.5] as const;
export const Y_DOMAIN = [-4, 4] as const;

export const covarianceNames = {
  full: 'full: any ellipse',
  tied: 'tied: one shared ellipse',
  diag: 'diag: no tilt',
  spherical: 'spherical: circles',
} as const;
export const shapeNames = {
  tilted: 'Each its own tilt',
  parallel: 'Same tilt and size',
  axis: 'Stretched along an axis',
  round: 'Round, different sizes',
} as const;
export const priorNames = {
  dirichletProcess: 'dirichletProcess',
  dirichletDistribution: 'dirichletDistribution',
} as const;
export const differenceNames = {
  stretched: 'Stretched',
  unequal: 'Unequal in size',
} as const;

export type CovarianceType = keyof typeof covarianceNames;
export type Shape = keyof typeof shapeNames;
export type Prior = keyof typeof priorNames;
export type Difference = keyof typeof differenceNames;
export type Sample = { x: number; y: number; group: number };

export const MAX_COMPONENTS = 6;
/** Below this probability of its best component, a point counts as shared between components. */
export const SURE = 0.9;
/** Ellipses of components below this weight are left out. */
export const SMALL = 0.01;
/** An ellipse of this radius holds 95% of a two-dimensional Gaussian. */
export const RADIUS = Math.sqrt(-2 * Math.log(0.05));

export type Component = { weight: number; mean: number[]; covariance: number[][] };

export type SelectInput = { kind: 'select'; shape: Shape; seed: number };
export type SelectFit = {
  type: CovarianceType;
  count: number;
  bic: number;
  aic: number;
  components: Component[];
  labels: number[];
  /** Probability of the most likely component, per sample. */
  confidence: number[];
};
/** Every covariance type with 1 to MAX_COMPONENTS components, so that the controls only pick a fit. */
export type SelectOutput = { samples: Sample[]; fits: SelectFit[] };

export type PruneInput = { kind: 'prune'; count: number; prior: Prior; concentration: number; seed: number };
/**
 * Components are sorted by weight. `points` counts the samples whose most likely component it is:
 * a high concentration gives even a component without any samples a large weight.
 */
export type PruneFit = { components: Component[]; points: number[]; labels: number[]; agreement: number };
export type PruneOutput = { samples: Sample[]; bayesian: PruneFit; plain: PruneFit };

export type CompareInput = { kind: 'compare'; difference: Difference; ratio: number; seed: number };
export type CompareOutput = {
  samples: Sample[];
  /** Clusters are renumbered to match the true groups as well as possible. */
  kmeans: { labels: number[]; centers: number[][]; agreement: number };
  mixture: { labels: number[]; memberships: number[][]; components: Component[]; agreement: number };
};
export type Input = SelectInput | PruneInput | CompareInput;

type Group = { size: number; center: [number, number]; long: number; short: number; angle: number };

const inside = ([low, high]: readonly [number, number], value: number) => value > low + 0.1 && value < high - 0.1;

/** Draws that miss the plot are drawn again, so that every fitted point is visible. */
function draw(groups: Group[], random: Random): Sample[] {
  return groups.flatMap(({ size, center, long, short, angle }, group) => {
    const turn = angle / 180 * Math.PI;
    const samples: Sample[] = [];
    while (samples.length < size) {
      const u = normal(random) * long;
      const v = normal(random) * short;
      const x = center[0] + u * Math.cos(turn) - v * Math.sin(turn);
      const y = center[1] + u * Math.sin(turn) + v * Math.cos(turn);
      if (inside(X_DOMAIN, x) && inside(Y_DOMAIN, y)) samples.push({ x, y, group });
    }
    return samples;
  });
}

const shapes: Record<Shape, Group[]> = {
  tilted: [
    { size: 60, center: [-3.2, 0.4], long: 1.3, short: 0.25, angle: 60 },
    { size: 60, center: [0, -0.4], long: 1.3, short: 0.25, angle: -55 },
    { size: 60, center: [3.2, 0.8], long: 1.3, short: 0.25, angle: 15 },
  ],
  parallel: [
    { size: 60, center: [-2.4, 0.6], long: 1.3, short: 0.3, angle: 40 },
    { size: 60, center: [0, 0], long: 1.3, short: 0.3, angle: 40 },
    { size: 60, center: [2.4, -0.6], long: 1.3, short: 0.3, angle: 40 },
  ],
  axis: [
    { size: 60, center: [-2.2, 1.8], long: 1.4, short: 0.3, angle: 0 },
    { size: 60, center: [-1.6, -1.2], long: 1.4, short: 0.45, angle: 0 },
    { size: 60, center: [2.6, 0], long: 1.2, short: 0.35, angle: 90 },
  ],
  round: [
    { size: 60, center: [-3.4, 0.8], long: 0.4, short: 0.4, angle: 0 },
    { size: 60, center: [-0.8, -1.2], long: 0.65, short: 0.65, angle: 0 },
    { size: 60, center: [2.8, 0.4], long: 1.05, short: 1.05, angle: 0 },
  ],
};

export const makeShape = (shape: Shape, seed: number) => draw(shapes[shape], createRandom(seed));

/** Three well separated groups of different shape: the count that a surplus of components should shrink to. */
export const PRUNE_GROUPS = 3;
export const makePruneSamples = (seed: number) => draw([
  { size: 90, center: [-3, 0.8], long: 1, short: 0.5, angle: 35 },
  { size: 60, center: [0.8, -1.6], long: 0.9, short: 0.45, angle: -10 },
  { size: 50, center: [3.4, 1.2], long: 0.6, short: 0.6, angle: 0 },
], createRandom(seed));

/** `ratio` 1 gives round groups of equal spread; a higher ratio stretches all of them, or widens one of them. */
export function makeComparison(difference: Difference, ratio: number, seed: number) {
  const groups: Group[] = difference === 'stretched'
    ? [[-1, 1.5], [0, 0], [1, -1.5]].map(([x, y]) => ({ size: 80, center: [x, y], long: 0.35 * ratio, short: 0.35, angle: 20 }))
    : [
      { size: 140, center: [-1.5, 0], long: 0.33 * ratio, short: 0.33 * ratio, angle: 0 },
      { size: 40, center: [2.6, 1.2], long: 0.33, short: 0.33, angle: 0 },
      { size: 40, center: [2.6, -1.2], long: 0.33, short: 0.33, angle: 0 },
    ];
  return draw(groups, createRandom(seed));
}
