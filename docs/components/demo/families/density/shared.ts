import { createRandom, normal } from '../../data';

// Both axes use 63 units of the plot per unit of data, so a circle of radius eps is drawn as a circle.
export const X_DOMAIN = [-4, 4] as const;
export const Y_DOMAIN = [-3, 3] as const;
export const PLOT_HEIGHT = 428;
export const EPS_RANGE = { min: 0.1, max: 1.5, step: 0.02 } as const;
export const MIN_SAMPLES_RANGE = { min: 2, max: 20 } as const;
export const DEFAULT_MIN_SAMPLES = 5;
export const MIN_CLUSTER_SIZE = 10;

export const datasetNames = {
  moons: 'Two moons',
  rings: 'Two rings',
  blobs: 'Three round groups',
  density: 'Uneven density',
} as const;
export const modelNames = { dbscan: 'DBScan', kmeans: 'KMeans', hdbscan: 'HDBScan' } as const;

export type Dataset = keyof typeof datasetNames;
export type Model = keyof typeof modelNames;
/** `group` is the planted group, -1 for planted background, null for a point the reader added. */
export type Sample = { x: number; y: number; group: number | null };
export const DEFAULT_EPS = 0.44;
export const GROUPS: Record<Dataset, number> = { moons: 2, rings: 2, blobs: 3, density: 3 };

export type DensityInput = { samples: Sample[]; groups: number; eps: number; minSamples: number };
export type Role = 'core' | 'border' | 'noise';
export type Step = {
  /** The point whose neighborhood is searched in this step. */
  point: number;
  /** Cluster that is being built, or -1 when the point was marked as noise. */
  cluster: number;
  /** The point was picked from the unvisited ones and starts a new cluster. */
  seed: boolean;
  /** Points that receive the label `cluster` in this step. */
  joined: number[];
};
export type Labeling = {
  labels: number[];
  clusters: number;
  noise: number;
  /** Adjusted Rand index over the points of the planted groups. A point left as noise counts as a group of one. */
  score: number;
  /** One point per cluster that carries its number in the plot. */
  anchors: number[];
};
export type DensityOutput = {
  /** The input that produced this output, so that the plot never mixes two states. */
  samples: Sample[];
  groups: number;
  eps: number;
  minSamples: number;
  models: Record<Model, Labeling>;
  roles: Role[];
  /** Points within eps of each point, the point itself included. */
  neighbors: number[];
  steps: Step[];
  /** Labels on which the replayed steps and `DBScan.fitPredict` agree. */
  agreeing: number;
  /** Distance to the minSamples-th nearest point, counting the point itself, in ascending order. */
  kDistances: number[];
  /** The distance where that curve bends away from its flat part: the point farthest below the line between its ends. */
  bend: number;
};

const BACKGROUND = 12;

export function makeSamples(dataset: Dataset, seed = 7): Sample[] {
  const random = createRandom(seed);
  const samples: Sample[] = [];
  const add = (x: number, y: number, group: number) => samples.push({ x, y, group });
  const blob = (count: number, x: number, y: number, spread: number, group: number) => {
    for (let i = 0; i < count; i++) add(x + normal(random) * spread, y + normal(random) * spread, group);
  };
  if (dataset === 'moons') {
    for (let i = 0; i < 180; i++) {
      const group = i % 2;
      const angle = (Math.floor(i / 2) + random()) / 90 * Math.PI;
      const x = group ? 1 - Math.cos(angle) : Math.cos(angle);
      const y = group ? 0.5 - Math.sin(angle) : Math.sin(angle);
      add((x - 0.5) * 2.1 + normal(random) * 0.15, (y - 0.25) * 2.1 + normal(random) * 0.15, group);
    }
  } else if (dataset === 'rings') {
    for (let i = 0; i < 180; i++) {
      const group = i < 130 ? 0 : 1;
      const angle = (group ? (i - 130 + random()) / 50 : (i + random()) / 130) * 2 * Math.PI;
      const radius = (group ? 0.9 : 2.2) + normal(random) * 0.12;
      add(radius * Math.cos(angle), radius * Math.sin(angle), group);
    }
  } else if (dataset === 'blobs') {
    blob(60, -2.1, -1, 0.42, 0);
    blob(60, 1.9, -1.1, 0.42, 1);
    blob(60, 0.1, 1.4, 0.42, 2);
  } else {
    blob(50, -2.6, 0.45, 0.13, 0);
    blob(50, -2.1, -0.35, 0.13, 1);
    blob(70, 1.5, 0, 0.75, 2);
  }
  // Uniform background, kept away from the groups so that it is planted noise and not a member by chance.
  const grouped = samples.slice();
  while (samples.length < grouped.length + BACKGROUND) {
    const x = -3.9 + random() * 7.8;
    const y = -2.9 + random() * 5.8;
    if (grouped.every(point => Math.hypot(point.x - x, point.y - y) > 0.6)) add(x, y, -1);
  }
  return samples;
}
