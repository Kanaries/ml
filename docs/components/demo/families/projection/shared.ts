import { createRandom, normal, type Random } from '../../data';

// Kernel PCA

export const SHAPE_DOMAIN = [-1.7, 1.7] as const;
export const shapeNames = {
  circles: 'Concentric circles',
  moons: 'Two moons',
  blobs: 'Two blobs',
} as const;
export const kernelNames = { rbf: 'RBF', poly: 'Poly, degree 2', linear: 'Linear' } as const;
export type Shape = keyof typeof shapeNames;
export type Kernel = keyof typeof kernelNames;
export type ShapeSample = { x: number; y: number; group: 0 | 1 };

export type KernelInput = { kind: 'kernel'; samples: ShapeSample[]; kernel: Kernel; gamma: number };
/** The best single threshold on a one-dimensional score, and the group on its upper side. */
export type Cut = { at: number; upper: 0 | 1; accuracy: number };
export type KernelOutput = {
  /** Scores on the first two components, one row per sample. */
  linear: number[][];
  kernel: number[][];
  linearCut: Cut;
  kernelCut: Cut;
  columns: number;
  rows: number;
  /** The group that the cut on kernel component 1 assigns to each cell of the original plane. */
  grid: number[];
};

const PER_GROUP = 60;

export function makeShape(shape: Shape, noise: number, seed: number): ShapeSample[] {
  const random = createRandom(seed);
  return Array.from({ length: PER_GROUP * 2 }, (_, index): ShapeSample => {
    const group = index < PER_GROUP ? 0 : 1;
    const turn = random();
    const dx = normal(random) * noise;
    const dy = normal(random) * noise;
    if (shape === 'circles') {
      const radius = group ? 0.4 : 1.15;
      return { x: radius * Math.cos(turn * 2 * Math.PI) + dx, y: radius * Math.sin(turn * 2 * Math.PI) + dy, group };
    }
    if (shape === 'moons') {
      const angle = turn * Math.PI;
      return group
        ? { x: 0.45 - 0.9 * Math.cos(angle) + dx, y: 0.25 - 0.9 * Math.sin(angle) + dy, group }
        : { x: -0.45 + 0.9 * Math.cos(angle) + dx, y: -0.25 + 0.9 * Math.sin(angle) + dy, group };
    }
    const side = group ? 0.75 : -0.75;
    return { x: side + normal(random) * 0.2 + dx, y: side * 0.5 + normal(random) * 0.2 + dy, group };
  });
}

// Incremental PCA

export const STREAM_DOMAIN = [-3.6, 3.6] as const;
export const STREAM_SIZE = 120;
export const orderNames = { sorted: 'Sorted by feature 1', shuffled: 'Shuffled' } as const;
export type Order = keyof typeof orderNames;
export type StreamInput = { kind: 'stream'; order: Order; batchSize: number; components: number; seed: number };
export type StreamStep = {
  seen: number;
  mean: number[];
  axes: number[][];
  /** Variance along each axis. */
  variance: number[];
  /** Degrees between the first axis and the first axis of PCA on all rows. */
  angle: number;
  /** The same angle for a PCA of this batch alone. */
  batchAngle: number;
};
export type StreamOutput = { samples: number[][]; steps: StreamStep[]; full: { mean: number[]; axes: number[][]; variance: number[] } };

// Sparse PCA

export const GROUPS = ['A', 'A', 'A', 'B', 'B', 'C', 'C', 'C'];
export const VARIABLES = ['A1', 'A2', 'A3', 'B1', 'B2', 'C1', 'C2', 'C3'];
export type SparseInput = { kind: 'sparse'; alpha: number; link: number; seed: number };
export type Loadings = {
  components: number[][];
  zeros: number;
  /** Components whose nonzero loadings all belong to one group. */
  pure: number;
  /** Share of the total variance inside the subspace of the components. */
  variance: number;
};
export type SparseOutput = { pca: Loadings; sparse: Loadings | null; failure: string | null };

// Truncated SVD

export const matrixNames = { picture: 'Picture (18 by 24)', terms: 'Word counts (6 by 8)', noise: 'Random noise (18 by 24)' } as const;
export type MatrixName = keyof typeof matrixNames;
export const TERMS = ['ship', 'boat', 'ocean', 'sail', 'flour', 'oven', 'bread', 'yeast'];
/** One row per document: three about the sea, three about baking. */
const COUNTS = [
  [3, 2, 2, 1, 0, 0, 0, 0],
  [0, 3, 2, 2, 0, 0, 0, 0],
  [2, 1, 3, 1, 0, 0, 1, 0],
  [0, 0, 0, 0, 3, 2, 3, 2],
  [0, 0, 0, 0, 2, 2, 2, 0],
  [0, 0, 1, 0, 2, 1, 3, 2],
];
/** Document 2 never uses "ship", and document 5 never uses "yeast". */
export const MISSING_WORDS = [{ document: 1, term: 0 }, { document: 4, term: 7 }];

export type SvdInput = { kind: 'svd'; matrix: MatrixName; components: number };
export type SvdOutput = {
  original: number[][];
  rebuilt: number[][];
  /** Relative Frobenius error with 1, 2, ... components. */
  errors: number[];
  explained: number;
};

export function maxRank(matrix: MatrixName) {
  return matrix === 'terms' ? 6 : 18;
}

export function makeMatrix(matrix: MatrixName): number[][] {
  if (matrix === 'terms') return COUNTS;
  const random = createRandom(11);
  return Array.from({ length: 18 }, (_, row) => Array.from({ length: 24 }, (_, column) => {
    if (matrix === 'noise') return random();
    if (Math.hypot(row - 4, column - 5) < 2.7) return 1;
    // A house with a door and a window, on a hill, under a sky that gets lighter toward the horizon.
    if (row >= 9 && row < 15 && column >= 13 && column < 21) {
      const door = row >= 12 && column >= 15 && column < 17;
      const pane = row >= 10 && row < 12 && column >= 18 && column < 20;
      return door ? 0.05 : pane ? 0.95 : 0.65;
    }
    if (row >= 5 && row < 9 && Math.abs(column - 16.5) < row - 3.6) return 0.85;
    if (row >= 13 + 1.6 * Math.sin(column / 3.5)) return 0.4;
    return 0.08 + row * 0.012;
  }));
}

// Factor analysis

export const SENSOR_LOADINGS = [0.9, 0.8, 0.7, 0.8, 0.6, 0.5];
export const SENSOR_NOISE = [0.2, 0.3, 0.4, 0.25, 0.35];
export type FactorInput = { kind: 'factor'; noise: number; size: number; seed: number };
export type FactorFit = {
  loadings: number[];
  noise: number[];
  /** Absolute correlation between the scores and the hidden signal. */
  correlation: number;
};
export type FactorOutput = { trueNoise: number[]; factor: FactorFit; pca: FactorFit };

// FastICA

export const SIGNAL_LENGTH = 200;
export const SIGNAL_REPEATS = 10;
export const sourceNames = {
  waves: 'Three waveforms',
  mixed: 'Two waves, one noise',
  gaussian: 'Three Gaussian noises',
} as const;
export type SourceSet = keyof typeof sourceNames;
export type SignalInput = { kind: 'signal'; sources: SourceSet; noise: number; seed: number };
/** Signals matched to the sources: `signals[i]` belongs to source i, with the sign that fits it. */
export type Recovered = { signals: number[][]; correlations: number[] };
export type SignalOutput = {
  sources: number[][];
  mixtures: number[][];
  ica: Recovered;
  pca: Recovered;
  /** The correlation of the worst recovered source, averaged over SIGNAL_REPEATS samples. */
  lowest: { ica: number; pca: number; /** A random rotation of the whitened recordings. */ chance: number };
};

// NMF

export const IMAGE_SIDE = 6;
export const IMAGE_COUNT = 80;
/** Rows and columns that a picture may contain. Bars add up where they cross. */
export const BARS = Array.from({ length: IMAGE_SIDE }, (_, index) => {
  const horizontal = index < IMAGE_SIDE / 2;
  const at = horizontal ? index * 2 : (index - IMAGE_SIDE / 2) * 2 + 1;
  return Array.from({ length: IMAGE_SIDE ** 2 }, (_, pixel) =>
    Number((horizontal ? Math.floor(pixel / IMAGE_SIDE) : pixel % IMAGE_SIDE) === at));
});
export type PartsInput = { kind: 'parts'; components: number; noise: number; seed: number };
export type Parts = {
  /** Each part is scaled so that its strongest pixel is 1 or -1; `weights[image][part]` makes up for it. */
  parts: number[][];
  weights: number[][];
  rebuilt: number[][];
  error: number;
  /** Bars that one of the parts matches with a cosine similarity of at least 0.95. */
  bars: number;
  negative: number;
};
export type PartsOutput = { images: number[][]; nmf: Parts; pca: Parts };

// Random projection

export const POINTS = 30;
export const FEATURES = 500;
export const projectionNames = { gaussian: 'Gaussian', sparse: 'Sparse' } as const;
export const wideNames = { dense: '500 active features', oneHot: '4 active per row' } as const;
export type Projection = keyof typeof projectionNames;
export type WideData = keyof typeof wideNames;
export type DistanceInput = { kind: 'distance'; projection: Projection; data: WideData; components: number; eps: number; seed: number };
export type DistanceOutput = {
  /** Distance of every pair before and after the projection. */
  pairs: { before: number; after: number }[];
  /** Pairs whose squared distance changes by at most a factor of 1 ± eps. */
  within: number;
  worst: number;
  /** Components that nComponents: 'auto' chooses for this eps and number of rows. */
  auto: number;
  nonzero: number;
  curve: { components: number; gaussian: number; sparse: number }[];
};

export type Input = KernelInput | StreamInput | SparseInput | SvdInput | FactorInput | SignalInput | PartsInput | DistanceInput;
export type Output = Result & { input: Input };
export type Result = KernelOutput | StreamOutput | SparseOutput | SvdOutput | FactorOutput | SignalOutput | PartsOutput | DistanceOutput;

export function shuffle<Item>(items: Item[], random: Random): Item[] {
  const result = items.slice();
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}
