import { createRandom, normal } from '../../data';

export const sheetNames = { roll: 'Swiss roll', curve: 'S-curve' } as const;
export const bandNames = { narrow: 'Narrow gap', wide: 'Wide gap' } as const;
export const graphNames = { rings: 'Ring inside a ring', links: 'Two linked rings (3D)', moons: 'Two half moons' } as const;
export const mapDataNames = { ...sheetNames, clusters: 'Five groups (10D)' } as const;
export const distanceNames = {
  straight: 'Straight line',
  manhattan: 'Manhattan',
  surface: 'Along the sheet',
} as const;
export const groupDataNames = { groups: 'Five groups', noise: 'One cloud, no groups' } as const;

export type SheetShape = keyof typeof sheetNames;
export type BandShape = keyof typeof bandNames;
export type GraphShape = keyof typeof graphNames;
export type MapData = keyof typeof mapDataNames;
export type Distance = keyof typeof distanceNames;
export type GroupData = keyof typeof groupDataNames;

/** Values of nIter that the t-SNE demo steps through. */
export const ITERATIONS = [10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500] as const;
/** Neighbor counts of the LLE chart. */
export const SWEEP = [5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 25] as const;
export const REGULARIZATION = ['0.001', '0.01', '0.1'] as const;
export const GROUPS = 5;
/** Neighbors that the trustworthiness score looks at. */
export const TRUST_NEIGHBORS = 5;

/** Pairs of sample indices. */
export type Edge = [number, number];
export type Points = number[][];

export type IsomapInput = { kind: 'isomap'; shape: SheetShape; neighbors: number; noise: number };
export type IsomapOutput = {
  X: Points;
  /** The sheet laid flat: position along it and height. */
  flat: Points;
  isomap: Points;
  pca: Points;
  edges: Edge[];
  /** Edges that jump between two layers of the sheet. */
  shortcuts: Edge[];
  /** Pieces of the neighbor graph before Isomap joins them. */
  pieces: number;
  /** Absolute correlation of the first axis with the position along the sheet. */
  correlation: { isomap: number; pca: number };
};
export type LleInput = { kind: 'lle'; shape: BandShape; neighbors: number; reg: number };
export type LleOutput = {
  X: Points;
  flat: Points;
  lle: Points;
  pca: Points;
  edges: Edge[];
  shortcuts: Edge[];
  /** Neighbors of each sample, nearest first. */
  neighbors: number[][];
  /** R² of the position along the band, predicted linearly from both coordinates of the map. */
  explained: { lle: number; pca: number };
  sweep: { neighbors: number; lle: number; isomap: number }[];
};
export type MdsInput = { kind: 'mds'; data: MapData; distance: Distance; components: number };
export type MdsOutput = {
  /** 3D coordinates to draw. For the 10-dimensional groups these are the first three principal components. */
  view: Points;
  position: number[];
  group: number[] | null;
  components: number;
  /** The first two coordinates of the map. */
  mds: Points;
  /** One entry per pair of samples. */
  pairs: { given: number[]; map: number[] };
  stress: { mds: number; pca: number };
};
export type SpectralInput = { kind: 'spectral'; shape: GraphShape; neighbors: number; noise: number };
export type SpectralOutput = {
  shape: GraphShape;
  X: Points;
  group: number[];
  embedding: Points;
  edges: Edge[];
  /** Edges between the two shapes. */
  bridges: Edge[];
  components: number;
  /** Largest share of samples that one cut on a single axis assigns to the right shape. */
  cut: { spectral: number; pca: number };
  /** Share of samples in the larger shape: the score of a cut that separates nothing. */
  largest: number;
};
export type TsneInput = { kind: 'tsne'; data: GroupData; perplexity: number; iterations: number };
export type TsneOutput = {
  data: GroupData;
  iterations: number;
  group: number[];
  pca: Points;
  tsne: Points;
  width: number;
  trust: { tsne: number; pca: number };
  /** Share of samples whose nearest neighbor in the map is in the same group. */
  agreement: number;
  ratios: { spread: { data: number; map: number }; gap: { data: number; map: number } };
};
export type Input = IsomapInput | LleInput | MdsInput | SpectralInput | TsneInput;
export type Output = IsomapOutput | LleOutput | MdsOutput | SpectralOutput | TsneOutput;

export type Sheet = { X: Points; flat: Points };

/** Evenly spread, but not on a grid, so that no part of a sheet is sampled thinly by chance. */
function spread(index: number, size: number) {
  return [(index + 0.5) / size, (0.5 + index * 0.6180339887498949) % 1];
}

/** Length of the spiral radius = angle from its center. */
const spiralLength = (angle: number) => 0.5 * (angle * Math.sqrt(1 + angle * angle) + Math.asinh(angle));
const ROLL_START = 1.5 * Math.PI;
const ROLL_END = 4.5 * Math.PI;
const HEIGHT = 12;
const BAND_HEIGHT = 8;

function placeOnRoll(share: number) {
  const length = share * (spiralLength(ROLL_END) - spiralLength(ROLL_START));
  const target = length + spiralLength(ROLL_START);
  let angle = Math.sqrt(2 * target);
  for (let step = 0; step < 6; step++) angle -= (spiralLength(angle) - target) / Math.sqrt(1 + angle * angle);
  return { x: angle * Math.cos(angle), z: angle * Math.sin(angle), length };
}

function placeOnCurve(share: number) {
  const angle = 3 * Math.PI * (share - 0.5);
  return { x: 10 * Math.sin(angle), z: 10 * Math.sign(angle) * (Math.cos(angle) - 1), length: 30 * Math.PI * share };
}

function placeOnBand(share: number, degrees: number) {
  const angle = (share - 0.5) * degrees / 180 * Math.PI;
  // The gap points up.
  return { x: 10 * Math.sin(angle), z: -10 * Math.cos(angle), length: share * degrees / 18 * Math.PI };
}

/** A flat strip, bent in 3D. The second coordinate runs across the strip. */
export function makeSheet(shape: SheetShape | BandShape, size: number, noise = 0, seed = 3): Sheet {
  const random = createRandom(seed);
  const height = shape in bandNames ? BAND_HEIGHT : HEIGHT;
  const X: Points = [];
  const flat: Points = [];
  for (let index = 0; index < size; index++) {
    const [share, side] = spread(index, size);
    const { x, z, length } = shape === 'roll' ? placeOnRoll(share)
      : shape === 'curve' ? placeOnCurve(share) : placeOnBand(share, shape === 'narrow' ? 310 : 270);
    X.push([x, height * side, z].map(value => value + noise * normal(random)));
    flat.push([length, height * side]);
  }
  return { X, flat };
}

/** Two shapes that no straight cut separates. */
export function makeGraphData(shape: GraphShape, noise: number, seed = 5): { X: Points; group: number[] } {
  const random = createRandom(seed);
  const X: Points = [];
  const group: number[] = [];
  const add = (label: number, size: number, place: (share: number) => number[]) => {
    for (let index = 0; index < size; index++) {
      X.push(place(index / size).map((value, axis) => shape !== 'links' && axis === 1 ? 0 : value + noise * normal(random)));
      group.push(label);
    }
  };
  const circle = (share: number) => [Math.cos(2 * Math.PI * share), Math.sin(2 * Math.PI * share)];
  if (shape === 'rings') {
    add(0, 35, share => { const [x, z] = circle(share); return [x, 0, z]; });
    add(1, 75, share => { const [x, z] = circle(share); return [2.2 * x, 0, 2.2 * z]; });
  } else if (shape === 'links') {
    add(0, 55, share => { const [x, z] = circle(share); return [1.5 * x - 0.75, 0, 1.5 * z]; });
    add(1, 55, share => { const [x, y] = circle(share); return [1.5 * x + 0.75, 1.5 * y, 0]; });
  } else {
    add(0, 55, share => { const [x, z] = circle(share / 2); return [1.6 * x - 0.8, 0, 1.6 * z - 0.35]; });
    add(1, 55, share => { const [x, z] = circle(share / 2); return [0.8 - 1.6 * x, 0, 0.35 - 1.6 * z]; });
  }
  return { X, group };
}

const FEATURES = 10;
const GROUP_SIZE = 20;
/** Groups 1 and 2 are close, group 5 is far away, and group 4 is wide. */
const CENTERS = [[0, 0, 0], [4, 0, 0], [0, 9, 0], [0, 0, 10], [-28, 0, 0]];
const SPREADS = [0.5, 0.5, 0.5, 2, 0.5];

export function makeGroups(data: GroupData, seed = 4): { X: Points; group: number[] } {
  const random = createRandom(seed);
  const X: Points = [];
  const group: number[] = [];
  for (let label = 0; label < GROUPS; label++) {
    for (let index = 0; index < GROUP_SIZE; index++) {
      const row = Array.from({ length: FEATURES }, () => normal(random));
      X.push(data === 'noise' ? row : row.map((value, axis) => (CENTERS[label][axis] ?? 0) + SPREADS[label] * value));
      group.push(data === 'noise' ? 0 : label);
    }
  }
  return { X, group };
}
