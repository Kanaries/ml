import { createRandom, normal } from '../../data';
import { euclidean } from '../manifold/measures';
import { makeSheet, type Edge, type Points } from '../manifold/shared';

export type { Edge, Points };

export const datasetNames = {
  roll: 'Swiss roll',
  curve: 'S-curve',
  rings: 'Two linked rings',
  groups: 'Four separate groups',
} as const;
export const methodNames = {
  pca: 'PCA',
  mds: 'Classical MDS',
  isomap: 'Isomap',
  lle: 'LLE',
  spectral: 'Spectral embedding',
  tsne: 't-SNE',
} as const;

export type Dataset = keyof typeof datasetNames;
export type Method = keyof typeof methodNames;

export const NEIGHBORS = { min: 4, max: 20, initial: 5 };
export const PERPLEXITY = { min: 2, max: 40, initial: 10 };
/** Nearest samples that the two neighborhood scores look at. */
export const SCORED_NEIGHBORS = 5;

export type Input = { dataset: Dataset; neighbors: number; perplexity: number };
export type Score = {
  trust: number;
  /** Share of the nearest samples in 3D that are also among the nearest on the map. */
  kept: number;
  /** Correlation of the distances on the map with the true ones. */
  distances: number;
};
export type Output = {
  /** The settings behind this result, which can be older than the controls. */
  dataset: Dataset;
  neighbors: number;
  perplexity: number;
  maps: Record<Method, Points>;
  scores: Record<Method, Score>;
  edges: Edge[];
  /** Edges between two layers of a sheet, or between two rings or groups. */
  jumps: Edge[];
  pieces: number;
};

export type Data = {
  X: Points;
  /** The sheet laid flat: position along it and height. */
  flat: Points | null;
  group: number[] | null;
  labels: { sample: number; text: string }[];
};

const SHEET_SIZE = 140;
const RING_SIZES = [70, 50];
const GROUP_SIZE = 30;
/** Groups 1 and 2 are close, group 3 is wide, and group 4 is far away. */
const CENTERS = [[0, 0, 0], [7, 0, 0], [0, 10, 0], [0, 0, -30]];
const SPREADS = [0.8, 0.8, 2.4, 0.8];

function makeRings(): Data {
  const random = createRandom(5);
  const X: Points = [];
  const group: number[] = [];
  RING_SIZES.forEach((size, ring) => {
    for (let index = 0; index < size; index++) {
      const angle = index / size * 2 * Math.PI;
      const place = ring === 0 ? [10 * Math.cos(angle), 0, 10 * Math.sin(angle)] : [10 + 7 * Math.cos(angle), 7 * Math.sin(angle), 0];
      X.push(place.map(value => value + 0.2 * normal(random)));
      group.push(ring);
    }
  });
  return { X, flat: null, group, labels: [{ sample: RING_SIZES[0] / 2, text: '1' }, { sample: RING_SIZES[0], text: '2' }] };
}

function makeGroups(): Data {
  const random = createRandom(4);
  const X: Points = [];
  const group: number[] = [];
  const labels: Data['labels'] = [];
  CENTERS.forEach((center, label) => {
    for (let index = 0; index < GROUP_SIZE; index++) {
      X.push(center.map(value => value + SPREADS[label] * normal(random)));
      group.push(label);
    }
    const members = X.map((_, index) => index).slice(-GROUP_SIZE);
    const offset = (index: number) => euclidean(X[index], center);
    labels.push({ sample: members.reduce((best, index) => offset(index) < offset(best) ? index : best), text: String(label + 1) });
  });
  return { X, flat: null, group, labels };
}

export function makeData(dataset: Dataset): Data {
  if (dataset === 'rings') return makeRings();
  if (dataset === 'groups') return makeGroups();
  return { ...makeSheet(dataset, SHEET_SIZE), group: null, labels: [] };
}

/** The distance that a good map keeps, or null for two samples without one. */
export function trueDistance(dataset: Dataset, { X, flat, group }: Data, a: number, b: number) {
  if (flat) return euclidean(flat[a], flat[b]);
  if (dataset === 'groups') return euclidean(X[a], X[b]);
  if (group![a] !== group![b]) return null;
  // The shorter way around the ring.
  const share = Math.abs(a - b) / RING_SIZES[group![a]];
  return Math.min(share, 1 - share) * 2 * Math.PI * (group![a] === 0 ? 10 : 7);
}
