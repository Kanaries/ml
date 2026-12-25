import { Decomposition, Manifold } from '@kanaries/ml';
import {
  bestCut, centroid, column, connectedPieces, correlation, distanceTable, euclidean, explainedBy, joiningEdges, manhattan, nearestFirst,
  neighborEdges, orient, pairDistances, rmsSpread, stress, trustworthiness,
} from './measures';
import {
  bandNames, distanceNames, graphNames, groupDataNames, ITERATIONS, makeGraphData, makeGroups, makeSheet, mapDataNames, SWEEP, sheetNames,
  TRUST_NEIGHBORS,
  type BandShape, type Distance, type Edge, type GraphShape, type GroupData, type Input, type IsomapInput, type IsomapOutput, type LleInput,
  type LleOutput, type MapData, type MdsInput, type MdsOutput, type Output, type Points, type Sheet, type SheetShape, type SpectralInput,
  type SpectralOutput, type TsneInput, type TsneOutput,
} from './shared';

const SHEET_SIZE = 150;
const BAND_SIZE = 60;
const MAP_SIZE = 50;
// The default of 200 is meant for more samples. This is what scikit-learn picks for fewer than 2400.
const LEARNING_RATE = 50;

const pca = (X: Points, nComponents: number) => new Decomposition.PCA({ nComponents }).fitTransform(X);

/** Edges that are much longer along the sheet than through the air. `clean` has no noise, which would also bring close samples together. */
function findShortcuts(edges: Edge[], { X: clean, flat }: Sheet) {
  return edges.filter(([a, b]) => euclidean(flat[a], flat[b]) > 2 * euclidean(clean[a], clean[b]) + 1);
}

function runIsomap({ shape, neighbors, noise }: IsomapInput): IsomapOutput {
  const { X, flat } = makeSheet(shape, SHEET_SIZE, noise);
  const position = column(flat, 0);
  const side = column(flat, 1);
  const isomap = orient(new Manifold.Isomap({ nNeighbors: neighbors, nComponents: 2 }).fitTransform(X), position, side);
  const linear = orient(pca(X, 2), position);
  const distances = distanceTable(X);
  const direct = neighborEdges(nearestFirst(distances), neighbors);
  const pieces = connectedPieces(X.length, direct);
  const edges = [...direct, ...joiningEdges(pieces, distances)];
  return {
    X, flat, isomap, pca: linear, edges, shortcuts: findShortcuts(edges, makeSheet(shape, SHEET_SIZE)), pieces: pieces.length,
    correlation: {
      isomap: Math.abs(correlation(column(isomap, 0), position)),
      pca: Math.abs(correlation(column(linear, 0), position)),
    },
  };
}

function runLle({ shape, neighbors, reg }: LleInput): LleOutput {
  const sheet = makeSheet(shape, BAND_SIZE);
  const { X, flat } = sheet;
  const position = column(flat, 0);
  const embed = (nNeighbors: number) => new Manifold.LocallyLinearEmbedding({ nNeighbors, nComponents: 2, reg, randomState: 0 }).fitTransform(X);
  const lle = orient(embed(neighbors), position);
  const linear = pca(X, 2);
  const order = nearestFirst(distanceTable(X));
  const edges = neighborEdges(order, neighbors);
  return {
    X, flat, lle, pca: linear, edges, shortcuts: findShortcuts(edges, sheet), neighbors: order.map(others => others.slice(0, neighbors)),
    explained: { lle: explainedBy(lle, position), pca: explainedBy(linear, position) },
    sweep: SWEEP.map(count => ({
      neighbors: count,
      lle: explainedBy(embed(count), position),
      isomap: explainedBy(new Manifold.Isomap({ nNeighbors: count, nComponents: 2 }).fitTransform(X), position),
    })),
  };
}

function runMds({ data, distance, components }: MdsInput): MdsOutput {
  const groups = data === 'clusters' ? makeGroups('groups') : null;
  // Every other sample of the groups keeps the plot of all pairs readable.
  const keep = (_: unknown, index: number) => index % 2 === 0;
  const sheet = data === 'clusters' ? null : makeSheet(data, MAP_SIZE);
  const X = sheet ? sheet.X : groups!.X.filter(keep);
  const table = distance === 'manhattan' ? distanceTable(X, manhattan)
    : distance === 'surface' && sheet ? distanceTable(sheet.flat) : null;
  const mds = table
    ? new Manifold.MDS({ nComponents: components, dissimilarity: 'precomputed', randomState: 0 }).fitTransform(table)
    : new Manifold.MDS({ nComponents: components, randomState: 0 }).fitTransform(X);
  const linear = pca(X, components);
  const given = table ? table.flatMap((row, index) => row.slice(index + 1)) : pairDistances(X);
  const map = pairDistances(mds);
  const shown = sheet ? orient(mds, column(sheet.flat, 0)) : mds;
  return {
    view: sheet ? X : pca(X, 3),
    position: sheet ? column(sheet.flat, 0) : X.map(() => 0),
    group: groups && groups.group.filter(keep),
    components,
    mds: shown.map(row => [row[0], row[1] ?? 0]),
    pairs: { given, map },
    stress: { mds: stress(given, map), pca: stress(given, pairDistances(linear)) },
  };
}

function runSpectral({ shape, neighbors, noise }: SpectralInput): SpectralOutput {
  const { X, group } = makeGraphData(shape, noise);
  const embedding = new Manifold.SpectralEmbedding({ nNeighbors: neighbors, nComponents: 2, randomState: 0 }).fitTransform(X);
  const edges = neighborEdges(nearestFirst(distanceTable(X)), neighbors);
  return {
    shape, X, group, embedding: orient(embedding, group), edges, bridges: edges.filter(([a, b]) => group[a] !== group[b]),
    components: connectedPieces(X.length, edges).length,
    cut: { spectral: bestCut(column(embedding, 0), group), pca: bestCut(column(pca(X, 1), 0), group) },
    largest: Math.max(...[0, 1].map(label => group.filter(value => value === label).length)) / group.length,
  };
}

function runTsne({ data, perplexity, iterations }: TsneInput): TsneOutput {
  const { X, group } = makeGroups(data);
  const tsne = new Manifold.TSNE({ nComponents: 2, perplexity, learningRate: LEARNING_RATE, nIter: iterations, randomState: 3 }).fitTransform(X);
  const linear = pca(X, 2);
  const dataOrder = nearestFirst(distanceTable(X));
  const mapOrder = nearestFirst(distanceTable(tsne));
  const members = (rows: Points, label: number) => rows.filter((_, index) => group[index] === label);
  const spread = (rows: Points) => rmsSpread(members(rows, 3)) / rmsSpread(members(rows, 0));
  const gap = (rows: Points) => {
    const [first, second, , , last] = Array.from({ length: 5 }, (_, label) => centroid(members(rows, label)));
    return euclidean(first, last) / euclidean(first, second);
  };
  const compare = (measure: (rows: Points) => number) => data === 'noise' ? { data: 1, map: 1 } : { data: measure(X), map: measure(tsne) };
  return {
    data, iterations, group, pca: linear, tsne,
    width: Math.max(...[0, 1].map(axis => Math.max(...column(tsne, axis)) - Math.min(...column(tsne, axis)))),
    trust: {
      tsne: trustworthiness(dataOrder, mapOrder, TRUST_NEIGHBORS),
      pca: trustworthiness(dataOrder, nearestFirst(distanceTable(linear)), TRUST_NEIGHBORS),
    },
    agreement: mapOrder.filter((others, index) => group[others[0]] === group[index]).length / group.length,
    ratios: { spread: compare(spread), gap: compare(gap) },
  };
}

export function run(input: IsomapInput): IsomapOutput;
export function run(input: LleInput): LleOutput;
export function run(input: MdsInput): MdsOutput;
export function run(input: SpectralInput): SpectralOutput;
export function run(input: TsneInput): TsneOutput;
export function run(input: Input): Output;
export function run(input: Input): Output {
  switch (input.kind) {
    case 'isomap': return runIsomap(input);
    case 'lle': return runLle(input);
    case 'mds': return runMds(input);
    case 'spectral': return runSpectral(input);
    case 'tsne': return runTsne(input);
  }
}

const keys = <Key extends string>(names: Record<Key, string>) => Object.keys(names) as Key[];

export function smokeInputs(id: string): Input[] {
  switch (id) {
    case 'isomap':
      return keys<SheetShape>(sheetNames).flatMap(shape => [3, 5, 20].flatMap(neighbors => [0, 0.6, 1].map(noise => ({
        kind: 'isomap' as const, shape, neighbors, noise,
      }))));
    case 'locally-linear-embedding':
      return keys<BandShape>(bandNames).flatMap(shape => [5, 6, 10, 25].flatMap(neighbors => [0.001, 0.01, 0.1].map(reg => ({
        kind: 'lle' as const, shape, neighbors, reg,
      }))));
    case 'mds':
      return keys<MapData>(mapDataNames).flatMap(data => keys<Distance>(distanceNames)
        .filter(distance => data !== 'clusters' || distance !== 'surface')
        .flatMap(distance => [1, 2, 3].map(components => ({ kind: 'mds' as const, data, distance, components }))));
    case 'spectral-embedding':
      return keys<GraphShape>(graphNames).flatMap(shape => [2, 8, 30].flatMap(neighbors => [0, 0.1, 0.2].map(noise => ({
        kind: 'spectral' as const, shape, neighbors, noise,
      }))));
    default:
      return keys<GroupData>(groupDataNames).flatMap(data => [2, 15, 30].flatMap(perplexity =>
        [ITERATIONS[0], 100, ITERATIONS[ITERATIONS.length - 1]].map(iterations => ({ kind: 'tsne' as const, data, perplexity, iterations }))));
  }
}
