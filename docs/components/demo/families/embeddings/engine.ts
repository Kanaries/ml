import { Decomposition, Manifold } from '@kanaries/ml';
import { column, connectedPieces, correlation, distanceTable, euclidean, nearestFirst, neighborEdges, orient } from '../manifold/measures';
import {
  datasetNames, makeData, NEIGHBORS, PERPLEXITY, SCORED_NEIGHBORS, trueDistance,
  type Data, type Dataset, type Edge, type Input, type Method, type Output, type Points, type Score,
} from './shared';

// The default of 200 is meant for more samples. This is what scikit-learn picks for fewer than 2400.
const LEARNING_RATE = 50;
const ITERATIONS = 400;
// With the default of 0.001 the library stops before the shape of the map has settled, and it depends on the seed.
// With this value the shape matches scikit-learn. The map can still be rotated, which does not change its scores.
const LLE_REG = 0.01;

function embed(X: Points, { neighbors: nNeighbors, perplexity }: Input): Record<Method, Points> {
  return {
    pca: new Decomposition.PCA({ nComponents: 2 }).fitTransform(X),
    mds: new Manifold.MDS({ nComponents: 2, randomState: 0 }).fitTransform(X),
    isomap: new Manifold.Isomap({ nNeighbors, nComponents: 2 }).fitTransform(X),
    lle: new Manifold.LocallyLinearEmbedding({ nNeighbors, nComponents: 2, reg: LLE_REG, randomState: 0 }).fitTransform(X),
    spectral: new Manifold.SpectralEmbedding({ nNeighbors, nComponents: 2, randomState: 0 }).fitTransform(X),
    tsne: new Manifold.TSNE({ nComponents: 2, perplexity, learningRate: LEARNING_RATE, nIter: ITERATIONS, randomState: 3 }).fitTransform(X),
  };
}

/**
 * Trustworthiness as in scikit-learn, and the share of nearest neighbors that are the same in the data and on the map.
 * A map can put many samples on one spot. Their order means nothing, so they share the places among the nearest.
 */
function scoreNeighborhoods(dataRank: number[][], mapDistances: Points) {
  const size = dataRank.length;
  const same = 1e-6 * Math.max(...mapDistances.map(row => Math.max(...row)));
  let penalty = 0;
  let kept = 0;
  mapDistances.forEach((row, index) => {
    const order = row.map((_, other) => other).filter(other => other !== index).sort((a, b) => row[a] - row[b]);
    for (let start = 0, free = SCORED_NEIGHBORS; free > 0;) {
      let end = start + 1;
      while (end < order.length && row[order[end]] - row[order[start]] <= same) end++;
      const share = Math.min(1, free / (end - start));
      for (const other of order.slice(start, end)) {
        const rank = dataRank[index][other];
        if (rank > SCORED_NEIGHBORS) penalty += share * (rank - SCORED_NEIGHBORS);
        else kept += share;
      }
      free -= end - start;
      start = end;
    }
  });
  return {
    trust: 1 - penalty * 2 / (size * SCORED_NEIGHBORS * (2 * size - 3 * SCORED_NEIGHBORS - 1)),
    kept: kept / (size * SCORED_NEIGHBORS),
  };
}

function findJumps(edges: Edge[], { X, flat, group }: Data) {
  return edges.filter(([a, b]) => flat
    ? euclidean(flat[a], flat[b]) > 2 * euclidean(X[a], X[b]) + 1
    : group![a] !== group![b]);
}

export function run(input: Input): Output {
  const { dataset, neighbors, perplexity } = input;
  const data = makeData(dataset);
  const { X, flat } = data;
  const order = nearestFirst(distanceTable(X));
  const dataRank = order.map(others => {
    const ranks = new Array<number>(X.length).fill(0);
    others.forEach((other, position) => { ranks[other] = position + 1; });
    return ranks;
  });
  const pairs = X.flatMap((_, a) => X.slice(a + 1).flatMap((_, offset) => {
    const distance = trueDistance(dataset, data, a, a + 1 + offset);
    return distance === null ? [] : [{ a, b: a + 1 + offset, distance }];
  }));
  const given = pairs.map(({ distance }) => distance);
  const references = flat ? [column(flat, 0), column(flat, 1)] : [column(X, 0), column(X, 2)];

  const maps = embed(X, input);
  const scores = {} as Record<Method, Score>;
  for (const method of Object.keys(maps) as Method[]) {
    const distances = distanceTable(maps[method]);
    scores[method] = {
      ...scoreNeighborhoods(dataRank, distances),
      distances: correlation(given, pairs.map(({ a, b }) => distances[a][b])),
    };
    maps[method] = orient(maps[method], ...references);
  }

  const edges = neighborEdges(order, neighbors);
  return {
    dataset, neighbors, perplexity, maps, scores, edges, jumps: findJumps(edges, data), pieces: connectedPieces(X.length, edges).length,
  };
}

export function smokeInputs(_id: string): Input[] {
  return (Object.keys(datasetNames) as Dataset[]).flatMap(dataset => [
    { dataset, neighbors: NEIGHBORS.initial, perplexity: PERPLEXITY.initial },
    { dataset, neighbors: 7, perplexity: 30 },
    { dataset, neighbors: NEIGHBORS.min, perplexity: PERPLEXITY.min },
    { dataset, neighbors: NEIGHBORS.max, perplexity: PERPLEXITY.max },
  ]);
}
