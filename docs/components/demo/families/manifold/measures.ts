import type { Edge, Points } from './shared';

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

export const column = (rows: Points, index: number) => rows.map(row => row[index]);

export function euclidean(a: number[], b: number[]) {
  return Math.sqrt(a.reduce((sum, value, axis) => sum + (value - b[axis]) ** 2, 0));
}

export function manhattan(a: number[], b: number[]) {
  return a.reduce((sum, value, axis) => sum + Math.abs(value - b[axis]), 0);
}

export function distanceTable(rows: Points, metric = euclidean) {
  return rows.map(a => rows.map(b => metric(a, b)));
}

export function correlation(a: number[], b: number[]) {
  const meanA = mean(a);
  const meanB = mean(b);
  let product = 0;
  let squareA = 0;
  let squareB = 0;
  a.forEach((value, index) => {
    product += (value - meanA) * (b[index] - meanB);
    squareA += (value - meanA) ** 2;
    squareB += (b[index] - meanB) ** 2;
  });
  return squareA * squareB > 0 ? product / Math.sqrt(squareA * squareB) : 0;
}

/** R² of the least-squares prediction of `target` from the two columns of `map`. Unchanged when the map is rotated. */
export function explainedBy(map: Points, target: number[]) {
  const a = column(map, 0);
  const b = column(map, 1);
  const ab = correlation(a, b);
  const at = correlation(a, target);
  const bt = correlation(b, target);
  if (1 - ab * ab < 1e-12) return at * at;
  return (at * at + bt * bt - 2 * at * bt * ab) / (1 - ab * ab);
}

/** Embedding axes have no fixed sign. Mirrors them to run in the direction of the references. */
export function orient(map: Points, ...references: number[][]): Points {
  const signs = references.map((reference, axis) => correlation(column(map, axis), reference) < 0 ? -1 : 1);
  return map.map(row => row.map((value, axis) => value * (signs[axis] ?? 1)));
}

/** Indices of the other rows, nearest first. */
export function nearestFirst(distances: Points) {
  return distances.map((row, index) => row.map((_, other) => other).filter(other => other !== index)
    .sort((a, b) => row[a] - row[b] || a - b));
}

/** The graph the manifold estimators build: an edge if either end is among the nearest neighbors of the other. */
export function neighborEdges(order: number[][], neighbors: number): Edge[] {
  const edges = new Map<string, Edge>();
  order.forEach((others, index) => others.slice(0, neighbors).forEach(other => {
    const edge: Edge = index < other ? [index, other] : [other, index];
    edges.set(edge.join(), edge);
  }));
  return [...edges.values()];
}

/** Samples of each connected piece of the graph. */
export function connectedPieces(size: number, edges: Edge[]) {
  const parent = Array.from({ length: size }, (_, index) => index);
  const find = (index: number): number => parent[index] === index ? index : (parent[index] = find(parent[index]));
  for (const [a, b] of edges) parent[find(a)] = find(b);
  const pieces = new Map<number, number[]>();
  parent.forEach((_, index) => pieces.set(find(index), [...(pieces.get(find(index)) ?? []), index]));
  return [...pieces.values()];
}

/** The edges Isomap adds to a graph in several pieces: the closest two samples of each pair of pieces. */
export function joiningEdges(pieces: number[][], distances: Points): Edge[] {
  return pieces.flatMap((piece, index) => pieces.slice(index + 1).map(other => {
    let best: Edge = [piece[0], other[0]];
    for (const a of piece) for (const b of other) if (distances[a][b] < distances[best[0]][best[1]]) best = [a, b];
    return best;
  }));
}

/** Stress-1: 0 for a perfect map, relative to the size of the given distances. */
export function stress(given: number[], shown: number[]) {
  const error = given.reduce((sum, value, index) => sum + (value - shown[index]) ** 2, 0);
  return Math.sqrt(error / given.reduce((sum, value) => sum + value * value, 0));
}

/** The upper triangle of the distances between the rows. */
export function pairDistances(rows: Points) {
  return rows.flatMap((a, index) => rows.slice(index + 1).map(b => euclidean(a, b)));
}

/** Largest share of samples on the right side of one cut, over every cut position and both directions. */
export function bestCut(values: number[], group: number[]) {
  const order = values.map((_, index) => index).sort((a, b) => values[a] - values[b]);
  const total = group.filter(label => label === 1).length;
  let below = 0;
  let best = 0;
  order.forEach((sample, position) => {
    below += group[sample];
    // Equal values cannot be separated.
    if (position + 1 < order.length && values[order[position + 1]] - values[sample] < 1e-9) return;
    const right = (position + 1 - below) + (total - below);
    best = Math.max(best, right, group.length - right);
  });
  return best / group.length;
}

/**
 * Trustworthiness as in scikit-learn: 1 if the nearest neighbors in the map are also the nearest in the data,
 * lower for every false neighbor, weighted by how far away it is in the data.
 */
export function trustworthiness(dataOrder: number[][], mapOrder: number[][], neighbors: number) {
  const size = dataOrder.length;
  let penalty = 0;
  mapOrder.forEach((others, index) => {
    for (const other of others.slice(0, neighbors)) penalty += Math.max(0, dataOrder[index].indexOf(other) + 1 - neighbors);
  });
  return 1 - penalty * 2 / (size * neighbors * (2 * size - 3 * neighbors - 1));
}

export function centroid(rows: Points) {
  return rows[0].map((_, axis) => mean(column(rows, axis)));
}

/** Root mean square distance of the rows to their centroid. */
export function rmsSpread(rows: Points) {
  const center = centroid(rows);
  return Math.sqrt(mean(rows.map(row => euclidean(row, center) ** 2)));
}
