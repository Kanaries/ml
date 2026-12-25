import { Clusters, Metrics, Neighbors } from '@kanaries/ml';
import {
  DEFAULT_EPS, DEFAULT_MIN_SAMPLES, EPS_RANGE, GROUPS, MIN_CLUSTER_SIZE, MIN_SAMPLES_RANGE, datasetNames, makeSamples,
  type Dataset, type DensityInput, type DensityOutput, type Labeling, type Step,
} from './shared';

/**
 * DBSCAN one neighborhood search at a time, in the order of DBScan.fitPredict. The library returns
 * only the labels, so the steps are computed here and the result is compared with the library's.
 */
function traceSteps(neighborhoods: number[][], minSamples: number) {
  const labels: (number | undefined)[] = neighborhoods.map(() => undefined);
  const visited = new Set<number>();
  const steps: Step[] = [];
  let cluster = 0;
  for (let start = 0; start < neighborhoods.length; start++) {
    if (visited.has(start)) continue;
    visited.add(start);
    if (neighborhoods[start].length < minSamples) {
      labels[start] = -1;
      steps.push({ point: start, cluster: -1, seed: false, joined: [] });
      continue;
    }
    const queue = [start];
    for (let head = 0; head < queue.length; head++) {
      const point = queue[head];
      visited.add(point);
      const joined: number[] = [];
      if (neighborhoods[point].length >= minSamples) {
        for (const neighbor of neighborhoods[point]) {
          if (labels[neighbor] !== undefined && labels[neighbor] !== -1) continue;
          // A point marked as noise was searched before: it joins as a border point and is not searched again.
          if (labels[neighbor] === undefined && neighbor !== start) queue.push(neighbor);
          labels[neighbor] = cluster;
          joined.push(neighbor);
        }
      }
      steps.push({ point, cluster, seed: head === 0, joined });
    }
    cluster++;
  }
  return { steps, labels: labels as number[] };
}

function findBend(curve: number[]) {
  const last = curve.length - 1;
  const rise = curve[last] - curve[0];
  const sag = curve.map((value, index) => curve[0] + index / last * rise - value);
  return curve[sag.indexOf(Math.max(...sag))];
}

export function run({ samples, groups, eps, minSamples }: DensityInput): DensityOutput {
  const X = samples.map(({ x, y }) => [x, y]);
  const euclidean = Metrics.Distance.useDistance('euclidean');
  const neighborhoods = X.map(row => X.flatMap((other, index) => euclidean(row, other) <= eps ? [index] : []));

  const grouped = samples.flatMap(({ group }, index) => group !== null && group >= 0 ? [index] : []);
  const truth = grouped.map(index => samples[index].group!);
  function describe(labels: number[], anchors?: number[]): Labeling {
    const clusters = new Set(labels.filter(label => label >= 0)).size;
    return {
      labels, clusters,
      noise: labels.filter(label => label === -1).length,
      // With one shared label for noise, a group that is missed completely would count as found.
      score: Metrics.adjustedRandScore(truth, grouped.map(index => labels[index] === -1 ? clusters + index : labels[index])),
      anchors: anchors ?? Array.from({ length: clusters }, (_, cluster) => {
        const members = labels.flatMap((label, index) => label === cluster ? [index] : []);
        const center = [0, 1].map(axis => members.reduce((sum, index) => sum + X[index][axis], 0) / members.length);
        return members.reduce((best, index) => euclidean(X[index], center) < euclidean(X[best], center) ? index : best);
      }),
    };
  }

  const labels = new Clusters.DBScan({ eps, minSamples }).fitPredict(X);
  const trace = traceSteps(neighborhoods, minSamples);
  const kmeans = new Clusters.KMeans({ n_clusters: groups, random_state: 7, n_init: 10 }).fitPredict(X);
  const hdbscan = new Clusters.HDBScan({ min_cluster_size: MIN_CLUSTER_SIZE, min_samples: minSamples }).fitPredict(X);

  const search = new Neighbors.NearestNeighbors({ nNeighbors: minSamples });
  search.fit(X);
  const { distances } = search.kneighbors(X) as { distances: number[][] };
  const kDistances = distances.map(row => row[minSamples - 1]).sort((a, b) => a - b);

  return {
    samples, groups, eps, minSamples,
    models: {
      dbscan: describe(labels, trace.steps.filter(step => step.seed).map(step => step.point)),
      kmeans: describe(kmeans),
      hdbscan: describe(hdbscan),
    },
    roles: labels.map((label, index) => label === -1 ? 'noise' : neighborhoods[index].length >= minSamples ? 'core' : 'border'),
    neighbors: neighborhoods.map(neighborhood => neighborhood.length),
    steps: trace.steps,
    agreeing: labels.filter((label, index) => label === trace.labels[index]).length,
    kDistances,
    bend: findBend(kDistances),
  };
}

export function smokeInputs(): DensityInput[] {
  return (Object.keys(datasetNames) as Dataset[]).flatMap(dataset => {
    const samples = makeSamples(dataset);
    const added = Array.from({ length: 30 }, (_, index) => ({ x: index / 10 - 1.5, y: 0, group: null }));
    const base = { samples, groups: GROUPS[dataset], eps: DEFAULT_EPS, minSamples: DEFAULT_MIN_SAMPLES };
    return [
      base,
      { ...base, samples: [...samples, ...added] },
      ...[EPS_RANGE.min, EPS_RANGE.max].flatMap(eps =>
        [MIN_SAMPLES_RANGE.min, MIN_SAMPLES_RANGE.max].map(minSamples => ({ ...base, eps, minSamples }))),
    ];
  });
}
