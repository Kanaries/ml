import { Decomposition, RandomProjection } from '@kanaries/ml';
import { createRandom, gridPoints, normal, type Random } from '../../data';
import {
  BARS, FEATURES, GROUPS, IMAGE_COUNT, kernelNames, makeMatrix, makeShape, matrixNames, maxRank, orderNames, POINTS,
  projectionNames, SENSOR_LOADINGS, SENSOR_NOISE, SHAPE_DOMAIN, shapeNames, shuffle, SIGNAL_LENGTH, SIGNAL_REPEATS, sourceNames, STREAM_SIZE, wideNames,
  type Cut, type DistanceInput, type DistanceOutput, type FactorFit, type FactorInput, type FactorOutput, type Input,
  type Kernel, type KernelInput, type KernelOutput, type Loadings, type MatrixName, type Order, type Output, type Parts,
  type PartsInput, type PartsOutput, type Projection, type Recovered, type Shape, type SignalInput, type SignalOutput, type SourceSet,
  type Result, type SparseInput, type SparseOutput, type StreamInput, type StreamOutput, type SvdInput, type SvdOutput, type WideData,
} from './shared';

const keys = <Key extends string>(names: Record<Key, string>) => Object.keys(names) as Key[];
const dot = (a: number[], b: number[]) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const norm = (values: number[]) => Math.sqrt(dot(values, values));
const column = (matrix: number[][], index: number) => matrix.map(row => row[index]);
const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

function correlation(a: number[], b: number[]) {
  const [meanA, meanB] = [average(a), average(b)];
  const [x, y] = [a.map(value => value - meanA), b.map(value => value - meanB)];
  return dot(x, y) / (norm(x) * norm(y));
}

function relativeError(original: number[][], rebuilt: number[][]) {
  return norm(original.flatMap((row, i) => row.map((value, j) => value - rebuilt[i][j]))) / norm(original.flat());
}

const COLUMNS = 44;
const ROWS = 44;
const GRID = gridPoints(SHAPE_DOMAIN, SHAPE_DOMAIN, COLUMNS, ROWS);

function bestCut(scores: number[], groups: (0 | 1)[]): Cut {
  const order = scores.map((_, index) => index).sort((a, b) => scores[a] - scores[b]);
  const total = groups.length;
  const ones = groups.filter(Boolean).length;
  let best: Cut = { at: scores[order[0]], upper: 1, accuracy: ones / total };
  let onesBelow = 0;
  for (let below = 1; below < total; below++) {
    onesBelow += groups[order[below - 1]];
    if (scores[order[below]] === scores[order[below - 1]]) continue;
    const correct = below - onesBelow + ones - onesBelow;
    const accuracy = Math.max(correct, total - correct) / total;
    if (accuracy > best.accuracy) {
      best = { at: (scores[order[below - 1]] + scores[order[below]]) / 2, upper: correct * 2 >= total ? 1 : 0, accuracy };
    }
  }
  return best;
}

function compareKernels({ samples, kernel, gamma }: KernelInput): KernelOutput {
  const X = samples.map(({ x, y }) => [x, y]);
  const groups = samples.map(sample => sample.group);
  const linear = new Decomposition.PCA({ nComponents: 2 }).fitTransform(X);
  const model = new Decomposition.KernelPCA({ nComponents: 2, kernel, gamma, degree: 2 });
  const scores = model.fitTransform(X);
  const kernelCut = bestCut(column(scores, 0), groups);
  return {
    linear, kernel: scores,
    linearCut: bestCut(column(linear, 0), groups),
    kernelCut,
    columns: COLUMNS, rows: ROWS,
    grid: model.transform(GRID).map(([score]) => (score > kernelCut.at ? kernelCut.upper : 1 - kernelCut.upper)),
  };
}

function degreesBetween(a: number[], b: number[]) {
  return Math.acos(Math.min(1, Math.abs(dot(a, b)))) * 180 / Math.PI;
}

function streamBatches({ order, batchSize, components, seed }: StreamInput): StreamOutput {
  const random = createRandom(seed);
  let samples = Array.from({ length: STREAM_SIZE }, () => {
    const u = normal(random) * 1.35;
    const v = normal(random) * 0.45;
    return [Math.max(-3.5, Math.min(3.5, 0.8 * u - 0.6 * v)), Math.max(-3.5, Math.min(3.5, 0.6 * u + 0.8 * v))];
  });
  samples = order === 'sorted' ? samples.sort((a, b) => a[0] - b[0]) : shuffle(samples, random);

  const pca = (rows: number[][]) => {
    const model = new Decomposition.PCA({ nComponents: 2 });
    model.fit(rows);
    return { mean: model.getMean(), axes: model.getComponents(), variance: model.getExplainedVariance() };
  };
  const full = pca(samples);
  const model = new Decomposition.IncrementalPCA({ nComponents: components });
  const steps: StreamOutput['steps'] = [];
  for (let start = 0; start < samples.length; start += batchSize) {
    const batch = samples.slice(start, start + batchSize);
    model.partialFit(batch);
    steps.push({
      seen: model.nSamplesSeen, mean: model.mean, axes: model.components, variance: model.explainedVariance,
      angle: degreesBetween(model.components[0], full.axes[0]),
      batchAngle: degreesBetween(pca(batch).axes[0], full.axes[0]),
    });
  }
  return { samples, steps, full };
}

const STRENGTH = { A: 1.15, B: 1.15, C: 0.9 } as Record<string, number>;
const GROUP_NAMES = Object.keys(STRENGTH);

function varianceInside(X: number[][], components: number[][]) {
  // Sparse components are not orthogonal, so their variances cannot be added up.
  const basis: number[][] = [];
  for (const component of components) {
    let rest = component;
    for (const direction of basis) {
      const share = dot(rest, direction);
      rest = rest.map((value, index) => value - share * direction[index]);
    }
    if (norm(rest) > 1e-6) basis.push(rest.map(value => value / norm(rest)));
  }
  const means = X[0].map((_, index) => average(column(X, index)));
  const centered = X.map(row => row.map((value, index) => value - means[index]));
  const inside = centered.reduce((sum, row) => sum + basis.reduce((rowSum, direction) => rowSum + dot(row, direction) ** 2, 0), 0);
  return inside / centered.reduce((sum, row) => sum + dot(row, row), 0);
}

function describeLoadings(X: number[][], components: number[][]): Loadings {
  return {
    components,
    zeros: components.flat().filter(value => value === 0).length,
    pure: components.filter(component => new Set(GROUPS.filter((_, index) => component[index] !== 0)).size === 1).length,
    variance: varianceInside(X, components),
  };
}

function compareLoadings({ alpha, link, seed }: SparseInput): SparseOutput {
  const random = createRandom(seed);
  const X = Array.from({ length: 200 }, () => {
    const shared = normal(random);
    const factors = Object.fromEntries(GROUP_NAMES.map(name =>
      [name, STRENGTH[name] * (Math.sqrt(link) * shared + Math.sqrt(1 - link) * normal(random))]));
    return GROUPS.map(group => factors[group] + 0.6 * normal(random));
  });
  const pca = new Decomposition.PCA({ nComponents: 3 });
  pca.fit(X);
  const sparse = new Decomposition.SparsePCA({ nComponents: 3, alpha, maxIter: 1000 });
  let failure: string | null = null;
  try {
    sparse.fit(X);
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
  }
  return {
    pca: describeLoadings(X, pca.getComponents()),
    sparse: failure === null ? describeLoadings(X, sparse.getComponents()) : null,
    failure,
  };
}

function rebuildMatrix({ matrix, components }: SvdInput): SvdOutput {
  const original = makeMatrix(matrix);
  const fits = Array.from({ length: maxRank(matrix) }, (_, index) => {
    const model = new Decomposition.TruncatedSVD({ nComponents: index + 1 });
    const rebuilt = model.inverseTransform(model.fitTransform(original));
    return { rebuilt, error: relativeError(original, rebuilt), ratios: model.getExplainedVarianceRatio() };
  });
  const { rebuilt, ratios } = fits[components - 1];
  return { original, rebuilt, errors: fits.map(fit => fit.error), explained: ratios.reduce((sum, value) => sum + value, 0) };
}

function compareFactors({ noise, size, seed }: FactorInput): FactorOutput {
  const random = createRandom(seed);
  const trueNoise = [...SENSOR_NOISE, noise];
  const hidden = Array.from({ length: size }, () => normal(random));
  const X = hidden.map(value => SENSOR_LOADINGS.map((loading, index) => loading * value + Math.sqrt(trueNoise[index]) * normal(random)));
  // A factor and its negative are the same solution.
  const align = (loadings: number[]) => (dot(loadings, SENSOR_LOADINGS) < 0 ? loadings.map(value => -value) : loadings);

  // The default start of 1 for every sensor can end in a local optimum where the factor is the noise of sensor 6.
  const variances = SENSOR_LOADINGS.map((_, index) => {
    const values = column(X, index);
    const mean = average(values);
    return average(values.map(value => (value - mean) ** 2));
  });
  const factor = new Decomposition.FactorAnalysis({ nComponents: 1, tol: 1e-4, noiseVarianceInit: variances });
  const factorScores = column(factor.fitTransform(X), 0);
  const pca = new Decomposition.PCA({ nComponents: null });
  const pcaScores = column(pca.fitTransform(X), 0);
  const [first, ...rest] = pca.getExplainedVariance();
  const pcaFit: FactorFit = {
    loadings: align(pca.getComponents()[0].map(value => value * Math.sqrt(first))),
    // Probabilistic PCA gives every variable the average variance of the discarded components.
    noise: SENSOR_LOADINGS.map(() => average(rest)),
    correlation: Math.abs(correlation(pcaScores, hidden)),
  };
  return {
    trueNoise,
    factor: {
      loadings: align(factor.components[0]), noise: factor.noiseVariance,
      correlation: Math.abs(correlation(factorScores, hidden)),
    },
    pca: pcaFit,
  };
}

const MIXING = [[1, 0.8, 0.5], [0.6, 1, 0.9], [0.9, 0.4, 1]];
const PERMUTATIONS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

function standardize(values: number[]) {
  const mean = average(values);
  const centered = values.map(value => value - mean);
  const deviation = norm(centered) / Math.sqrt(values.length);
  return centered.map(value => value / deviation);
}

/** Order and sign of the components are arbitrary, so pick the assignment with the highest total correlation. */
function matchSources(sources: number[][], estimates: number[][]): Recovered {
  const table = sources.map(source => estimates.map(estimate => correlation(source, estimate)));
  const score = (order: number[]) => order.reduce((sum, estimate, source) => sum + Math.abs(table[source][estimate]), 0);
  const best = PERMUTATIONS.reduce((winner, order) => (score(order) > score(winner) ? order : winner));
  return {
    signals: best.map((estimate, source) => standardize(estimates[estimate]).map(value => value * (table[source][estimate] < 0 ? -1 : 1))),
    correlations: best.map((estimate, source) => Math.abs(table[source][estimate])),
  };
}

/** Three random orthogonal directions, one per row. */
function randomRotation(random: Random) {
  const rows: number[][] = [];
  while (rows.length < 3) {
    let row = [normal(random), normal(random), normal(random)];
    for (const other of rows) {
      const share = dot(row, other);
      row = row.map((value, index) => value - share * other[index]);
    }
    const length = norm(row);
    rows.push(row.map(value => value / length));
  }
  return rows;
}

function separateOnce({ sources: kind, noise, seed }: SignalInput) {
  const random = createRandom(seed);
  const sources = Array.from({ length: 3 }, (_, source) => standardize(Array.from({ length: SIGNAL_LENGTH }, (_, step) => {
    if (kind === 'gaussian' || (kind === 'mixed' && source === 2)) return normal(random);
    const time = step / SIGNAL_LENGTH;
    if (source === 0) return Math.sin(2 * Math.PI * 3.3 * time);
    if (source === 1) return Math.sin(2 * Math.PI * 5.2 * time) >= 0 ? 1 : -1;
    return (time * 7.3) % 1;
  })));
  const X = Array.from({ length: SIGNAL_LENGTH }, (_, step) =>
    MIXING.map(weights => dot(weights, column(sources, step)) + noise * normal(random)));
  const columns = (scores: number[][]) => [0, 1, 2].map(index => column(scores, index));
  const pcaScores = columns(new Decomposition.PCA({ nComponents: 3 }).fitTransform(X));
  const white = pcaScores.map(standardize);
  const rotated = randomRotation(random).map(weights => white[0].map((_, step) => dot(weights, column(white, step))));
  return {
    sources,
    mixtures: [0, 1, 2].map(index => standardize(column(X, index))),
    ica: matchSources(sources, columns(new Decomposition.FastICA({ nComponents: 3, randomState: 0 }).fitTransform(X))),
    pca: matchSources(sources, pcaScores),
    chance: matchSources(sources, rotated),
  };
}

function separateSignals(input: SignalInput): SignalOutput {
  const repeats = Array.from({ length: SIGNAL_REPEATS }, (_, index) => separateOnce({ ...input, seed: input.seed + index }));
  const lowest = (method: 'ica' | 'pca' | 'chance') => average(repeats.map(repeat => Math.min(...repeat[method].correlations)));
  const [{ sources, mixtures, ica, pca }] = repeats;
  return { sources, mixtures, ica, pca, lowest: { ica: lowest('ica'), pca: lowest('pca'), chance: lowest('chance') } };
}

function describeParts(images: number[][], components: number[][], scores: number[][], rebuilt: number[][]): Parts {
  const peaks = components.map(component => component.reduce((peak, value) => (Math.abs(value) > Math.abs(peak) ? value : peak), 0) || 1);
  return {
    parts: components.map((component, index) => component.map(value => value / Math.abs(peaks[index]))),
    weights: scores.map(row => row.map((value, index) => value * Math.abs(peaks[index]))),
    rebuilt,
    error: relativeError(images, rebuilt),
    bars: BARS.filter(bar => components.some(part => dot(part, bar) / (norm(part) * norm(bar) || 1) >= 0.95)).length,
    negative: components.flat().filter(value => value < -1e-9).length / components.flat().length,
  };
}

function findParts({ components, noise, seed }: PartsInput): PartsOutput {
  const random = createRandom(seed);
  const images = Array.from({ length: IMAGE_COUNT }, () => {
    const weights = BARS.map(() => (random() < 0.35 ? 0.5 + random() : 0));
    return BARS[0].map((_, pixel) => BARS.reduce((sum, bar, index) => sum + weights[index] * bar[pixel], noise * random()));
  });
  const nmf = new Decomposition.NMF({ nComponents: components, maxIter: 400, tol: 1e-5, randomState: 0 });
  const nmfWeights = nmf.fitTransform(images);
  const pca = new Decomposition.PCA({ nComponents: components });
  const pcaWeights = pca.fitTransform(images);
  return {
    images,
    nmf: describeParts(images, nmf.components, nmfWeights, nmf.inverseTransform(nmfWeights)),
    pca: describeParts(images, pca.getComponents(), pcaWeights, pca.inverseTransform(pcaWeights)),
  };
}

const CURVE = [2, 5, 10, 20, 50, 100, 200];
const CURVE_SEEDS = [1, 2, 3];

function makeWide(data: WideData, seed: number) {
  const random = createRandom(seed);
  return Array.from({ length: POINTS }, () => {
    if (data === 'dense') {
      // Rows of different size, so that the distances cover a range.
      const size = (0.4 + 1.6 * random()) / Math.sqrt(FEATURES);
      return Array.from({ length: FEATURES }, () => size * normal(random));
    }
    const row = new Array<number>(FEATURES).fill(0);
    let active = 0;
    while (active < 4) {
      const feature = Math.floor(random() * FEATURES);
      if (row[feature]) continue;
      row[feature] = 0.2 + 0.8 * random();
      active++;
    }
    return row;
  });
}

function pairDistances(X: number[][]) {
  const distances: number[] = [];
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < i; j++) {
      let sum = 0;
      for (let k = 0; k < X[i].length; k++) sum += (X[i][k] - X[j][k]) ** 2;
      distances.push(Math.sqrt(sum));
    }
  }
  return distances;
}

function createProjection(projection: Projection, nComponents: number | 'auto', eps: number, randomState: number) {
  const props = { nComponents, eps, randomState };
  return projection === 'gaussian' ? new RandomProjection.GaussianRandomProjection(props) : new RandomProjection.SparseRandomProjection(props);
}

const squaredChanges = (before: number[], after: number[]) => after.map((distance, index) => Math.abs((distance / before[index]) ** 2 - 1));

// The curve does not depend on the sliders, so it is computed once per data set.
const curves = new Map<string, DistanceOutput['curve']>();

function distortionCurve(data: WideData, seed: number, X: number[][], before: number[]) {
  const key = `${data} ${seed}`;
  let curve = curves.get(key);
  if (!curve) {
    const typical = (kind: Projection, count: number) => average(CURVE_SEEDS.map(randomState =>
      average(squaredChanges(before, pairDistances(createProjection(kind, count, 0.5, randomState).fitTransform(X))))));
    curve = CURVE.map(count => ({ components: count, gaussian: typical('gaussian', count), sparse: typical('sparse', count) }));
    curves.set(key, curve);
  }
  return curve;
}

function projectPoints({ projection, data, components, eps, seed }: DistanceInput): DistanceOutput {
  const X = makeWide(data, seed);
  const before = pairDistances(X);
  const model = createProjection(projection, components, eps, seed);
  const after = pairDistances(model.fitTransform(X));
  const changes = squaredChanges(before, after);
  const auto = createProjection(projection, 'auto', eps, seed);
  auto.fit(X);
  const weights = model.components.flat();
  return {
    pairs: before.map((distance, index) => ({ before: distance, after: after[index] })),
    within: changes.filter(change => change <= eps).length,
    worst: Math.max(...changes),
    auto: auto.components.length,
    nonzero: weights.filter(value => value !== 0).length / weights.length,
    curve: distortionCurve(data, seed, X, before),
  };
}

function compute(input: Input): Result {
  switch (input.kind) {
    case 'kernel': return compareKernels(input);
    case 'stream': return streamBatches(input);
    case 'sparse': return compareLoadings(input);
    case 'svd': return rebuildMatrix(input);
    case 'factor': return compareFactors(input);
    case 'signal': return separateSignals(input);
    case 'parts': return findParts(input);
    case 'distance': return projectPoints(input);
  }
}

/** The input goes back with the result: the view labels a result by its own settings while a newer run is pending. */
export function run(input: Input): Output {
  return { ...compute(input), input };
}

export function smokeInputs(id: string): Input[] {
  switch (id) {
    case 'kernel-pca':
      return keys<Shape>(shapeNames).flatMap(shape => keys<Kernel>(kernelNames).flatMap(kernel =>
        [[0.01, 0], [2, 0.08], [100, 0.3]].map(([gamma, noise]) =>
          ({ kind: 'kernel' as const, samples: makeShape(shape, noise, 1), kernel, gamma }))));
    case 'incremental-pca':
      return keys<Order>(orderNames).flatMap(order => [1, 2].flatMap(components => [5, 12, 40].map(batchSize =>
        ({ kind: 'stream' as const, order, batchSize, components, seed: 2 }))));
    case 'sparse-pca':
      return [0, 0.2, 0.25].flatMap(link => [0, 0.05, 0.6, 0.7].flatMap(alpha => [1, 2].map(seed =>
        ({ kind: 'sparse' as const, alpha, link, seed }))));
    case 'truncated-svd':
      return keys<MatrixName>(matrixNames).flatMap(matrix => [1, 4, maxRank(matrix)].map(components =>
        ({ kind: 'svd' as const, matrix, components })));
    case 'factor-analysis':
      return [0.25, 4, 8].flatMap(noise => [30, 200, 500].map(size => ({ kind: 'factor' as const, noise, size, seed: 1 })));
    case 'fast-ica':
      return keys<SourceSet>(sourceNames).flatMap(sources => [0, 0.05, 0.5].flatMap(noise => [2, 3].map(seed =>
        ({ kind: 'signal' as const, sources, noise, seed }))));
    case 'nmf':
      return [1, 6, 10].flatMap(components => [0, 0.1, 0.5].map(noise => ({ kind: 'parts' as const, components, noise, seed: 1 })));
    default:
      return keys<Projection>(projectionNames).flatMap(projection => keys<WideData>(wideNames).flatMap(data =>
        [[2, 0.9], [100, 0.5], [300, 0.3]].map(([components, eps]) =>
          ({ kind: 'distance' as const, projection, data, components, eps, seed: 1 }))));
  }
}
