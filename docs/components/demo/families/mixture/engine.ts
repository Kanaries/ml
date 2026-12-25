import { Clusters, Metrics, Mixture } from '@kanaries/ml';
import {
  covarianceNames, differenceNames, makeComparison, makePruneSamples, makeShape, MAX_COMPONENTS, priorNames, shapeNames,
  type CompareInput, type CompareOutput, type Component, type CovarianceType, type Difference, type Input, type Prior,
  type PruneFit, type PruneInput, type PruneOutput, type Sample, type SelectInput, type SelectOutput, type Shape,
} from './shared';

const SEED = 7;
const keys = <Key extends string>(names: Record<Key, string>) => Object.keys(names) as Key[];
const toRows = (samples: Sample[]) => samples.map(({ x, y }) => [x, y]);

/** Every covariance type as one 2 x 2 matrix per component. */
function readComponents(model: Mixture.GaussianMixture | Mixture.BayesianGaussianMixture, type: CovarianceType): Component[] {
  const covariances = model.getCovariances()!;
  const matrix = (index: number) => {
    if (type === 'full') return (covariances as number[][][])[index];
    if (type === 'tied') return covariances as number[][];
    const [a, b] = type === 'diag' ? (covariances as number[][])[index] : Array(2).fill((covariances as number[])[index]) as number[];
    return [[a, 0], [0, b]];
  };
  const means = model.getMeans()!;
  return model.getWeights()!.map((weight, index) => ({ weight, mean: means[index], covariance: matrix(index) }));
}

function select({ shape, seed }: SelectInput): SelectOutput {
  const samples = makeShape(shape, seed);
  const X = toRows(samples);
  const fits = keys(covarianceNames).flatMap(type => Array.from({ length: MAX_COMPONENTS }, (_, index) => {
    const model = new Mixture.GaussianMixture({ nComponents: index + 1, covarianceType: type, nInit: 3, randomState: SEED });
    model.fit(X);
    return {
      type,
      count: index + 1,
      bic: model.bic(X),
      aic: model.aic(X),
      components: readComponents(model, type),
      labels: model.predict(X),
      confidence: model.predictProba(X).map(row => Math.max(...row)),
    };
  }));
  return { samples, fits };
}

function prune({ count, prior, concentration, seed }: PruneInput): PruneOutput {
  const samples = makePruneSamples(seed);
  const X = toRows(samples);
  const truth = samples.map(sample => sample.group);
  const fit = (model: Mixture.GaussianMixture | Mixture.BayesianGaussianMixture): PruneFit => {
    model.fit(X);
    const components = readComponents(model, 'full');
    const order = components.map((_, index) => index).sort((a, b) => components[b].weight - components[a].weight);
    const labels = model.predict(X);
    return {
      components: order.map(index => components[index]),
      points: order.map(index => labels.filter(label => label === index).length),
      labels: labels.map(label => order.indexOf(label)),
      agreement: Metrics.adjustedRandScore(truth, labels),
    };
  };
  return {
    samples,
    bayesian: fit(new Mixture.BayesianGaussianMixture({
      nComponents: count, weightConcentrationPriorType: prior, weightConcentrationPrior: concentration, maxIter: 500, randomState: SEED,
    })),
    plain: fit(new Mixture.GaussianMixture({ nComponents: count, nInit: 3, randomState: SEED })),
  };
}

const GROUPS = 3;
const ORDERS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

/** For each true group, the cluster that stands for it. */
function matchGroups(truth: number[], labels: number[]) {
  const hits = (order: number[]) => labels.filter((label, index) => order[truth[index]] === label).length;
  return ORDERS.reduce((best, order) => hits(order) > hits(best) ? order : best);
}

function compare({ difference, ratio, seed }: CompareInput): CompareOutput {
  const samples = makeComparison(difference, ratio, seed);
  const X = toRows(samples);
  const truth = samples.map(sample => sample.group);
  // The scikit-learn spelling is the only one that both 1.x and 2.0 accept.
  const kmeans = new Clusters.KMeans({ n_clusters: GROUPS, n_init: 10, max_iter: 300, random_state: SEED });
  const hard = kmeans.fitPredict(X);
  const hardOrder = matchGroups(truth, hard);
  const mixture = new Mixture.GaussianMixture({ nComponents: GROUPS, nInit: 40, randomState: SEED });
  mixture.fit(X);
  const soft = mixture.predict(X);
  const softOrder = matchGroups(truth, soft);
  const components = readComponents(mixture, 'full');
  const centers = kmeans.getCentroids()!;
  return {
    samples,
    kmeans: {
      labels: hard.map(label => hardOrder.indexOf(label)),
      centers: hardOrder.map(index => centers[index]),
      agreement: Metrics.adjustedRandScore(truth, hard),
    },
    mixture: {
      labels: soft.map(label => softOrder.indexOf(label)),
      memberships: mixture.predictProba(X).map(row => softOrder.map(index => row[index])),
      components: softOrder.map(index => components[index]),
      agreement: Metrics.adjustedRandScore(truth, soft),
    },
  };
}

export function run(input: SelectInput): SelectOutput;
export function run(input: PruneInput): PruneOutput;
export function run(input: CompareInput): CompareOutput;
export function run(input: Input): SelectOutput | PruneOutput | CompareOutput;
export function run(input: Input) {
  if (input.kind === 'select') return select(input);
  if (input.kind === 'prune') return prune(input);
  return compare(input);
}

export function smokeInputs(id: string): Input[] {
  if (id === 'gaussian-mixture') {
    return keys<Shape>(shapeNames).flatMap(shape => [1, 2].map(seed => ({ kind: 'select' as const, shape, seed })));
  }
  if (id === 'bayesian-gaussian-mixture') {
    return keys<Prior>(priorNames).flatMap(prior => [1, 3, 8].flatMap(count => [1e-3, 0.1, 1e3].map(concentration => ({
      kind: 'prune' as const, count, prior, concentration, seed: 1,
    }))));
  }
  return keys<Difference>(differenceNames).flatMap(difference => [1, 3.5, 4].map(ratio => ({
    kind: 'compare' as const, difference, ratio, seed: 4,
  })));
}
