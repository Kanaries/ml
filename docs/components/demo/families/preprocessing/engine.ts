import { Datasets, Impute, Linear, Neighbors, utils } from '@kanaries/ml';
import { clamp, createRandom, normal } from '../../data';
import {
  datasetProps, extrapolationNames, FEATURES, generators, initialValues, knotNames, scalerNames, SEEDS, SPLINE_DOMAIN, splitNames,
  type Counts, type Criterion, type DatasetInput, type DatasetOutput, type DrawInput, type DrawOutput, type EncodeInput,
  type EncodeOutput, type Extrapolation, type Generator, type ImpurityInput, type ImpurityOutput, type ImputeInput,
  type ImputeOutput, type Input, type Knots, type Node, type Output, type ScaleInput, type ScaleOutput, type Scaler,
  type SplineInput, type SplineOutput, type SplitInput, type SplitMode, type SplitOutput, type Summary, type SummaryInput,
  type SummaryOutput,
} from './shared';

const { Preprocessing, Sampling, Stat } = utils;

const average = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
const rmse = (a: number[], b: number[]) => Math.sqrt(average(a.map((value, index) => (value - b[index]) ** 2)));

/** Null when one of the columns is constant. */
function correlate(a: number[], b: number[]) {
  const meanA = average(a);
  const meanB = average(b);
  let ab = 0;
  let aa = 0;
  let bb = 0;
  a.forEach((value, index) => {
    ab += (value - meanA) * (b[index] - meanB);
    aa += (value - meanA) ** 2;
    bb += (b[index] - meanB) ** 2;
  });
  return aa > 1e-12 && bb > 1e-12 ? ab / Math.sqrt(aa * bb) : null;
}

function neighborAccuracy(XTrain: number[][], yTrain: number[], XTest: number[][], yTest: number[], neighbors: number) {
  const model = new Neighbors.KNearestNeighbors({ kNeighbors: Math.min(neighbors, XTrain.length) });
  model.fit(XTrain, yTrain);
  return average(model.predict(XTest).map((label, index) => Number(label === yTest[index])));
}

function drawCustomers(size: number, seed: number) {
  const random = createRandom(seed);
  const X: number[][] = [];
  const y: number[] = [];
  while (X.length < size) {
    const income = clamp(normal(random), -2.2, 2.2);
    const age = clamp(normal(random), -2, 2.2);
    X.push([Math.round(3500 + income * 900), Math.round(45 + age * 12)]);
    // Both columns matter equally.
    y.push(Number(income + age + normal(random) * 0.3 > 0));
  }
  return { X, y };
}

const identity = { fit() {}, transform: (X: number[][]) => X };

function createScaler(scaler: Scaler) {
  switch (scaler) {
    case 'none': return identity;
    case 'standard': return new Preprocessing.StandardScaler();
    case 'minMax': return new Preprocessing.MinMaxScaler();
    case 'maxAbs': return new Preprocessing.MaxAbsScaler();
    case 'robust': return new Preprocessing.RobustScaler();
    case 'normalizer': return new Preprocessing.Normalizer();
  }
}

function middleHalf(values: number[]) {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length * 0.75)] - sorted[Math.floor(sorted.length * 0.25)];
}

function compareScalers({ scaler, income, neighbors, seed }: ScaleInput): ScaleOutput {
  const train = drawCustomers(120, seed);
  const test = drawCustomers(400, seed + 1000);
  train.X[0][0] = income;
  let scaled = train.X;
  const results = (Object.keys(scalerNames) as Scaler[]).map(candidate => {
    const model = createScaler(candidate);
    model.fit(train.X);
    const XTrain = model.transform(train.X);
    if (candidate === scaler) scaled = XTrain;
    return {
      scaler: candidate,
      income: middleHalf(XTrain.map(row => row[0])),
      age: middleHalf(XTrain.map(row => row[1])),
      accuracy: neighborAccuracy(XTrain, train.y, model.transform(test.X), test.y, neighbors),
    };
  });
  return { scaler, raw: train.X, scaled, labels: train.y, results };
}

const curve = (x: number) => 2.2 * Math.sin(1.5 * x) * Math.exp(-x / 6) + 0.25 * x;

function fitSpline({ knots, degree, placement, extrapolation, seed }: SplineInput): SplineOutput {
  const random = createRandom(seed);
  // Twice as many samples on the left, so that evenly spaced knots differ from quantiles.
  const samples = Array.from({ length: 90 }, (_, index) => {
    const x = index % 3 ? random() * 4 : 4 + random() * 6;
    return [x, curve(x) + normal(random) * 0.35];
  });
  const X = samples.map(([x]) => [x]);
  const y = samples.map(row => row[1]);
  const grid = Array.from({ length: 141 }, (_, index) => SPLINE_DOMAIN[0] + index / 140 * (SPLINE_DOMAIN[1] - SPLINE_DOMAIN[0]));
  const gridRows = grid.map(x => [x]);
  const transformer = new utils.SplineTransformer({ nKnots: knots, degree, knots: placement, extrapolation });
  const model = new Linear.RidgeRegression({ alpha: 0.01 });
  model.fit(transformer.fitTransform(X), y);
  const basisRows = transformer.transform(gridRows);
  const spline = model.predict(basisRows);
  const straight = new Linear.LinearRegression();
  straight.fit(X, y);
  const line = straight.predict(gridRows);
  const range: [number, number] = [Math.min(...X.map(row => row[0])), Math.max(...X.map(row => row[0]))];
  const truth = grid.map(curve);
  const inside = grid.map((x, index) => x >= range[0] && x <= range[1] ? index : -1).filter(index => index >= 0);
  const at = (values: number[]) => inside.map(index => values[index]);
  return {
    samples, grid, truth, spline, line, range,
    basis: basisRows[0].map((_, column) => basisRows.map(row => row[column])),
    rmse: { spline: rmse(at(spline), at(truth)), line: rmse(at(line), at(truth)) },
  };
}

function encodeTargets({ categories, effect, smooth, seed }: EncodeInput): EncodeOutput {
  const random = createRandom(seed);
  const effects = Array.from({ length: categories }, () => normal(random) * effect);
  const draw = (size: number) => {
    const X: string[][] = [];
    const y: number[] = [];
    for (let i = 0; i < size; i++) {
      const category = Math.floor(random() * categories);
      X.push([`city ${category}`]);
      y.push(effects[category] + normal(random));
    }
    return { X, y };
  };
  const train = draw(240);
  const fresh = draw(1500);
  const encoder = new utils.TargetEncoder({ targetType: 'continuous', smooth, cv: 5, randomState: 7 });
  const crossFitted = encoder.fitTransform(train.X, train.y).map(row => row[0]);
  // fitTransform leaves the encoder fitted on all rows, so transform reproduces the leaky encoding.
  const naive = encoder.transform(train.X).map(row => row[0]);
  return {
    target: train.y, naive, crossFitted,
    correlation: {
      naive: correlate(naive, train.y),
      crossFitted: correlate(crossFitted, train.y),
      fresh: correlate(encoder.transform(fresh.X).map(row => row[0]), fresh.y),
    },
  };
}

const CLASS_SIZES = [32, 20, 8];
const CLASS_CENTERS = [[0, 0], [1.9, 1], [0.4, 2.4]];

function splitRows({ mode, testSize, randomState }: SplitInput): SplitOutput {
  const random = createRandom(11);
  const labels = CLASS_SIZES.flatMap((size, label) => Array<number>(size).fill(label));
  const rows = labels.map((label, index) => ({ index, features: CLASS_CENTERS[label].map(center => center + normal(random) * 0.75) }));
  const evaluate = (seed: number) => {
    const { XTrain, XTest, yTrain, yTest } = Sampling.trainTestSplit(rows, labels, {
      testSize, shuffle: mode !== 'ordered', randomState: seed, ...(mode === 'stratified' && { stratify: labels }),
    });
    const accuracy = neighborAccuracy(XTrain.map(row => row.features), yTrain!, XTest.map(row => row.features), yTest!, 5);
    return { held: new Set(XTest.map(row => row.index)), accuracy };
  };
  const { held, accuracy } = evaluate(randomState);
  return {
    labels, accuracy,
    test: rows.map(row => held.has(row.index)),
    accuracies: Array.from({ length: SEEDS }, (_, index) => evaluate(index + 1).accuracy),
  };
}

function drawSamples({ size, seed }: DrawInput): DrawOutput {
  const random = createRandom(5);
  // Right-skewed waiting times in minutes.
  const values = Array.from({ length: 40 }, () => Math.round(2 + 9 * -Math.log(1 - random() * 0.98)));
  const rows = values.map((value, index) => ({ value, index }));
  const generator = utils.createRandomGenerator(seed);
  const draws = Array.from({ length: 300 }, () => Sampling.std(rows, size, generator));
  const sampleMeans = draws.map(draw => average(draw.map(row => row.value)));
  const chosen = new Set(draws[0].map(row => row.index));
  return { values, picked: rows.map(row => chosen.has(row.index)), mean: average(values), sampleMean: sampleMeans[0], sampleMeans };
}

// Stat.entropy([4, 0]) is NaN because of 0 * log2(0), so empty classes are left out. They do not change the entropy.
const impurityOf = (criterion: Criterion, counts: number[]) => Stat[criterion](counts.filter(count => count > 0)) + 0;

function measureSplit({ criterion, left, right }: ImpurityInput): ImpurityOutput {
  const node = (counts: Counts): Node | null => counts[0] + counts[1] > 0
    ? { counts, probabilities: Stat.freqs2Probs(counts), impurity: impurityOf(criterion, counts) }
    : null;
  const size = (counts: Counts) => counts[0] + counts[1];
  const nodes = {
    parent: node([left[0] + right[0], left[1] + right[1]]),
    left: node(left),
    right: node(right),
  };
  const total = size(left) + size(right);
  return {
    criterion, ...nodes,
    curve: Array.from({ length: 101 }, (_, index) => impurityOf(criterion, [index, 100 - index])),
    gain: nodes.parent
      && nodes.parent.impurity - (size(left) * (nodes.left?.impurity ?? 0) + size(right) * (nodes.right?.impurity ?? 0)) / total,
  };
}

function summarize(values: number[]): Summary {
  const mode = Stat.mode(values);
  const count = (value: number) => values.filter(candidate => candidate === value).length;
  const modeCount = count(mode);
  return { mean: Stat.mean(values), mode, modeCount, tied: [...new Set(values)].filter(value => count(value) === modeCount).length };
}

function impute({ missing, correlation, rounds, seed }: ImputeInput): ImputeOutput {
  const random = createRandom(seed);
  const size = 160;
  const X = Array.from({ length: size }, () => {
    const shared = normal(random);
    return Array.from({ length: FEATURES }, () => Math.sqrt(correlation) * shared + Math.sqrt(1 - correlation) * normal(random));
  });
  const removed = X.map(row => row.map(() => random() < missing));
  const observed = X.map((row, i) => row.map((value, j) => removed[i][j] ? NaN : value));
  const imputer = new Impute.IterativeImputer({ maxIter: rounds, randomState: 7 });
  const iterative = imputer.fitTransform(observed);
  const mean = new Preprocessing.SimpleImputer({ strategy: 'mean' }).fitTransform(observed);
  const cells: ImputeOutput['cells'] = [];
  X.forEach((row, i) => row.forEach((truth, j) => {
    if (removed[i][j]) cells.push({ truth, mean: mean[i][j], iterative: iterative[i][j] });
  }));
  const pairs = (matrix: number[][]) => {
    const columns = matrix[0].map((_, j) => matrix.map(row => row[j]));
    return average(columns.flatMap((a, i) => columns.slice(i + 1).map(b => correlate(a, b) ?? 0)));
  };
  const truth = cells.map(cell => cell.truth);
  return {
    cells, rounds: imputer.nIter, maxIter: rounds,
    rmse: { mean: rmse(cells.map(cell => cell.mean), truth), iterative: rmse(cells.map(cell => cell.iterative), truth) },
    correlation: { truth: pairs(X), mean: pairs(mean), iterative: pairs(iterative) },
  };
}

function generate(input: DatasetInput): DatasetOutput {
  const props = datasetProps(input);
  if (input.generator === 'makeRegression') {
    const { X, y, coef } = Datasets.makeRegression(props);
    const model = new Linear.LinearRegression();
    model.fit(X, y as number[]);
    return {
      generator: input.generator, X, y: y as number[], testRows: 0, accuracy: null,
      line: { slope: (coef as number[])[0], estimate: model.coef[0], intercept: input.values.bias },
    };
  }
  const { X, y } = Datasets[input.generator](props);
  const { XTrain, XTest, yTrain, yTest } = Sampling.trainTestSplit(X, y, { testSize: 0.3, randomState: 7 });
  const linear = new Linear.LogisticRegression();
  linear.fit(XTrain, yTrain!);
  return {
    generator: input.generator, X, y, testRows: XTest.length, line: null,
    accuracy: {
      linear: average(linear.predict(XTest).map((label, index) => Number(label === yTest![index]))),
      neighbors: neighborAccuracy(XTrain, yTrain!, XTest, yTest!, 5),
    },
  };
}

export function run(input: Input): Output {
  switch (input.kind) {
    case 'scale': return compareScalers(input);
    case 'spline': return fitSpline(input);
    case 'encode': return encodeTargets(input);
    case 'split': return splitRows(input);
    case 'draw': return drawSamples(input);
    case 'impurity': return measureSplit(input);
    case 'summary': return {
      before: input.values.length ? summarize(input.values) : null,
      after: summarize([...input.values, input.extra]),
    } satisfies SummaryOutput;
    case 'impute': return impute(input);
    case 'dataset': return generate(input);
  }
}

const keys = <Key extends string>(names: Record<Key, unknown>) => Object.keys(names) as Key[];

export function smokeInputs(id: string): Input[] {
  switch (id) {
    case 'feature-scaling': return keys(scalerNames).flatMap((scaler): Input[] => [
      { kind: 'scale', scaler, income: 60000, neighbors: 7, seed: 1 },
      { kind: 'scale', scaler, income: 5000, neighbors: 1, seed: 2 },
      { kind: 'scale', scaler, income: 100000, neighbors: 25, seed: 3 },
    ]);
    case 'spline-and-target-encoder': return [
      ...keys<Knots>(knotNames).flatMap(placement => keys<Extrapolation>(extrapolationNames).flatMap(extrapolation =>
        [[2, 0], [2, 3], [7, 3], [15, 0], [15, 3]].map(([knots, degree]): Input => ({ kind: 'spline', knots, degree, placement, extrapolation, seed: 1 })))),
      ...[2, 60, 120].flatMap(categories => [0, 2].flatMap(effect => [0, 2, 50].map((smooth): Input =>
        ({ kind: 'encode', categories, effect, smooth, seed: 1 })))),
    ];
    case 'sampling': return [
      ...keys<SplitMode>(splitNames).flatMap(mode => [0.1, 0.25, 0.6].flatMap(testSize => [1, SEEDS].map((randomState): Input =>
        ({ kind: 'split', mode, testSize, randomState })))),
      ...[1, 8, 40].map((size): Input => ({ kind: 'draw', size, seed: 1 })),
    ];
    case 'impurity-and-averages': return [
      ...(['entropy', 'gini'] as const).flatMap(criterion => ([
        [[24, 6], [6, 24]], [[0, 0], [0, 0]], [[0, 0], [40, 0]], [[40, 0], [0, 40]], [[40, 40], [40, 40]],
      ] as [Counts, Counts][]).map(([left, right]): Input => ({ kind: 'impurity', criterion, left, right }))),
      { kind: 'summary', values: [2, 3, 3, 4, 4, 4, 5, 6], extra: 60 },
      { kind: 'summary', values: [], extra: 0 },
      { kind: 'summary', values: [1, 1, 2, 2], extra: 100 },
    ];
    case 'iterative-imputer': return [0.05, 0.3, 0.7].flatMap(missing => [0, 0.8, 0.95].flatMap(correlation => [0, 1, 10].map((rounds): Input =>
      ({ kind: 'impute', missing, correlation, rounds, seed: 1 }))));
    case 'synthetic-datasets': return keys<Generator>(generators).flatMap(generator => {
      const { options } = generators[generator];
      const at = (key: 'min' | 'max') => Object.fromEntries(options.map(option => [option.key, option[key]]));
      return [initialValues(generator), at('min'), at('max')].flatMap(values => [40, 200, 400].map((size): Input =>
        ({ kind: 'dataset', generator, size, randomState: 42, values })));
    });
    default: return [];
  }
}
