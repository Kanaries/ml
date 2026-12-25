import { NeuralNetwork } from '@kanaries/ml';
import { gridPoints } from '../../data';
import {
  ALPHAS, DEFAULTS, DOMAIN, HOLDOUT, activationNames, datasetNames, makePoints,
  type Activation, type Dataset, type Input, type Judged, type Output, type Point,
} from './shared';

const COLUMNS = 80;
const ROWS = 64;
const GRID = gridPoints(DOMAIN, DOMAIN, COLUMNS, ROWS);

const toRows = (points: Point[]) => points.map(({ x, y }) => [x, y]);
const probabilities = (model: NeuralNetwork.MLPClassifier, X: number[][]) => model.predictProba(X).map(row => row[1]);

function fit(train: Point[], { layers, neurons, activation, alpha, epochs, seed }: Input) {
  const model = new NeuralNetwork.MLPClassifier({
    // MLPClassifier needs a hidden layer. One identity unit passes on a weighted sum of the
    // inputs, so this network can draw the same straight boundaries as one without a hidden layer.
    hiddenLayerSizes: layers ? new Array<number>(layers).fill(neurons) : [1],
    activation: layers ? activation : 'identity',
    alpha,
    batchSize: 16,
    learningRateInit: 0.01,
    maxIter: epochs,
    // Never stop early. With a fixed seed, a fit of n epochs is then the state that a longer
    // fit passes through at epoch n, which is what the training playback shows.
    nIterNoChange: epochs,
    randomState: seed,
  });
  model.fit(toRows(train), train.map(point => point.label));
  return model;
}

function judge(points: Point[], probability: number[]): Judged[] {
  return points.map((point, index) => ({ ...point, missed: Number(probability[index] >= 0.5) !== point.label }));
}

const accuracy = (points: Judged[]) => points.filter(point => !point.missed).length / points.length;

function logLoss(points: Point[], probability: number[]) {
  const total = points.reduce((sum, { label }, index) => {
    const ofTrueClass = label ? probability[index] : 1 - probability[index];
    return sum - Math.log(Math.max(ofTrueClass, 1e-10));
  }, 0);
  return total / points.length;
}

/** The serialized model is the public way to the fitted weights. */
function readWeights(model: NeuralNetwork.MLPClassifier, layers: number): number[][][] | null {
  const state = model.toJSON().state as { coefsState?: number[][][] };
  const weights = state.coefsState;
  if (!Array.isArray(weights)) return null;
  // Without a hidden layer, multiply the two steps through the identity unit.
  return layers ? weights : [weights[0].map(([into]) => [into * weights[1][0][0]])];
}

export function run(input: Input): Output {
  const train = makePoints(input.dataset, input.size, 11);
  const holdout = makePoints(input.dataset, HOLDOUT, 1012);
  const holdoutRows = toRows(holdout);
  const model = fit(train, input);
  const holdoutProbability = probabilities(model, holdoutRows);
  const judgedTrain = judge(train, probabilities(model, toRows(train)));
  const judgedHoldout = judge(holdout, holdoutProbability);
  // The reference line depends on the data only, so it stays put while the network changes.
  const line = input.layers ? fit(train, { ...DEFAULTS, layers: 0 }) : null;
  return {
    input,
    train: judgedTrain,
    holdout: judgedHoldout,
    columns: COLUMNS,
    rows: ROWS,
    grid: probabilities(model, GRID),
    line: line && { grid: probabilities(line, GRID), accuracy: accuracy(judge(holdout, probabilities(line, holdoutRows))) },
    trainAccuracy: accuracy(judgedTrain),
    holdoutAccuracy: accuracy(judgedHoldout),
    holdoutLoss: logLoss(holdout, holdoutProbability),
    lossCurve: model.lossCurve,
    weights: readWeights(model, input.layers),
  };
}

export function smokeInputs(_id: string): Input[] {
  const largest: Input = { ...DEFAULTS, layers: 3, neurons: 12, epochs: 400, alpha: 0 };
  return [
    DEFAULTS,
    ...(Object.keys(datasetNames) as Dataset[]).flatMap(dataset => [0, 1, 2].map(layers => ({ ...DEFAULTS, dataset, layers }))),
    ...(Object.keys(activationNames) as Activation[]).map(activation => ({ ...DEFAULTS, activation, layers: 3 })),
    ...ALPHAS.map(alpha => ({ ...DEFAULTS, alpha })),
    { ...DEFAULTS, layers: 0, epochs: 1, size: 20 },
    { ...DEFAULTS, neurons: 1, epochs: 1 },
    { ...largest, size: 20 },
    { ...largest, size: 20, alpha: 1 },
    { ...largest, size: 200 },
    { ...largest, size: 200, activation: 'logistic', seed: 9 },
  ];
}
