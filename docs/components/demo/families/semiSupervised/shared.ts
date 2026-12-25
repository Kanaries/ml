import { createRandom, normal } from '../../data';

export const datasetNames = {
  moons: 'Two moons',
  rings: 'Two rings',
  clusters: 'Small and large cluster',
} as const;
export const graphNames = {
  knn7: 'knn, 7 neighbors',
  rbf5: 'rbf, gamma 5',
  rbf20: 'rbf, gamma 20 (library default)',
  rbf100: 'rbf, gamma 100',
} as const;
export const baseNames = {
  gaussianProcess: 'GaussianProcessClassifier',
  bayes: 'GaussianNB',
} as const;

export type Dataset = keyof typeof datasetNames;
export type Graph = keyof typeof graphNames;
export type Base = keyof typeof baseNames;

export type PropagateInput = { kind: 'propagate'; dataset: Dataset; graph: Graph; perClass: number; steps: number; seed: number };
export type SpreadInput = { kind: 'spread'; dataset: Dataset; perClass: number; alpha: number; wrong: number; seed: number };
export type SelfTrainInput = { kind: 'selfTrain'; dataset: Dataset; base: Base; perClass: number; threshold: number; seed: number };
export type Input = PropagateInput | SpreadInput | SelfTrainInput;

/** `given` is the label that the models see: -1 if there is none, and not always the true one. */
export type Sample = { x: number; y: number; label: number; given: number };
/** Predicted classes, with -1 where no label has arrived. */
export type Fitted = { predicted: number[]; grid: number[]; correct: number };
type Common = { dataset: Dataset; samples: Sample[]; columns: number; rows: number; unlabeled: number };
export type PropagateOutput = Common & { model: Fitted; baseline: Fitted; steps: number };
export type SpreadOutput = Common & {
  model: Fitted;
  propagation: Fitted;
  baselineCorrect: number;
  /** Wrong labels that LabelSpreading replaced with the true class, and right ones that it replaced. */
  repaired: number;
  damaged: number;
};
export type Round = { added: number; correct: number };
export type SelfTrainOutput = Common & { model: Fitted; baseline: Fitted; rounds: Round[]; left: number; termination: string };

export const STEPS = [1, 3, 10, 30, 100, 300, 1000];
export const ALPHAS = [0.05, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99];

export function domains(dataset: Dataset): { x: readonly [number, number]; y: readonly [number, number] } {
  if (dataset === 'moons') return { x: [-1.5, 2.5], y: [-1.4, 1.9] };
  return { x: [-2, 2], y: [-1.65, 1.65] };
}

const SAMPLES = 160;

/** The labeled points are drawn at random; `wrong` of them get the other class. */
export function makeSamples(dataset: Dataset, perClass: number, wrong: number, seed: number): Sample[] {
  const random = createRandom(5);
  const samples = Array.from({ length: SAMPLES }, (_, index): Sample => {
    const label = index % 2;
    const position = (index + random()) / SAMPLES;
    const [dx, dy] = [normal(random), normal(random)];
    let x: number;
    let y: number;
    if (dataset === 'moons') {
      const angle = Math.PI * position;
      x = (label ? 1 - Math.cos(angle) : Math.cos(angle)) + 0.09 * dx;
      y = (label ? 0.5 - Math.sin(angle) : Math.sin(angle)) + 0.09 * dy;
    } else if (dataset === 'rings') {
      const angle = 2 * Math.PI * position;
      const radius = label ? 0.5 : 1.2;
      x = radius * Math.cos(angle) + 0.09 * dx;
      y = radius * Math.sin(angle) + 0.09 * dy;
    } else {
      x = label ? 0.8 + 0.2 * dx : -0.4 + 0.6 * dx;
      y = label ? 0.5 + 0.2 * dy : -0.1 + 0.6 * dy;
    }
    return { x, y, label, given: -1 };
  });
  const pick = createRandom(seed * 31);
  for (let count = 0; count < 2 * perClass;) {
    const sample = samples[2 * Math.floor(pick() * SAMPLES / 2) + count % 2];
    if (sample.given !== -1) continue;
    sample.given = count < wrong ? 1 - sample.label : sample.label;
    count++;
  }
  return samples;
}
