import type { ComponentType } from 'react';
import type { DemoMeta, DemoViewProps } from './types';
import anomaly from './families/anomaly/demos.json';
import embeddings from './families/embeddings/demos.json';
import manifold from './families/manifold/demos.json';
import mixture from './families/mixture/demos.json';
import multiclass from './families/multiclass/demos.json';
import preprocessing from './families/preprocessing/demos.json';
import projection from './families/projection/demos.json';
import runnable from './families/runnable/demos.json';
import selection from './families/selection/demos.json';
import semiSupervised from './families/semiSupervised/demos.json';
import neuralNetwork from './families/neuralNetwork/demos.json';
import boosting from './families/boosting/demos.json';
import svm from './families/svm/demos.json';
import density from './families/density/demos.json';
import text from './families/text/demos.json';

type View = { default: ComponentType<DemoViewProps> };

const families: { demos: DemoMeta[]; load: () => Promise<View> }[] = [
  { demos: anomaly, load: () => import('./families/anomaly/View') },
  { demos: embeddings, load: () => import('./families/embeddings/View') },
  { demos: manifold, load: () => import('./families/manifold/View') },
  { demos: mixture, load: () => import('./families/mixture/View') },
  { demos: multiclass, load: () => import('./families/multiclass/View') },
  { demos: preprocessing, load: () => import('./families/preprocessing/View') },
  { demos: projection, load: () => import('./families/projection/View') },
  { demos: runnable, load: () => import('./families/runnable/View') },
  { demos: selection, load: () => import('./families/selection/View') },
  { demos: semiSupervised, load: () => import('./families/semiSupervised/View') },
  { demos: neuralNetwork, load: () => import('./families/neuralNetwork/View') },
  { demos: boosting, load: () => import('./families/boosting/View') },
  { demos: svm, load: () => import('./families/svm/View') },
  { demos: density, load: () => import('./families/density/View') },
  { demos: text, load: () => import('./families/text/View') },
];

export const registry = new Map(
  families.flatMap(({ demos, load }) => demos.map(meta => [meta.id, { meta, load }] as const)),
);
