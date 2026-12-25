'use client';

import type { ComponentType } from 'react';
import type { DemoViewProps } from '../../types';
import { BernoulliDemo, CategoricalDemo, ComplementDemo, MultinomialDemo } from './BayesViews';
import { TopicDemo } from './TopicView';
import { CountDemo, HashDemo } from './VectorizerViews';

const demos: Record<string, ComponentType> = {
  'count-vectorizer': CountDemo,
  'hashing-and-dict-vectorizers': HashDemo,
  'latent-dirichlet-allocation': TopicDemo,
  'multinomial-nb': MultinomialDemo,
  'bernoulli-nb': BernoulliDemo,
  'complement-nb': ComplementDemo,
  'categorical-nb': CategoricalDemo,
};

export default function TextView({ id }: DemoViewProps) {
  const Demo = demos[id];
  return <Demo />;
}
