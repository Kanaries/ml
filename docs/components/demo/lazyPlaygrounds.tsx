'use client';

import type { ComponentType } from 'react';
import { LazyMount } from './LazyMount';

/** Same component, loaded only when the reader scrolls near it. API pages import playgrounds from here. */
function lazyPlayground<Props extends object>(name: string, load: () => Promise<ComponentType<Props>>) {
  const loadModule = () => load().then(component => ({ default: component }));
  return function LazyPlayground(props: Props) {
    return <LazyMount name={name} load={loadModule} props={props} />;
  };
}

export const RegressionPlayground = lazyPlayground('RegressionPlayground', () => import('../regressionPlayground').then(m => m.RegressionPlayground));
export const ClusteringPlayground = lazyPlayground('ClusteringPlayground', () => import('../clusteringPlayground').then(m => m.ClusteringPlayground));
export const DecisionTreePlayground = lazyPlayground('DecisionTreePlayground', () => import('../decisionTreePlayground').then(m => m.DecisionTreePlayground));
export const ClusteringComparison = lazyPlayground('ClusteringComparison', () => import('../clusters').then(m => m.default));
export const LogisticRegressionDemo = lazyPlayground('LogisticRegressionDemo', () => import('../logisticRegression').then(m => m.default));
export const ClassifierBoundaryPlayground = lazyPlayground('ClassifierBoundaryPlayground', () => import('../playground/ClassifierBoundaryPlayground').then(m => m.ClassifierBoundaryPlayground));
export const KMeansPlayground = lazyPlayground('KMeansPlayground', () => import('../playground/KMeansPlayground').then(m => m.KMeansPlayground));
export const KnnPlayground = lazyPlayground('KnnPlayground', () => import('../playground/KnnPlayground').then(m => m.KnnPlayground));
export const PcaPlayground = lazyPlayground('PcaPlayground', () => import('../playground/PcaPlayground').then(m => m.PcaPlayground));
export const RandomForestPlayground = lazyPlayground('RandomForestPlayground', () => import('../playground/RandomForestPlayground').then(m => m.RandomForestPlayground));
export const IsolationForestDemo = lazyPlayground('IsolationForestDemo', () => import('../playground/IsolationForestDemo').then(m => m.IsolationForestDemo));
export const CrossValidationPlayground = lazyPlayground('CrossValidationPlayground', () => import('../playground/CrossValidationPlayground').then(m => m.CrossValidationPlayground));
export const ConfusionMatrixCalculator = lazyPlayground('ConfusionMatrixCalculator', () => import('../tools/ConfusionMatrixCalculator').then(m => m.ConfusionMatrixCalculator));
export const RocAucCalculator = lazyPlayground('RocAucCalculator', () => import('../tools/RocAucCalculator').then(m => m.RocAucCalculator));
export const TfidfCalculator = lazyPlayground('TfidfCalculator', () => import('../tools/TfidfCalculator').then(m => m.TfidfCalculator));
