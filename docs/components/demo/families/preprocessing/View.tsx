'use client';

import type { DemoViewProps } from '../../types';
import { DatasetsDemo } from './DatasetsDemo';
import { EncodersDemo } from './EncodersDemo';
import { ImputerDemo } from './ImputerDemo';
import { SamplingDemo } from './SamplingDemo';
import { ScalingDemo } from './ScalingDemo';
import { StatDemo } from './StatDemo';

export default function PreprocessingView({ id }: DemoViewProps) {
  if (id === 'spline-and-target-encoder') return <EncodersDemo />;
  if (id === 'sampling') return <SamplingDemo />;
  if (id === 'impurity-and-averages') return <StatDemo />;
  if (id === 'iterative-imputer') return <ImputerDemo />;
  if (id === 'synthetic-datasets') return <DatasetsDemo />;
  return <ScalingDemo />;
}
