'use client';

import { useMemo, useState } from 'react';
import type { DemoViewProps } from '../../types';
import {
  Button, Card, Columns, DataTable, DemoLayout, fixed, Legend, Mark, Metrics, Plot,
  RangeControl, SelectControl, SERIES, toOptions, type PlotScale,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { Components, inUse, mixtureStyles, percent, Tag, WeightBars } from './parts';
import {
  covarianceNames, differenceNames, MAX_COMPONENTS, priorNames, PRUNE_GROUPS, shapeNames, SURE, X_DOMAIN, Y_DOMAIN,
  type CompareInput, type CompareOutput, type CovarianceType, type Difference, type Prior, type PruneInput, type PruneOutput,
  type Sample, type SelectFit, type SelectInput, type SelectOutput, type Shape,
} from './shared';

const COVARIANCES = toOptions(covarianceNames);
const SHAPES = toOptions(shapeNames);
const PRIORS = toOptions(priorNames);
const DIFFERENCES = toOptions(differenceNames);

const lowest = (fits: SelectFit[]) => fits.reduce((best, fit) => fit.bic < best.bic ? fit : best);

function Criteria({ fits, current }: { fits: SelectFit[]; current: SelectFit }) {
  const own = fits.filter(fit => fit.type === current.type);
  const best = lowest(own);
  // One range for all covariance types, so that switching the type moves the curves and not the axis.
  const values = fits.flatMap(fit => [fit.aic, fit.bic]);
  const margin = (Math.max(...values) - Math.min(...values)) * 0.06;
  const line = (scale: PlotScale, key: 'aic' | 'bic') => own.map(fit => `${scale.x(fit.count)},${scale.y(fit[key])}`).join(' ');
  return (
    <Card title={`BIC and AIC of covarianceType '${current.type}' (lower is better)`}>
      <Plot title={`BIC and AIC with 1 to ${MAX_COMPONENTS} components, lowest BIC with ${best.count}`} height={230}
        xDomain={[0.7, MAX_COMPONENTS + 0.3]} yDomain={[Math.min(...values) - margin, Math.max(...values) + margin]} xLabel="Components">
        {scale => <>
          <line x1={scale.x(current.count)} x2={scale.x(current.count)} y1={scale.top} y2={scale.top + scale.height} stroke="currentColor" strokeOpacity={0.45} strokeDasharray="3 4" />
          <polyline points={line(scale, 'aic')} fill="none" stroke={SERIES[1]} strokeWidth={2} strokeDasharray="6 4" />
          <polyline points={line(scale, 'bic')} fill="none" stroke={SERIES[0]} strokeWidth={2} />
          {own.map(fit => <Mark key={`a${fit.count}`} x={scale.x(fit.count)} y={scale.y(fit.aic)} series={1} title={`AIC ${fixed(fit.aic, 0)}`} />)}
          {own.map(fit => <Mark key={`b${fit.count}`} x={scale.x(fit.count)} y={scale.y(fit.bic)} series={0} title={`BIC ${fixed(fit.bic, 0)}`} />)}
          <circle cx={scale.x(best.count)} cy={scale.y(best.bic)} r={9} fill="none" stroke="currentColor" strokeWidth={1.6} />
        </>}
      </Plot>
      <Legend items={[
        { label: 'BIC', color: SERIES[0] },
        { label: 'AIC (dashed)', color: SERIES[1], shape: 'diamond' },
        { label: 'Lowest BIC of this type', color: 'currentColor', shape: 'ring' },
      ]} />
    </Card>
  );
}

function SelectDemo() {
  const [type, setType] = useState<CovarianceType>('full');
  const [count, setCount] = useState(3);
  const [shape, setShape] = useState<Shape>('tilted');
  const [seed, setSeed] = useState(1);
  const input = useMemo<SelectInput>(() => ({ kind: 'select', shape, seed }), [shape, seed]);
  const { output, error, pending } = useEngine<SelectInput, SelectOutput>('mixture', input);
  const current = output?.fits.find(fit => fit.type === type && fit.count === count);
  const best = output && lowest(output.fits);
  const shared = current?.confidence.filter(confidence => confidence < SURE).length;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="covarianceType" value={type} options={COVARIANCES} onChange={setType} />
        <RangeControl label="nComponents" value={count} min={1} max={MAX_COMPONENTS} onChange={setCount} />
        <SelectControl label="Clusters in the data" value={shape} options={SHAPES} onChange={setShape} />
        <Button onClick={() => setSeed(value => value + 1)}>New sample</Button>
      </>}
      hint="Three groups are drawn each time. Switch to spherical and the circles no longer follow the tilted clusters, so BIC rises. Then change the clusters and see which covariance type has the lowest BIC."
    >
      {output && current && best && <>
        <Card>
          <Plot title={`Points and 95% ellipses of ${count} ${type} components`} xDomain={X_DOMAIN} yDomain={Y_DOMAIN} xLabel="Feature 1" yLabel="Feature 2">
            {scale => <>
              {output.samples.map(({ x, y }, index) => (
                <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={current.labels[index]} hollow={current.confidence[index] < SURE}
                  title={`Component ${current.labels[index] + 1}, probability ${percent(current.confidence[index])}`} />
              ))}
              <Components scale={scale} components={current.components} />
            </>}
          </Plot>
          <Legend items={[
            { label: 'Color and shape: most likely component' },
            { label: 'Hollow: that component has less than 90% probability' },
            { label: 'Ellipse: 95% of a component' },
          ]} />
        </Card>
        <Metrics items={[
          { label: 'BIC of this model', value: fixed(current.bic, 0) },
          { label: 'Lowest BIC of all 24 models', value: fixed(best.bic, 0), note: `${best.type}, ${best.count} components` },
          { label: 'Points shared between components', value: shared, note: `of ${output.samples.length}` },
        ]} />
        <Criteria fits={output.fits} current={current} />
        <DataTable caption="BIC of each covariance type" columns={['covarianceType', `BIC with ${count}`, `Lowest BIC, 1 to ${MAX_COMPONENTS}`, 'Reached with']}
          rows={COVARIANCES.map(({ value }) => {
            const own = output.fits.filter(fit => fit.type === value);
            const ownBest = lowest(own);
            return [value, fixed(own[count - 1].bic, 0), `${fixed(ownBest.bic, 0)}${ownBest === best ? ' (lowest)' : ''}`, ownBest.count];
          })} />
      </>}
    </DemoLayout>
  );
}

function PruneDemo() {
  const [count, setCount] = useState(8);
  const [prior, setPrior] = useState<Prior>('dirichletDistribution');
  const [exponent, setExponent] = useState(-1);
  const [seed, setSeed] = useState(1);
  const input = useMemo<PruneInput>(
    () => ({ kind: 'prune', count, prior, concentration: 10 ** exponent, seed }),
    [count, prior, exponent, seed],
  );
  const { output, error, pending } = useEngine<PruneInput, PruneOutput>('mixture', input);
  const models = output && [
    { name: 'BayesianGaussianMixture', short: 'Bayesian', fit: output.bayesian },
    { name: 'GaussianMixture', short: 'Plain', fit: output.plain },
  ];
  const largest = models ? Math.max(...models.flatMap(({ fit }) => fit.components.map(component => component.weight))) : 1;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="nComponents of both" value={count} min={1} max={8} onChange={setCount} />
        <SelectControl label="weightConcentrationPriorType" value={prior} options={PRIORS} onChange={setPrior} />
        <RangeControl label="weightConcentrationPrior" value={exponent} min={-3} max={3} format={value => String(10 ** value)} onChange={setExponent} />
        <Button onClick={() => setSeed(value => value + 1)}>New sample</Button>
      </>}
      hint={`The data has ${PRUNE_GROUPS} groups. Raise the concentration to 100 or more: surplus components take points again, several of them in the same group, and the prior pulls all weights towards equal. With dirichletProcess, the library default, the surplus stays without points on this data even then.`}
    >
      {models && <>
        <Columns>
          {models.map(({ name, fit }) => (
            <Card title={name} key={name}>
              <Plot title={`${name}: ${inUse(fit)} of ${fit.components.length} components have points`} xDomain={X_DOMAIN} yDomain={Y_DOMAIN}>
                {scale => <>
                  {output!.samples.map(({ x, y }, index) => <Mark key={index} x={scale.x(x)} y={scale.y(y)} series={fit.labels[index]} size={4.5} title={`Component ${fit.labels[index] + 1}`} />)}
                  <Components scale={scale} components={fit.components} points={fit.points} />
                </>}
              </Plot>
              <WeightBars label={`Weights of ${name}`} fit={fit} largest={largest} />
            </Card>
          ))}
        </Columns>
        <Legend items={[
          { label: 'Bars: weight of each component, largest first' },
          { label: 'Points: samples that most likely belong to it' },
          { label: 'Ellipse: 95% of a component, dashed if it has no points, left out below a weight of 1%' },
        ]} />
        <Metrics items={models.flatMap(({ short, fit }) => [
          { label: `${short}: components with points`, value: inUse(fit), note: `of ${fit.components.length}` },
          { label: `${short}: adjusted Rand index`, value: fixed(fit.agreement), note: '1 matches the groups' },
        ])} />
      </>}
    </DemoLayout>
  );
}

function Assigned({ scale, samples, labels, unsure }: { scale: PlotScale; samples: Sample[]; labels: number[]; unsure?: boolean[] }) {
  return samples.map(({ x, y, group }, index) => (
    <g key={index}>
      <Mark x={scale.x(x)} y={scale.y(y)} series={labels[index]} size={4.5} hollow={unsure?.[index]} />
      {labels[index] !== group && <circle cx={scale.x(x)} cy={scale.y(y)} r={8.5} fill="none" stroke="currentColor" strokeWidth={1.1} />}
    </g>
  ));
}

function Crosshair({ scale, at }: { scale: PlotScale; at: Sample }) {
  const x = scale.x(at.x);
  const y = scale.y(at.y);
  return (
    <path d={`M${x} ${scale.top}V${y - 13}M${x} ${y + 13}V${scale.top + scale.height}M${scale.left} ${y}H${x - 13}M${x + 13} ${y}H${scale.left + scale.width}`}
      stroke="currentColor" strokeWidth={1.4} strokeDasharray="5 4" />
  );
}

function CompareDemo() {
  const [difference, setDifference] = useState<Difference>('stretched');
  const [ratio, setRatio] = useState(3.5);
  const [seed, setSeed] = useState(4);
  // Position in the order from least to most certain, which stays valid when the data changes.
  const [rank, setRank] = useState(0);
  const input = useMemo<CompareInput>(() => ({ kind: 'compare', difference, ratio, seed }), [difference, ratio, seed]);
  const { output, error, pending } = useEngine<CompareInput, CompareOutput>('mixture', input);
  const certainty = useMemo(() => {
    const confidence = output?.mixture.memberships.map(row => Math.max(...row)) ?? [];
    return { confidence, order: confidence.map((_, index) => index).sort((a, b) => confidence[a] - confidence[b]) };
  }, [output]);

  const last = certainty.order.length - 1;
  const position = Math.min(rank, last);
  const selected = certainty.order[position];
  const unsure = certainty.confidence.map(confidence => confidence < SURE);
  const isWrong = (labels: number[]) => (sample: Sample, index: number) => labels[index] !== sample.group;
  const errors = output ? output.samples.filter(isWrong(output.mixture.labels)).length : 0;
  const unsureErrors = output ? output.samples.filter((sample, index) => unsure[index] && isWrong(output.mixture.labels)(sample, index)).length : 0;
  const unsureCount = unsure.filter(Boolean).length;

  function pick(x: number, y: number) {
    if (!output) return;
    const distance = (index: number) => (output.samples[index].x - x) ** 2 + (output.samples[index].y - y) ** 2;
    setRank(certainty.order.reduce((best, index, next) => distance(index) < distance(certainty.order[best]) ? next : best, 0));
  }

  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Clusters" value={difference} options={DIFFERENCES} onChange={setDifference} />
        <RangeControl label={difference === 'stretched' ? 'Length to width' : 'Largest to smallest spread'} value={ratio} min={1} max={4} step={0.5}
          format={value => `${value} to 1`} onChange={setRatio} />
        <Button onClick={() => setSeed(value => value + 1)}>New sample</Button>
      </>}
      hint="At 1 to 1 both models find the groups. Raise the ratio and KMeans starts to cut through them. GaussianMixture starts from k-means clusters, so with very long clusters some samples leave it in a poor split too."
    >
      {output && <>
        <Columns>
          <Card title="KMeans: one cluster per point">
            <Plot title="Clusters of KMeans" xDomain={X_DOMAIN} yDomain={Y_DOMAIN} onPick={pick}>
              {scale => <>
                <Assigned scale={scale} samples={output.samples} labels={output.kmeans.labels} />
                <Crosshair scale={scale} at={output.samples[selected]} />
                {output.kmeans.centers.map((center, index) => <Tag key={index} scale={scale} at={center}>{index + 1}</Tag>)}
              </>}
            </Plot>
          </Card>
          <Card title="GaussianMixture: a probability per cluster">
            <Plot title="Clusters of GaussianMixture with 95% ellipses" xDomain={X_DOMAIN} yDomain={Y_DOMAIN} onPick={pick}>
              {scale => <>
                <Assigned scale={scale} samples={output.samples} labels={output.mixture.labels} unsure={unsure} />
                <Crosshair scale={scale} at={output.samples[selected]} />
                <Components scale={scale} components={output.mixture.components} />
              </>}
            </Plot>
          </Card>
        </Columns>
        <Legend items={[
          { label: 'Cluster 1', color: SERIES[0] },
          { label: 'Cluster 2', color: SERIES[1], shape: 'diamond' },
          { label: 'Cluster 3', color: SERIES[2], shape: 'square' },
          { label: 'Not in its true group', color: 'currentColor', shape: 'ring' },
          { label: 'Hollow: less than 90% certain' },
          { label: 'Dashed lines: selected point (click a plot to select another)' },
        ]} />
        <Metrics items={[
          { label: 'KMeans, adjusted Rand index', value: fixed(output.kmeans.agreement), note: '1 matches the groups' },
          { label: 'GaussianMixture, adjusted Rand index', value: fixed(output.mixture.agreement), note: '1 matches the groups' },
          {
            label: 'Points under 90% certain', value: unsureCount,
            note: `of ${output.samples.length}${errors ? `; errors among them: ${unsureErrors} of ${errors}` : ''}`,
          },
        ]} />
        <Card title={`Selected point, true group ${output.samples[selected].group + 1}`}>
          <DataTable caption="Cluster membership of the selected point" columns={['Cluster', 'KMeans', 'GaussianMixture']}
            rows={output.mixture.memberships[selected].map((probability, cluster) => [
              cluster + 1, output.kmeans.labels[selected] === cluster ? 'member' : 'no', percent(probability),
            ])} />
        </Card>
        <RangeControl label="Selected point, least certain first" value={position + 1} min={1} max={last + 1}
          format={value => `${value} of ${last + 1}`} onChange={value => setRank(value - 1)} />
      </>}
    </DemoLayout>
  );
}

export default function MixtureView({ id }: DemoViewProps) {
  if (id === 'gaussian-mixture') return <SelectDemo />;
  if (id === 'bayesian-gaussian-mixture') return <PruneDemo />;
  return <CompareDemo />;
}
