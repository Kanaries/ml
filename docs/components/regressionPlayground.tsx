'use client';

import {
  useId,
  useMemo,
  useState,
  type MouseEvent as ReactMouseEvent,
} from 'react';
import { fixed } from './demo/ui';
import { useEngine } from './demo/useEngine';
import {
  ALGORITHM_LABELS, datasetsFor, generateSamples, HINTS, INITIAL_SEED, MAX_TARGET, modelLabel, needsPositiveTargets, NOISE_RANGE, OPTION_LABELS,
  SAMPLE_RANGE, tuningConfig, VARIANTS, X_DOMAIN,
  type Dataset, type FitDetail, type RegressionInput, type RegressionOutput, type RegressionPlaygroundAlgorithm, type Sample,
} from './regressionShared';
import styles from './regressionPlayground.module.css';

export type { RegressionPlaygroundAlgorithm };

export type RegressionPlaygroundProps = {
  algorithm: RegressionPlaygroundAlgorithm;
};

const VIEW = {
  width: 700,
  height: 390,
  left: 70,
  right: 22,
  top: 22,
  bottom: 56,
};

const X_TICKS = [-3, -2, -1, 0, 1, 2, 3];

function yDomain(samples: Sample[], output: RegressionOutput | null): [number, number] {
  const values = [
    ...samples.map(sample => sample.target),
    ...output?.gridPrediction.filter(value => value !== null) ?? [],
    ...output?.reference ?? [],
    ...output?.band?.low ?? [],
    ...output?.band?.high ?? [],
  ];
  if (values.length === 0) return [-1, 1];
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const padding = Math.max((maximum - minimum) * 0.16, 0.35);
  return [minimum - padding, maximum + padding];
}

function xScale(value: number) {
  const width = VIEW.width - VIEW.left - VIEW.right;
  return Number((VIEW.left + (value - X_DOMAIN[0]) / (X_DOMAIN[1] - X_DOMAIN[0]) * width).toFixed(4));
}

function yScale(value: number, domain: [number, number]) {
  const height = VIEW.height - VIEW.top - VIEW.bottom;
  return Number((VIEW.top + (domain[1] - value) / (domain[1] - domain[0]) * height).toFixed(4));
}

function xFromView(value: number) {
  const width = VIEW.width - VIEW.left - VIEW.right;
  return X_DOMAIN[0] + (value - VIEW.left) / width * (X_DOMAIN[1] - X_DOMAIN[0]);
}

function yFromView(value: number, domain: [number, number]) {
  const height = VIEW.height - VIEW.top - VIEW.bottom;
  return domain[1] - (value - VIEW.top) / height * (domain[1] - domain[0]);
}

function predictionPaths(gridX: number[], prediction: (number | null)[], domain: [number, number]) {
  const paths: string[] = [];
  let current = '';
  prediction.forEach((value, index) => {
    if (value === null) {
      if (current) paths.push(current);
      current = '';
      return;
    }
    const command = current ? 'L' : 'M';
    current += `${command}${xScale(gridX[index]).toFixed(2)},${yScale(value, domain).toFixed(2)} `;
  });
  if (current) paths.push(current);
  return paths;
}

function bandPath(gridX: number[], { low, high }: { low: number[]; high: number[] }, domain: [number, number]) {
  const upper = gridX.map((x, index) => `${xScale(x)},${yScale(high[index], domain)}`);
  const lower = gridX.map((x, index) => `${xScale(x)},${yScale(low[index], domain)}`).reverse();
  return `M${[...upper, ...lower].join('L')}Z`;
}

function formatMetric(value: number | null | undefined) {
  return fixed(value, 3);
}

type Metric = { label: string; value: string; note?: string };

function detailMetrics(detail: FitDetail): Metric[] {
  switch (detail.kind) {
    case 'epochs':
      return [{ label: 'Training epochs', value: String(detail.epochs), note: `of at most ${detail.limit}` }];
    case 'band':
      return [
        { label: 'Band at the data', value: `±${detail.atData.toFixed(2)}`, note: 'on average' },
        { label: 'Band at its widest', value: `±${detail.widest.toFixed(2)}`, note: `length scale ${detail.lengthScale.toFixed(2)}` },
      ];
    case 'levels':
      return [{
        label: detail.increasing ? 'Levels, increasing fit' : 'Levels, decreasing fit',
        value: String(detail.levels),
        note: `for ${detail.rows} training points`,
      }];
    case 'kernelGap':
      return [{
        label: 'Gap to the exact fit',
        value: formatMetric(detail.gap),
        note: `RMSE between the lines, ${detail.width} feature ${detail.width === 1 ? 'column' : 'columns'} for ${detail.rows} rows`,
      }];
  }
}

/** Training, holdout and added points differ in shape as well as in color. */
function Observation({ x, y, kind }: { x: number; y: number; kind: 'training' | 'holdout' | 'custom' }) {
  if (kind === 'training') return <circle cx={x} cy={y} r={3.8} className={styles.trainingPoint} />;
  if (kind === 'holdout') return <path d={`M${x} ${y - 5.4}l5.4 5.4-5.4 5.4-5.4-5.4Z`} className={styles.validationPoint} />;
  return <rect x={x - 4.8} y={y - 4.8} width={9.6} height={9.6} className={styles.customPoint} />;
}

export function RegressionPlayground({ algorithm }: RegressionPlaygroundProps) {
  const variants = VARIANTS[algorithm] ?? [];
  const datasets = datasetsFor(algorithm);
  const [dataset, setDataset] = useState<Dataset>(datasets[0].value);
  const [noise, setNoise] = useState(NOISE_RANGE.initial);
  const [sampleCount, setSampleCount] = useState(SAMPLE_RANGE.initial);
  const [seed, setSeed] = useState(INITIAL_SEED);
  const [variant, setVariant] = useState(variants[0]?.value ?? algorithm);
  const [tuning, setTuning] = useState(tuningConfig(algorithm, variant)?.initial ?? 1);
  const [customSamples, setCustomSamples] = useState<Sample[]>([]);
  const [coordinateX, setCoordinateX] = useState('0');
  const [coordinateY, setCoordinateY] = useState('0');
  const [coordinateError, setCoordinateError] = useState<string | null>(null);
  const positiveTargets = needsPositiveTargets(algorithm);
  const clipId = `${useId().replaceAll(':', '')}-regression-clip`;
  const coordinateErrorId = `${clipId}-coordinate-error`;
  const tune = tuningConfig(algorithm, variant);

  const generatedSamples = useMemo(
    () => generateSamples(dataset, sampleCount, noise, seed, positiveTargets),
    [dataset, noise, positiveTargets, sampleCount, seed],
  );
  const samples = useMemo(
    () => [...generatedSamples, ...customSamples].sort((a, b) => a.x - b.x),
    [customSamples, generatedSamples],
  );
  const input = useMemo<RegressionInput>(
    () => ({ algorithm, variant, tuning, samples, seed }),
    [algorithm, samples, seed, tuning, variant],
  );
  const { output, error, pending } = useEngine<RegressionInput, RegressionOutput>('regression', input);
  const domain = useMemo(() => yDomain(samples, output), [output, samples]);
  const paths = useMemo(
    () => output ? predictionPaths(output.gridX, output.gridPrediction, domain) : [],
    [domain, output],
  );
  const label = modelLabel(algorithm, variant);
  // The drawn fit belongs to older settings while a new one runs, and after a failed one.
  const stale = pending || error !== null || undefined;
  const unscored = output ? output.validationTotal - output.validationScored : 0;
  const metrics: Metric[] = [
    { label: 'Train RMSE', value: formatMetric(output?.trainRmse) },
    {
      label: 'Holdout RMSE',
      value: formatMetric(output?.validationRmse),
      note: output && unscored > 0 ? `${output.validationScored} of ${output.validationTotal} points have a prediction` : undefined,
    },
    { label: 'Holdout R²', value: formatMetric(output?.validationR2) },
    ...output?.detail ? detailMetrics(output.detail) : [{ label: 'Custom points', value: String(customSamples.length) }],
  ];
  const yTicks = Array.from({ length: 5 }, (_, index) => domain[0] + index / 4 * (domain[1] - domain[0]));
  const plotBottom = VIEW.height - VIEW.bottom;
  const plotRight = VIEW.width - VIEW.right;

  const addObservation = (x: number, target: number) => {
    if (!Number.isFinite(x) || !Number.isFinite(target)) {
      setCoordinateError('Enter finite x and y values.');
      return;
    }
    if (x < X_DOMAIN[0] || x > X_DOMAIN[1]) {
      setCoordinateError(`x must be between ${X_DOMAIN[0]} and ${X_DOMAIN[1]}.`);
      return;
    }
    if (Math.abs(target) > MAX_TARGET) {
      setCoordinateError(`y must be between ${-MAX_TARGET} and ${MAX_TARGET}.`);
      return;
    }
    if (positiveTargets && target <= 0) {
      setCoordinateError('y must be greater than 0 for this model.');
      return;
    }
    setCoordinateError(null);
    setCustomSamples(current => [...current, { x, target, custom: true }]);
  };

  const handlePlotClick = (event: ReactMouseEvent<SVGSVGElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const viewX = (event.clientX - bounds.left) / bounds.width * VIEW.width;
    const viewY = (event.clientY - bounds.top) / bounds.height * VIEW.height;
    if (viewX < VIEW.left || viewX > plotRight || viewY < VIEW.top || viewY > plotBottom) return;
    addObservation(xFromView(viewX), yFromView(viewY, domain));
  };

  const resetGeneratedData = (nextSeed = seed) => {
    setSeed(nextSeed);
    setCustomSamples([]);
    setCoordinateError(null);
  };

  return (
    <section className={styles.playground} aria-label={`${ALGORITHM_LABELS[algorithm]} interactive regression playground`}>
      <div className={styles.header}>
        <div>
          <span className={styles.eyebrow}>Live browser model</span>
          <p className={styles.title}>{label} playground</p>
          <p>{HINTS[algorithm] ?? 'Adjust the data and model, then click the chart to add a training observation.'}</p>
        </div>
        <div className={error ? styles.statusError : styles.status}>
          <span /> {error ? 'Fit failed' : output ? 'Fitted with @kanaries/ml' : 'Fitting the model'}
        </div>
      </div>

      <div className={styles.layout}>
        <div className={styles.chartCard}>
          <svg
            className={styles.chart}
            viewBox={`0 0 ${VIEW.width} ${VIEW.height}`}
            role="img"
            aria-label={`${label} fitted prediction and regression observations`}
            onClick={handlePlotClick}
          >
            <defs><clipPath id={clipId}><rect x={VIEW.left} y={VIEW.top} width={plotRight - VIEW.left} height={plotBottom - VIEW.top} /></clipPath></defs>
            <rect x={VIEW.left} y={VIEW.top} width={plotRight - VIEW.left} height={plotBottom - VIEW.top} className={styles.plotBackground} />
            {X_TICKS.map(tick => (
              <g key={`x-${tick}`}>
                <line x1={xScale(tick)} x2={xScale(tick)} y1={VIEW.top} y2={plotBottom} className={styles.gridLine} />
                <text x={xScale(tick)} y={plotBottom + 20} textAnchor="middle" className={styles.axisText}>{tick}</text>
              </g>
            ))}
            {yTicks.map((tick, index) => (
              <g key={`y-${index}`}>
                <line x1={VIEW.left} x2={plotRight} y1={yScale(tick, domain)} y2={yScale(tick, domain)} className={styles.gridLine} />
                <text x={VIEW.left - 10} y={yScale(tick, domain) + 4} textAnchor="end" className={styles.axisText}>{fixed(tick, 1)}</text>
              </g>
            ))}
            <line x1={VIEW.left} x2={plotRight} y1={plotBottom} y2={plotBottom} className={styles.axisLine} />
            <line x1={VIEW.left} x2={VIEW.left} y1={VIEW.top} y2={plotBottom} className={styles.axisLine} />
            <text x={(VIEW.left + plotRight) / 2} y={VIEW.height - 8} textAnchor="middle" className={styles.axisLabel}>feature x</text>
            <text x="14" y={(VIEW.top + plotBottom) / 2} textAnchor="middle" className={styles.axisLabel} transform={`rotate(-90 14 ${(VIEW.top + plotBottom) / 2})`}>target y</text>
            <g clipPath={`url(#${clipId})`}>
              <g className={styles.fit} data-stale={stale}>
                {output?.band && <path d={bandPath(output.gridX, output.band, domain)} className={styles.band} />}
                {output?.reference && predictionPaths(output.gridX, output.reference, domain).map((path, index) => <path key={index} d={path} className={styles.referenceLine} />)}
                {paths.map((path, index) => <path key={index} d={path} className={styles.predictionLine} />)}
                {output?.landmarks.map((x, index) => (
                  <path key={index} d={`M${xScale(x)} ${plotBottom - 12}l6 11h-12Z`} className={styles.landmark}><title>{`Landmark at x = ${x.toFixed(2)}`}</title></path>
                ))}
              </g>
              {samples.map((sample, index) => (
                <Observation
                  key={`${sample.x}-${sample.target}-${index}`}
                  x={xScale(sample.x)}
                  y={yScale(sample.target, domain)}
                  kind={sample.custom ? 'custom' : sample.holdout ? 'holdout' : 'training'}
                />
              ))}
            </g>
          </svg>
          <div className={styles.legend}>
            <span><i className={styles.lineKey} /> prediction</span>
            {output?.band && <span><i className={styles.bandKey} /> ±2 std of the curve</span>}
            {output?.reference && <span><i className={styles.referenceKey} /> exact KernelRidge</span>}
            {output && output.landmarks.length > 0 && <span><i className={styles.landmarkKey} /> landmark rows</span>}
            <span><i className={styles.trainKey} /> training</span>
            <span><i className={styles.validationKey} /> holdout</span>
            <span><i className={styles.customKey} /> your points</span>
          </div>
          {error && <div className={styles.error} role="alert">{error}</div>}
        </div>

        <aside className={styles.controls}>
          <label>
            <span>Dataset</span>
            <select value={dataset} onChange={event => { setDataset(event.target.value as Dataset); setCustomSamples([]); }}>
              {datasets.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
            </select>
          </label>

          {variants.length > 0 && (
            <label>
              <span>{OPTION_LABELS[algorithm] ?? 'Estimator'}</span>
              <select value={variant} onChange={event => {
                const next = event.target.value;
                setVariant(next);
                setTuning(tuningConfig(algorithm, next)?.initial ?? 1);
              }}>
                {variants.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
              </select>
            </label>
          )}

          {tune && (
            <label>
              <span>{tune.label} <strong>{tune.format?.(tuning) ?? tuning}</strong></span>
              <input type="range" min={tune.min} max={tune.max} step={tune.step} value={tuning} onChange={event => setTuning(Number(event.target.value))} />
            </label>
          )}

          <label>
            <span>Noise <strong>{noise.toFixed(2)}</strong></span>
            <input type="range" min={NOISE_RANGE.min} max={NOISE_RANGE.max} step={NOISE_RANGE.step} value={noise} onChange={event => { setNoise(Number(event.target.value)); setCustomSamples([]); }} />
          </label>

          <label>
            <span>Samples <strong>{sampleCount}</strong></span>
            <input type="range" min={SAMPLE_RANGE.min} max={SAMPLE_RANGE.max} step={SAMPLE_RANGE.step} value={sampleCount} onChange={event => { setSampleCount(Number(event.target.value)); setCustomSamples([]); }} />
          </label>

          <div className={styles.actions}>
            <button type="button" onClick={() => resetGeneratedData(seed + 1)}>New sample</button>
            <button type="button" className={styles.secondaryButton} onClick={() => setCustomSamples([])} disabled={customSamples.length === 0}>Clear points</button>
          </div>

          <fieldset
            className={styles.coordinateInput}
            aria-label="Add an observation by coordinates"
            aria-describedby={coordinateError ? coordinateErrorId : undefined}
          >
            <legend>Add exact point</legend>
            <label><span>x</span><input type="number" min={X_DOMAIN[0]} max={X_DOMAIN[1]} step="0.1" value={coordinateX} onChange={event => { setCoordinateX(event.target.value); setCoordinateError(null); }} /></label>
            <label><span>y</span><input type="number" step="0.1" value={coordinateY} onChange={event => { setCoordinateY(event.target.value); setCoordinateError(null); }} /></label>
            <button type="button" onClick={() => {
              if (coordinateX.trim() === '' || coordinateY.trim() === '') {
                setCoordinateError('Enter both x and y values.');
                return;
              }
              addObservation(Number(coordinateX), Number(coordinateY));
            }}>Add</button>
            {coordinateError && <p id={coordinateErrorId} className={styles.coordinateError} role="alert">{coordinateError}</p>}
          </fieldset>
        </aside>
      </div>

      <div className={styles.metrics} aria-live="polite" aria-busy={pending || undefined} data-stale={stale}>
        {metrics.map(({ label: name, value, note }) => (
          <div key={name}><span>{name}</span><strong>{value}</strong>{note && <small>{note}</small>}</div>
        ))}
      </div>
    </section>
  );
}
