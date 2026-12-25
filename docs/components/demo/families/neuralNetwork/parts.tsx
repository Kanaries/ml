import type { ReactNode } from 'react';
import { demoStyles, fixed, SERIES, type PlotScale } from '../../ui';
import styles from './neuralNetwork.module.css';

const STEPS = 10;
const stepOf = (probability: number) => Math.min(STEPS - 1, Math.floor(probability * STEPS));

/** Stronger color for a probability closer to 0 or 1. */
function stepFill(step: number) {
  const distance = Math.abs(step - (STEPS - 1) / 2);
  return `color-mix(in srgb, ${SERIES[step < STEPS / 2 ? 0 : 1]} ${Math.round(5 + (distance - 0.5) * 9.5)}%, var(--color-fd-background))`;
}

/** The predicted probability of class 1 in ten steps. */
export function ProbabilityMap({ scale, grid, columns, rows }: { scale: PlotScale; grid: number[]; columns: number; rows: number }) {
  const paths = new Array<string>(STEPS).fill('');
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns;) {
      const start = column;
      const step = stepOf(grid[row * columns + start]);
      while (column < columns && stepOf(grid[row * columns + column]) === step) column++;
      paths[step] += `M${start} ${row}H${column}v1H${start}Z`;
    }
  }
  return (
    <g transform={`translate(${scale.left} ${scale.top}) scale(${scale.width / columns} ${scale.height / rows})`} shapeRendering="crispEdges">
      {paths.map((path, step) => path && <path key={step} d={path} fill={stepFill(step)} />)}
    </g>
  );
}

export function ProbabilityScale() {
  return (
    <div className={styles.scale}>
      <span>Probability of class 1</span>
      <span className={styles.steps}>
        0
        <span aria-hidden="true">{Array.from({ length: STEPS }, (_, step) => <i key={step} style={{ background: stepFill(step) }} />)}</span>
        1
      </span>
    </div>
  );
}

/** The curve where the probability is 0.5, interpolated between the cell centers (marching squares). */
export function Boundary({ scale, grid, columns, rows, dashed }: {
  scale: PlotScale; grid: number[]; columns: number; rows: number; dashed?: boolean;
}) {
  // Log-odds change evenly between two cells even where the probability jumps from 0 to 1.
  const at = (row: number, column: number) => {
    const probability = Math.min(1 - 1e-12, Math.max(1e-12, grid[row * columns + column]));
    return Math.log(probability / (1 - probability));
  };
  const place = (row: number, column: number) =>
    `${(scale.left + (column + 0.5) / columns * scale.width).toFixed(1)} ${(scale.top + (row + 0.5) / rows * scale.height).toFixed(1)}`;
  let path = '';
  for (let row = 0; row < rows - 1; row++) {
    for (let column = 0; column < columns - 1; column++) {
      const corners = [[row, column], [row, column + 1], [row + 1, column + 1], [row + 1, column]];
      const crossings: string[] = [];
      corners.forEach(([r, c], index) => {
        const [nextR, nextC] = corners[(index + 1) % 4];
        const from = at(r, c);
        const to = at(nextR, nextC);
        if (from < 0 === to < 0) return;
        const share = from / (from - to);
        crossings.push(place(r + (nextR - r) * share, c + (nextC - c) * share));
      });
      for (let index = 0; index + 1 < crossings.length; index += 2) path += `M${crossings[index]}L${crossings[index + 1]}`;
    }
  }
  return dashed
    ? <path d={path} fill="none" stroke="var(--color-fd-muted-foreground)" strokeWidth={1.8} strokeDasharray="0.1 5" strokeLinecap="round" />
    : <path d={path} fill="none" stroke="var(--color-fd-foreground)" strokeWidth={2.4} strokeLinecap="round" />;
}

const CHART = { width: 360, height: 190, left: 34, right: 10, top: 10, bottom: 34 };

/** Training loss per epoch. The axis covers all epochs, so the curve grows while training plays. */
export function LossChart({ curve, epochs }: { curve: number[]; epochs: number }) {
  const top = Math.max(0.8, ...curve);
  const step = top > 1.2 ? 0.5 : 0.2;
  const x = (epoch: number) => CHART.left + (epochs === 1 ? 0.5 : (epoch - 1) / (epochs - 1)) * (CHART.width - CHART.left - CHART.right);
  const y = (loss: number) => CHART.top + (1 - loss / top) * (CHART.height - CHART.top - CHART.bottom);
  const last = curve.length;
  const ticks = [...new Set([1, Math.round(epochs / 2), epochs])];
  return (
    <svg className={styles.chart} viewBox={`0 0 ${CHART.width} ${CHART.height}`} role="img"
      aria-label={`Training loss: ${fixed(curve[0])} in epoch 1, ${fixed(curve[last - 1])} in epoch ${last}`}>
      {Array.from({ length: Math.floor(top / step + 1e-9) + 1 }, (_, index) => Number((index * step).toFixed(1))).map(tick => (
        <g key={tick}>
          <line className={styles.gridline} x1={CHART.left} x2={CHART.width - CHART.right} y1={y(tick)} y2={y(tick)} />
          <text x={CHART.left - 6} y={y(tick) + 4} textAnchor="end">{tick}</text>
        </g>
      ))}
      {ticks.map((tick, index) => (
        <text key={tick} x={x(tick)} y={CHART.height - 19} textAnchor={index === 0 ? 'start' : index === ticks.length - 1 ? 'end' : 'middle'}>{tick}</text>
      ))}
      <text x={(CHART.left + CHART.width - CHART.right) / 2} y={CHART.height - 4} textAnchor="middle">Epoch</text>
      <polyline points={curve.map((loss, index) => `${x(index + 1).toFixed(1)},${y(loss).toFixed(1)}`).join(' ')}
        fill="none" stroke={SERIES[5]} strokeWidth={2} strokeLinejoin="round" />
      <circle cx={x(last)} cy={y(curve[last - 1])} r={3.5} fill={SERIES[5]} />
    </svg>
  );
}

const NETWORK = { width: 360, height: 214, left: 34, right: 34, top: 12, bottom: 28 };
export const POSITIVE = SERIES[2];
export const NEGATIVE = SERIES[3];

/** Units as circles and weights as lines: wider for a larger weight, dashed for a negative one. */
export function NetworkDiagram({ weights }: { weights: number[][][] }) {
  const units = [...weights.map(layer => layer.length), 1];
  const largest = Math.max(1e-12, ...weights.flat(2).map(Math.abs));
  const innerHeight = NETWORK.height - NETWORK.top - NETWORK.bottom;
  const x = (layer: number) => NETWORK.left + layer / (units.length - 1) * (NETWORK.width - NETWORK.left - NETWORK.right);
  const y = (layer: number, unit: number) => NETWORK.top + (unit + 0.5) / units[layer] * innerHeight;
  const name = (layer: number, unit: number) =>
    layer === 0 ? `x${unit + 1}` : layer === units.length - 1 ? 'the output' : `hidden ${layer} neuron ${unit + 1}`;
  const hidden = units.slice(1, -1);
  return (
    <svg className={styles.chart} viewBox={`0 0 ${NETWORK.width} ${NETWORK.height}`} role="img"
      aria-label={`Network with 2 inputs, ${hidden.length ? `hidden layers of ${hidden.join(', ')} neurons` : 'no hidden layer'} and 1 output. The largest weight has size ${fixed(largest)}.`}>
      {weights.map((from, layer) => from.map((row, i) => row.map((weight, j) => {
        const size = Math.abs(weight) / largest;
        return (
          <line key={`${layer}-${i}-${j}`} x1={x(layer)} y1={y(layer, i)} x2={x(layer + 1)} y2={y(layer + 1, j)}
            stroke={weight < 0 ? NEGATIVE : POSITIVE} strokeWidth={0.4 + 3.4 * size} strokeOpacity={0.2 + 0.8 * size}
            strokeDasharray={weight < 0 ? '5 3' : undefined}>
            <title>{`Weight from ${name(layer, i)} to ${name(layer + 1, j)}: ${fixed(weight)}`}</title>
          </line>
        );
      })))}
      {units.map((count, layer) => (
        <g key={layer}>
          {Array.from({ length: count }, (_, unit) => (
            <circle key={unit} cx={x(layer)} cy={y(layer, unit)} r={5.5} fill="var(--color-fd-background)" stroke="var(--color-fd-foreground)" strokeWidth={1.4} />
          ))}
          {layer === 0 && Array.from({ length: count }, (_, unit) => (
            <text key={unit} x={x(0) - 10} y={y(0, unit) + 4} textAnchor="end">x{unit + 1}</text>
          ))}
          <text x={x(layer)} y={NETWORK.height - 8} textAnchor="middle">
            {layer === 0 ? 'Inputs' : layer === units.length - 1 ? 'Output' : `Hidden ${layer}`}
          </text>
        </g>
      ))}
    </svg>
  );
}

/** One line of small print inside a card. */
export function Note({ children }: { children: ReactNode }) {
  return <p className={demoStyles.hint}>{children}</p>;
}
