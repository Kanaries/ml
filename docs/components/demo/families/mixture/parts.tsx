import { Ellipse, SERIES, type PlotScale } from '../../ui';
import { RADIUS, SMALL, type Component, type PruneFit } from './shared';
import styles from './mixture.module.css';

export { styles as mixtureStyles };

export function percent(value: number) {
  if (value > 0.995 && value < 1) return 'over 99%';
  if (value > 0 && value < 0.005) return 'under 1%';
  return `${Math.round(value * 100)}%`;
}

export const inUse = ({ points }: PruneFit) => points.filter(count => count > 0).length;

export function Tag({ scale, at, children }: { scale: PlotScale; at: number[]; children: number }) {
  return <text className={styles.tag} x={scale.x(at[0])} y={scale.y(at[1]) + 5} textAnchor="middle">{children}</text>;
}

/** The 95% ellipse and the number of each component. With `points`, components without any are dashed. */
export function Components({ scale, components, points }: { scale: PlotScale; components: Component[]; points?: number[] }) {
  return components.map(({ weight, mean, covariance }, index) => weight >= SMALL && (
    <g key={index}>
      <Ellipse scale={scale} mean={mean} covariance={covariance} radius={RADIUS} color={SERIES[index % SERIES.length]} dashed={points?.[index] === 0} />
      <Tag scale={scale} at={mean}>{index + 1}</Tag>
    </g>
  ));
}

export function WeightBars({ label, fit: { components, points }, largest }: { label: string; fit: PruneFit; largest: number }) {
  return (
    <div className={styles.bars} role="list" aria-label={label}>
      {components.map(({ weight }, index) => (
        <div key={index} role="listitem">
          <span>Component {index + 1}</span>
          <span className={styles.track} aria-hidden="true">
            <i style={{ width: `${weight / largest * 100}%`, color: SERIES[index % SERIES.length] }} />
          </span>
          <span>{percent(weight)}, {points[index]} {points[index] === 1 ? 'point' : 'points'}</span>
        </div>
      ))}
    </div>
  );
}
