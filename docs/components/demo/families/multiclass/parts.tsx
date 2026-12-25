import { useId, type ReactNode } from 'react';
import { demoStyles, type Domain, type PlotScale } from '../../ui';

const WIDTH = 300;

/** A plot without axes for two half-width panels, where the tick labels of Plot would be too small to read. */
export function Panel({ title, xDomain, yDomain, height = 250, children }: {
  title: string; xDomain: Domain; yDomain: Domain; height?: number; children(scale: PlotScale): ReactNode;
}) {
  const clip = useId().replaceAll(':', '');
  const round = (value: number) => Math.round(value * 1000) / 1000;
  const scale: PlotScale = {
    left: 0, top: 0, width: WIDTH, height,
    x: value => round((value - xDomain[0]) / (xDomain[1] - xDomain[0]) * WIDTH),
    y: value => round((yDomain[1] - value) / (yDomain[1] - yDomain[0]) * height),
  };
  return (
    <svg className={demoStyles.plot} viewBox={`0 0 ${WIDTH} ${height}`} role="img" aria-label={title}>
      <defs><clipPath id={clip}><rect width={WIDTH} height={height} /></clipPath></defs>
      <g clipPath={`url(#${clip})`}>{children(scale)}</g>
      <rect width={WIDTH} height={height} className={demoStyles.plotArea} />
    </svg>
  );
}

/** Hatches the cells of a grid (top row first) where `mask` is true. */
export function Hatch({ scale, mask, columns, rows }: { scale: PlotScale; mask: boolean[]; columns: number; rows: number }) {
  const id = useId().replaceAll(':', '');
  const width = scale.width / columns;
  const height = scale.height / rows;
  let path = '';
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      if (!mask[row * columns + column]) continue;
      const start = column;
      while (column < columns && mask[row * columns + column]) column++;
      path += `M${scale.left + start * width} ${scale.top + row * height}h${(column - start) * width}v${height}h${(start - column) * width}Z`;
    }
  }
  return <>
    <defs>
      <pattern id={id} width={6} height={6} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <line x1={0} x2={0} y1={0} y2={6} stroke="currentColor" strokeWidth={1.4} />
      </pattern>
    </defs>
    <path d={path} fill={`url(#${id})`} opacity={0.5} />
  </>;
}
