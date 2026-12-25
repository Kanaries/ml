'use client';

import { useMemo, useState } from 'react';
import { Button, Card, DataTable, DemoLayout, fixed, Legend, Mark, Metrics, Plot, RangeControl, SERIES } from '../../ui';
import { useEngine } from '../../useEngine';
import { around, Curve, percent } from './parts';
import type { ImputeInput, ImputeOutput } from './shared';

export function ImputerDemo() {
  const [missing, setMissing] = useState(0.25);
  const [correlation, setCorrelation] = useState(0.8);
  const [rounds, setRounds] = useState(10);
  const [seed, setSeed] = useState(1);
  const input = useMemo<ImputeInput>(() => ({ kind: 'impute', missing, correlation, rounds, seed }), [missing, correlation, rounds, seed]);
  const { output, error, pending } = useEngine<ImputeInput, ImputeOutput>('preprocessing', input);
  const domain = around(output?.cells.flatMap(cell => [cell.truth, cell.iterative]) ?? [], 3.5);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Values removed" value={missing} min={0.05} max={0.7} step={0.05} format={percent} onChange={setMissing} />
        <RangeControl label="Correlation" value={correlation} min={0} max={0.95} step={0.05} format={value => value.toFixed(2)} onChange={setCorrelation} />
        <RangeControl label="maxIter" value={rounds} min={0} max={10} onChange={setRounds} />
        <Button onClick={() => setSeed(current => current + 1)}>New sample</Button>
      </>}
      hint="Each removed value is drawn at its true value and at the value that was filled in. On the diagonal the guess is right. Set the correlation to 0 and the other columns no longer help. Remove more values and they help less. With maxIter 0 only the starting mean is filled in."
    >
      <Card>
        <Plot title="True and imputed values of the removed cells" xDomain={domain} yDomain={domain} xLabel="True value" yLabel="Imputed value">
          {scale => <>
            <Curve scale={scale} x={domain} y={domain} color="currentColor" dashed width={1.2} />
            {output?.cells.map((cell, index) => <Mark key={`m${index}`} x={scale.x(cell.truth)} y={scale.y(cell.mean)} series={1} size={3} />)}
            {output?.cells.map((cell, index) => <Mark key={`i${index}`} x={scale.x(cell.truth)} y={scale.y(cell.iterative)} series={0} size={3.4} />)}
          </>}
        </Plot>
        <Legend items={[
          { label: 'IterativeImputer', color: SERIES[0] },
          { label: 'Mean of the column (SimpleImputer)', color: SERIES[1], shape: 'diamond' },
          { label: 'Perfect guess (dashed)', color: 'currentColor', shape: 'line' },
        ]} />
      </Card>
      <Metrics items={[
        { label: 'Error of IterativeImputer', value: fixed(output?.rmse.iterative), note: `RMSE on ${output?.cells.length ?? 0} removed values` },
        { label: 'Error of the column mean', value: fixed(output?.rmse.mean), note: 'RMSE on the same values' },
        { label: 'Rounds used', value: output?.rounds ?? '—', note: output ? `of at most ${output.maxIter}` : undefined },
      ]} />
      {output && <Card title="Average correlation between the four columns">
        <DataTable caption="Correlation of the columns before and after imputation" columns={['Data', 'Correlation']} rows={[
          ['Complete data', fixed(output.correlation.truth)],
          ['After IterativeImputer', fixed(output.correlation.iterative)],
          ['After filling in the mean', fixed(output.correlation.mean)],
        ]} />
      </Card>}
    </DemoLayout>
  );
}
