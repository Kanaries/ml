'use client';

import { useMemo, useState } from 'react';
import {
  Button, ButtonRow, Card, CheckControl, Columns, DataTable, DemoLayout, fixed, Heatmap, Legend, Mark, Metrics, Plot, RangeControl, SelectControl, SERIES,
} from '../../ui';
import { useEngine } from '../../useEngine';
import { AlphaControl, Bars, DocumentsField, TextField, textStyles } from './parts';
import {
  alphaOf, attributes, DISAGREEMENTS, HELD_OUT, LARGE_CLASS, MAX_TRAINING, NORMAL, parseDocuments, playNames, RARE, rareCount, RATIOS, SAMPLES, SPAM,
  SPAM_MESSAGE, ticketModelNames, ticketNames, WEATHER,
  type Evidence, type Score, type SpamInput, type SpamOutput, type TicketInput, type TicketModel, type TicketOutput, type WeatherInput, type WeatherOutput,
} from './shared';

/** Rounds to whole percent, but keeps a value that is only close to 0 or 1 apart from the exact one. */
const percent = (value: number) => value > 0 && value < 0.005 ? '<1%' : value < 1 && value > 0.995 ? '>99%' : `${fixed(value * 100, 0)}%`;
const signed = (value: number) => `${value > 0 && fixed(value) !== '0.00' ? '+' : ''}${fixed(value)}`;
const seen = ({ inSpam, inNormal }: Evidence) => `in ${inSpam} spam, ${inNormal} normal`;
const SIDES: [string, string] = ['normal', 'spam'];

function useSpam(initialMessage: string) {
  const [message, setMessage] = useState(initialMessage);
  const [exponent, setExponent] = useState(0);
  const [repeat, setRepeat] = useState(1);
  const [spam, setSpam] = useState(SPAM.join('\n'));
  const [normal, setNormal] = useState(NORMAL.join('\n'));
  const input = useMemo<SpamInput>(() => ({
    kind: 'spam', message, repeat, alpha: alphaOf(exponent), spam: parseDocuments(spam, MAX_TRAINING), normal: parseDocuments(normal, MAX_TRAINING),
  }), [message, repeat, exponent, spam, normal]);
  const state = useEngine<SpamInput, SpamOutput>('text', input);
  const unseen = state.output?.unseen ?? [];
  return {
    ...state, message, setMessage, repeat, setRepeat,
    messageField: <TextField label="Message to classify" value={message} onChange={setMessage}
      note={unseen.length ? `Not in any training message, ignored: ${unseen.join(', ')}.` : undefined} />,
    alphaControl: <AlphaControl exponent={exponent} onChange={setExponent} />,
    training: (
      <details className={textStyles.details}>
        <summary>Edit the training messages</summary>
        <div className={textStyles.pair}>
          <DocumentsField label="Spam" value={spam} limit={MAX_TRAINING} rows={12} onChange={setSpam} />
          <DocumentsField label="Normal" value={normal} limit={MAX_TRAINING} rows={12} onChange={setNormal} />
        </div>
      </details>
    ),
    /** Both classes need a message before a model can be fitted. */
    missingData: !state.pending && !state.error && !state.output
      ? <Card><p>Enter at least one training message with a word of two or more letters, and at least one line per class.</p></Card> : null,
  };
}

/** On a tie the library returns the first class, which is not a decision. */
const verdict = ({ spam, total }: Score) => `${spam ? 'Spam' : 'Normal'}${Math.abs(total) < 1e-9 ? ' (tie)' : ''}`;

export function MultinomialDemo() {
  const { output, error, pending, messageField, alphaControl, training, missingData } = useSpam(SPAM_MESSAGE);
  const score = output?.multinomial;
  return (
    <DemoLayout
      pending={pending} error={error} controls={alphaControl}
      hint="Each word adds its log-likelihood ratio, and the sum decides. +0.69 doubles the odds of spam. Lower alpha to see how much a word that only one class uses can then decide."
    >
      {messageField}
      {missingData}
      {output && (
        <Card title="Evidence of each word in the message">
          {output.words.length
            ? <Bars sides={SIDES} items={output.words.map(word => ({ label: word.count > 1 ? `${word.word} ×${word.count}` : word.word, note: seen(word), value: word.value }))} />
            : <p>No word of the message occurs in the training messages, so only the class priors are left.</p>}
        </Card>
      )}
      <Metrics items={[
        { label: 'Prediction', value: score ? verdict(score) : '—' },
        { label: 'Probability of spam', value: score ? percent(score.probability) : '—' },
        { label: 'Sum of the evidence', value: score ? signed(score.total) : '—', note: score ? `of which ${signed(score.prior)} from the priors` : undefined },
        { label: 'Training messages right when left out', value: score && output?.judged ? score.correct : '—', note: output?.judged ? `of ${output.judged}` : undefined },
      ]} />
      {training}
    </DemoLayout>
  );
}

export function BernoulliDemo() {
  const { output, error, pending, messageField, alphaControl, training, missingData, message, setMessage, repeat, setRepeat } = useSpam(DISAGREEMENTS.absent);
  const rows = (cell: (score: Score) => string) => output ? [cell(output.bernoulli), cell(output.multinomial)] : [];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Repeat the whole message" value={repeat} min={1} max={5} format={value => value === 1 ? 'once' : `${value} times`} onChange={setRepeat} />
        {alphaControl}
      </>}
      hint="For BernoulliNB every vocabulary word that is absent counts as evidence too. Compare that row with the words in the message. It asks only whether a word occurs, so repeating it changes nothing."
    >
      {messageField}
      <ButtonRow>
        <Button pressed={message === DISAGREEMENTS.absent} onClick={() => setMessage(DISAGREEMENTS.absent)}>Short message</Button>
        <Button pressed={message === DISAGREEMENTS.repeated} onClick={() => setMessage(DISAGREEMENTS.repeated)}>Repeated word</Button>
      </ButtonRow>
      {missingData}
      {output && <>
        <Card title="Evidence for spam (above 0) or normal (below 0)">
          <div className={textStyles.wrapFirst}>
            <DataTable caption="Evidence of both models" columns={['Source', 'BernoulliNB', 'MultinomialNB']} rows={[
              ['Class priors', ...rows(({ prior }) => signed(prior))],
              ['Words in the message', ...rows(({ present }) => signed(present))],
              [`${output.missing.length} absent words`, signed(output.bernoulli.absent), 'not used'],
              ['Sum', ...rows(({ total }) => signed(total))],
              ['Probability of spam', ...rows(({ probability }) => percent(probability))],
              ['Prediction', ...rows(verdict)],
              ['Training messages right when left out', ...rows(({ correct }) => output.judged ? `${correct} of ${output.judged}` : '—')],
            ]} />
          </div>
        </Card>
        {output.missing.length > 0 && (
          <Card title="Absent words with the most evidence in BernoulliNB">
            <Bars sides={SIDES} items={output.missing.slice(0, 6).map(word => ({ label: `no "${word.word}"`, note: seen(word), value: word.value }))} />
          </Card>
        )}
      </>}
      {training}
    </DemoLayout>
  );
}

const TICKET_SERIES: { model: TicketModel; dashed?: string }[] = [{ model: 'complement' }, { model: 'multinomial' }, { model: 'uniform', dashed: '5 4' }];

export function ComplementDemo() {
  const [ratio, setRatio] = useState(10);
  const [exponent, setExponent] = useState(0);
  const [norm, setNorm] = useState(false);
  const input = useMemo<TicketInput>(() => ({ kind: 'tickets', ratio, alpha: alphaOf(exponent), norm }), [ratio, exponent, norm]);
  const { output, error, pending } = useEngine<TicketInput, TicketOutput>('text', input);
  const rare = ticketNames[RARE];
  const label = (subject: number) => `${ticketNames[subject]}${subject === RARE ? ' (right)' : ''}`;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Imbalance" value={RATIOS.indexOf(ratio)} min={0} max={RATIOS.length - 1} format={index => `${RATIOS[index]} to 1`} onChange={index => setRatio(RATIOS[index])} />
        <AlphaControl exponent={exponent} onChange={setExponent} />
        <CheckControl label="ComplementNB norm" checked={norm} onChange={setNorm} />
      </>}
      hint={`Billing, Delivery and Account have ${LARGE_CLASS} training tickets each; ${rare} has ${rareCount(ratio)}. The held-out test set is balanced: ${HELD_OUT} tickets of each class.`}
    >
      <Metrics items={[
        { label: `${rare} tickets found by ComplementNB`, value: output ? percent(output.scores.complement.recall) : '—' },
        { label: 'Found by MultinomialNB', value: output ? percent(output.scores.multinomial.recall) : '—' },
      ]} />
      <Card title={`Recall of ${rare} as it becomes rarer`}>
        <Plot title={`Recall of ${rare} against the imbalance`} xDomain={[0, 21]} yDomain={[0, 1]} xLabel="Training tickets of each other class per rare ticket" yLabel="Recall" height={260}>
          {scale => output && <>
            <line x1={scale.x(output.ratio)} x2={scale.x(output.ratio)} y1={scale.y(0)} y2={scale.y(1)} stroke="currentColor" strokeDasharray="2 3" />
            {TICKET_SERIES.map(({ model, dashed }, series) => (
              <g key={model}>
                <polyline points={output.curves[model].map((recall, index) => `${scale.x(RATIOS[index])},${scale.y(recall)}`).join(' ')}
                  fill="none" stroke={SERIES[series]} strokeWidth={2} strokeDasharray={dashed} />
                {output.curves[model].map((recall, index) => (
                  <Mark key={index} x={scale.x(RATIOS[index])} y={scale.y(recall)} series={series} title={`${ticketModelNames[model]}, ${RATIOS[index]} to 1: ${percent(recall)}`} />
                ))}
              </g>
            ))}
          </>}
        </Plot>
        <Legend items={[
          ...TICKET_SERIES.map(({ model }, series) => ({ label: ticketModelNames[model], color: SERIES[series], shape: (['circle', 'diamond', 'square'] as const)[series] })),
          { label: 'Dotted line: your setting' },
        ]} />
      </Card>
      {output && <>
        <Card title={`Totals over ${SAMPLES} training sets at ${output.ratio} to 1`}>
          <div className={textStyles.wrapFirst}>
            <DataTable caption="Scores of each model" columns={['Model', `${rare} recall`, `${rare} precision`, 'Recall of the others']}
              rows={TICKET_SERIES.map(({ model }) => {
                const { recall, precision, others } = output.scores[model];
                return [ticketModelNames[model], percent(recall), precision === null ? 'never predicted' : percent(precision), percent(others)];
              })} />
          </div>
        </Card>
        <details className={textStyles.details}>
          <summary>Held-out {rare} tickets and their predictions after the first training set</summary>
          <div className={textStyles.wrapFirst}>
            <DataTable caption="Example predictions" columns={['Ticket', 'ComplementNB', 'MultinomialNB']}
              rows={output.examples.map(({ text, complement, multinomial }) => [text, label(complement), label(multinomial)])} />
          </div>
        </details>
      </>}
      <p className={textStyles.note}>
        The tickets are generated from word lists. MultinomialNB with equal priors shows how much of the gap comes from the class priors alone; compare its precision and its recall of the others.
      </p>
    </DemoLayout>
  );
}

const CHOICES = attributes.map(({ values }) => values.map((label, value) => ({ value: String(value), label })));

export function CategoricalDemo() {
  const [choice, setChoice] = useState([1, 0, 0, 1]);
  const [exponent, setExponent] = useState(0);
  const input = useMemo<WeatherInput>(() => ({ kind: 'weather', choice, alpha: alphaOf(exponent) }), [choice, exponent]);
  const { output, error, pending } = useEngine<WeatherInput, WeatherOutput>('text', input);
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        {attributes.map(({ name }, attribute) => (
          <SelectControl key={name} label={name} value={String(choice[attribute])} options={CHOICES[attribute]}
            onChange={value => setChoice(current => current.map((old, index) => index === attribute ? Number(value) : old))} />
        ))}
        <AlphaControl exponent={exponent} onChange={setExponent} />
      </>}
      hint="No overcast day in the table was a stay-home day. With a small alpha that empty cell decides alone; a larger alpha lets the other attributes speak. Fog occurs in no row at all; its smoothed likelihood is higher for the class with fewer days."
    >
      <Metrics items={[
        { label: 'Prediction', value: output ? playNames[output.predicted] : '—' },
        ...playNames.map((name, index) => ({ label: `Probability of "${name}"`, value: output ? percent(output.posterior[index]) : '—', note: output ? `${percent(output.prior[index])} before the weather` : undefined })),
      ]} />
      {output && <>
        <Card title="From the prior to the prediction">
          <DataTable caption="Factors of each class" columns={['Factor', ...playNames]} rows={[
            ['Share of days', ...output.prior.map(value => fixed(value, 3))],
            ...attributes.map(({ name, values }, attribute) => [
              `× ${name} = ${values[choice[attribute]]}`, ...output.tables[attribute].probability.map(row => fixed(row[choice[attribute]], 3)),
            ]),
            ['Scaled to sum to 1', ...output.posterior.map(value => fixed(value, 3))],
          ]} />
        </Card>
        <Columns>
          {attributes.map(({ name, values }, attribute) => (
            <Card key={name} title={`P(${name} | class)`}>
              <Heatmap caption={`Likelihood table of ${name}`} columns={values.map((value, index) => index === choice[attribute] ? `${value} *` : value)}
                format={value => fixed(value)} rows={playNames.map((label, index) => ({ label, values: output.tables[attribute].probability[index] }))} />
              <p className={textStyles.note}>
                Days: {playNames.map((label, index) => `${label} ${output.tables[attribute].count[index].join(', ')}`).join('; ')}
              </p>
            </Card>
          ))}
        </Columns>
        <p className={textStyles.note}>* marks your choice. The model sees category codes 0, 1, 2 and so on; the names are only labels.</p>
      </>}
      <details className={textStyles.details}>
        <summary>Show the {WEATHER.length} training days</summary>
        <DataTable caption="Training days" columns={[...attributes.map(({ name }) => name), 'Decision']}
          rows={WEATHER.map(row => [...attributes.map(({ values }, attribute) => values[row[attribute]]), playNames[row[attributes.length]]])} />
      </details>
    </DemoLayout>
  );
}
