'use client';

import { useMemo, useState } from 'react';
import { Button, Card, DemoLayout, fixed, Heatmap, Metrics, RangeControl } from '../../ui';
import { useEngine } from '../../useEngine';
import { Bars, TextField, textStyles } from './parts';
import { themeNames, TOPIC_CORPUS, TOPIC_DOCUMENT, TOPIC_SEED, type TopicInput, type TopicOutput } from './shared';

const percent = (value: number) => `${fixed(value * 100, 0)}%`;

export function TopicDemo() {
  const [topics, setTopics] = useState(3);
  const [document, setDocument] = useState(TOPIC_DOCUMENT);
  const [seed, setSeed] = useState(TOPIC_SEED);
  const input = useMemo<TopicInput>(() => ({ kind: 'topics', topics, document, seed }), [topics, document, seed]);
  const { output, error, pending } = useEngine<TopicInput, TopicOutput>('text', input);
  const heading = (index: number) => `${index + 1}: ${output!.topics[index][0].word}`;
  const { mix, known, unknown } = output?.document ?? { mix: null, known: [], unknown: [] };
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <RangeControl label="Topics (nComponents)" value={topics} min={2} max={6} onChange={setTopics} />
        <Button onClick={() => setSeed(current => current + 1)}>New random start</Button>
      </>}
      hint={`The model reads only word counts of ${TOPIC_CORPUS.length} documents, never the themes. The first random start was picked because it separates the three themes. Others can mix them, because the fit ends in a local optimum.`}
    >
      {output && (
        <div className={textStyles.topics}>
          {output.topics.map((words, index) => (
            <Card key={index} title={`Topic ${index + 1}, top words`}>
              <Bars items={words.map(({ word, probability }) => ({ label: word, value: probability }))} />
            </Card>
          ))}
        </div>
      )}
      <Card title="Your document">
        <div className={textStyles.fields}>
          <TextField label="Add a document. It is read with the fitted topics; the topics do not change." value={document} onChange={setDocument}
            note={output && <>
              {known.length ? `Words the model knows: ${known.join(', ')}.` : 'The model knows none of these words, so it cannot say anything about the topics.'}
              {unknown.length > 0 && ` Not in the vocabulary, ignored: ${unknown.join(', ')}.`}
            </>} />
          {output && mix && <Bars items={mix.map((share, index) => ({ label: `Topic ${heading(index)}`, value: share }))} />}
        </div>
      </Card>
      <Metrics items={[
        { label: 'Documents grouped with their theme', value: output ? output.grouped : '—', note: `of ${TOPIC_CORPUS.length}` },
        { label: 'Topics that lead a document', value: output ? output.used : '—', note: output ? `of ${output.topics.length}` : undefined },
        { label: 'Random start', value: seed },
      ]} />
      {output && (
        <Card title="Topic mix of each document">
          <div className={textStyles.sticky}>
            <Heatmap caption="Topic shares per document" columns={output.topics.map((_, index) => heading(index))} format={percent}
              rows={output.mixes.map((values, index) => ({ label: `${themeNames[TOPIC_CORPUS[index].theme]}: ${TOPIC_CORPUS[index].text}`, values }))} />
          </div>
        </Card>
      )}
      <p className={textStyles.note}>
        A document counts as grouped when its theme is the most common one of its main topic; with more topics this gets easier. Topic numbers have no meaning. Common words such as &quot;the&quot; are removed first.
      </p>
    </DemoLayout>
  );
}
