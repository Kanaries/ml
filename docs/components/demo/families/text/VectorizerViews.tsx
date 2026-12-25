'use client';

import { useMemo, useState } from 'react';
import { Card, CheckControl, DataTable, DemoLayout, Heatmap, Metrics, RangeControl, SelectControl, toOptions } from '../../ui';
import { useEngine } from '../../useEngine';
import { DocumentsField, textStyles } from './parts';
import {
  COUNT_DOCUMENTS, HASH_DOCUMENTS, HASH_EXPONENTS, HASH_RECORDS, MAX_DOCUMENTS, ngramNames, parseDocuments, STOP_WORDS, vectorizerNames,
  type CountInput, type CountOutput, type HashInput, type HashOutput, type Ngrams, type Vectorizer,
} from './shared';

const percent = (value: number) => `${Math.round(value * 100)}%`;
const NGRAMS = toOptions(ngramNames);
const VECTORIZERS = toOptions(vectorizerNames);

export function CountDemo() {
  const [text, setText] = useState(COUNT_DOCUMENTS.join('\n'));
  const [ngrams, setNgrams] = useState<Ngrams>('1-1');
  const [minDf, setMinDf] = useState(1);
  const [maxDf, setMaxDf] = useState(1);
  const [stopWords, setStopWords] = useState(false);
  const [binary, setBinary] = useState(false);
  const input = useMemo<CountInput>(
    () => ({ kind: 'count', documents: parseDocuments(text, MAX_DOCUMENTS), ngrams, stopWords, minDf, maxDf, binary }),
    [text, ngrams, stopWords, minDf, maxDf, binary],
  );
  const { output, error, pending } = useEngine<CountInput, CountOutput>('text', input);
  const cells = output ? output.terms.length * output.counts.length : 0;
  const filled = output?.counts.flat().filter(Boolean).length ?? 0;
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="N-grams" value={ngrams} options={NGRAMS} onChange={setNgrams} />
        <RangeControl label="Minimum documents (minDf)" value={minDf} min={1} max={4} onChange={setMinDf} />
        <RangeControl label="Maximum share of documents (maxDf)" value={maxDf} min={0.2} max={1} step={0.1} format={percent} onChange={setMaxDf} />
        <CheckControl label="Drop stop words" checked={stopWords} onChange={setStopWords} />
        <CheckControl label="Binary (presence only)" checked={binary} onChange={setBinary} />
      </>}
      hint='Word order is lost: "The cat chased the dog" and "The dog chased the cat" get the same row. Choose word pairs to tell them apart.'
    >
      <DocumentsField label="Documents" value={text} limit={MAX_DOCUMENTS} onChange={setText} />
      {output && (output.terms.length
        ? <div className={textStyles.sticky}>
            <Heatmap caption="Document-term matrix: one row per document, one column per term" columns={output.terms}
              rows={output.counts.map((values, index) => ({ label: `Doc ${index + 1}`, values }))} />
          </div>
        : <Card>
            <p>No term is left, so there is no matrix. {output.message && <>CountVectorizer throws: &quot;{output.message}&quot;.</>}</p>
          </Card>)}
      <Metrics items={[
        { label: 'Vocabulary size', value: output ? output.terms.length : '—', note: output ? `${output.unfiltered} without filters` : undefined },
        { label: 'Nonzero cells', value: output && cells ? percent(filled / cells) : '—', note: cells ? `${filled} of ${cells}` : undefined },
        {
          label: 'Documents with the same row',
          value: output?.terms.length ? output.identical.length ? output.identical.slice(0, 2).map(([a, b]) => `${a + 1} and ${b + 1}`).join(', ') : 'none' : '—',
          note: output && output.identical.length > 2 ? `and ${output.identical.length - 2} more pairs` : undefined,
        },
      ]} />
      <p className={textStyles.note}>
        Tokens are lowercase words of two or more characters. The stop words here are: {STOP_WORDS.join(', ')}.
      </p>
    </DemoLayout>
  );
}

export function HashDemo() {
  const [vectorizer, setVectorizer] = useState<Vectorizer>('hashing');
  const [documents, setDocuments] = useState(HASH_DOCUMENTS.join('\n'));
  const [records, setRecords] = useState(HASH_RECORDS.join('\n'));
  const [exponent, setExponent] = useState(4);
  const [alternateSign, setAlternateSign] = useState(true);
  const isText = vectorizer === 'hashing';
  const text = isText ? documents : records;
  const input = useMemo<HashInput>(
    () => ({ kind: 'hash', vectorizer, documents: parseDocuments(text, MAX_DOCUMENTS), exponent, alternateSign }),
    [vectorizer, text, exponent, alternateSign],
  );
  const { output, error, pending } = useEngine<HashInput, HashOutput>('text', input);
  // Labels of the output follow the vectorizer that made it, not one that is still running.
  const made = output?.vectorizer ?? vectorizer;
  const noun = made === 'hashing' ? 'Tokens' : 'Features';
  const hashes = vectorizer !== 'dict';
  const collisions = output?.buckets.filter(({ features }) => features.length > 1) ?? [];
  return (
    <DemoLayout
      pending={pending} error={error}
      controls={<>
        <SelectControl label="Vectorizer" value={vectorizer} options={VECTORIZERS} onChange={setVectorizer} />
        {hashes && <RangeControl label="Number of columns (nFeatures)" value={exponent} min={HASH_EXPONENTS[0]} max={HASH_EXPONENTS[HASH_EXPONENTS.length - 1]}
          format={value => String(2 ** value)} onChange={setExponent} />}
        {hashes && <CheckControl label="Alternate signs" checked={alternateSign} onChange={setAlternateSign} />}
      </>}
      hint={hashes
        ? 'A hash function, not a vocabulary, decides the column. Nothing has to be fitted, but with few columns different features share one and cannot be told apart.'
        : 'DictVectorizer learns one named column for each text value and one for each number field, so nothing collides, but it must see the data first.'}
    >
      {isText
        ? <DocumentsField label="Documents" value={documents} limit={MAX_DOCUMENTS} rows={4} onChange={setDocuments} />
        : <DocumentsField label="Records, as name=value" value={records} limit={MAX_DOCUMENTS} rows={5} onChange={setRecords} />}
      {output && output.features > 0 && (
        <div className={textStyles.sticky}>
          <Heatmap caption={`Output matrix of ${vectorizerNames[made]}`} columns={output.columns}
            rows={output.matrix.map((values, index) => ({ label: `Row ${index + 1}`, values }))} />
        </div>
      )}
      {output && output.features === 0 && <Card><p>There is nothing to vectorize yet. Enter {made === 'hashing' ? 'a word of two or more letters' : 'a field such as city=Rome'}.</p></Card>}
      <Metrics items={[
        { label: 'Columns', value: output ? output.width : '—', note: output && made !== 'dict' ? `${output.buckets.length} in use` : undefined },
        { label: `${noun} that share a column`, value: output ? output.shared : '—', note: output ? `of ${output.features}` : undefined },
        ...(hashes ? [{ label: 'Cells that cancel to 0', value: output ? output.cancelled : '—' }] : []),
      ]} />
      {collisions.length > 0 && (
        <Card title="Collisions">
          <div className={textStyles.prose}>
            <DataTable caption="Features that share a column" columns={['Column', `${noun} in it, with their sign`]}
              rows={collisions.map(({ column, features }) => [column, features.map(({ name, sign }) => `${sign < 0 ? '−' : '+'}${name}`).join(', ')])} />
          </div>
        </Card>
      )}
      {output?.sharedBySize && output.features > 0 && (
        <Card title={`${noun} that share a column, by number of columns`}>
          <Heatmap caption="Shared columns at each size" columns={HASH_EXPONENTS.map(size => String(2 ** size))} rows={[{ label: 'Shared', values: output.sharedBySize }]} />
        </Card>
      )}
      <p className={textStyles.note}>
        {isText && 'The matrix shows raw counts (norm: null); by default each row is scaled to length 1. '}
        {hashes && 'The library default is 1,048,576 columns. Above 16 columns the matrix shows only those in use.'}
        {!hashes && 'A text value becomes a column with 1 or 0; a number is kept as it is.'}
      </p>
    </DemoLayout>
  );
}
