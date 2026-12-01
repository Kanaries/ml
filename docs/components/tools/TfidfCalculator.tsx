'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import { FeatureExtraction } from '@kanaries/ml';
import { CodeTabs } from './CodeTabs';
import { StatCards } from './StatCards';
import { downloadSvgAsPng, downloadText, readUrlToolState, writeUrlToolState } from './clientUtils';
import { computeCosineSimilarityMatrix, parseDocumentsInput, rankCorpusTerms, rankQueryAgainstCorpus, rankTopTermsPerDocument } from './tfidfCalcMath';
import styles from './interactive.module.css';

const presets = {
  'ML & Search Docs': `A browser can run a machine learning model locally without sending customer data to a server.
Our search index uses TF-IDF to rank documents against a short text query.
The browser search demo uses TF-IDF weights to highlight matching words in each result.
A neural network learns image features from labeled training examples.
Clustering groups support documents by similar vocabulary for an editor to review.
For edge deployment we compress the neural network to fit the device memory budget.`,
  'Support Tickets': `Please refund the annual billing charge after my subscription cancellation.
Billing confirmed my refund last week but the credit has not reached my card.
The SSO login redirects me to the sign-in page after authentication.
Several teammates see the same SSO login error after our identity provider update.
Our API client hits the rate limit even after waiting for the retry interval.
I received a duplicate invoice for March and need billing to cancel the second charge.`,
  'Product Reviews': `The battery lasts through two shifts even with the display at full brightness.
Battery life dropped to four hours after a month of daily use.
Shipping was fast and the parcel arrived a day before the estimate.
I paid for express shipping but the parcel took a week to arrive.
The aluminum case feels solid and the hinge opens smoothly with one hand.
Build quality is excellent although the stiff hinge makes the case awkward to open.`,
};
const stopWords = ['a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'in', 'is', 'it', 'of', 'on', 'or', 'the', 'to', 'with'];
const initial = { docsText: presets['ML & Search Docs'], query: '', maxNgram: 1, sublinearTf: false, useStopWords: true, smoothIdf: true };

function fitCorpus(docsText: string, maxNgram: number, sublinearTf: boolean, useStopWords: boolean, smoothIdf: boolean) {
  const docs = parseDocumentsInput(docsText);
  if (!docs.length) throw new Error('Enter at least one document, or load a preset.');
  // Each document adds a full row and column to the interactive SVG.
  if (docs.length > 64) throw new Error('Use up to 64 documents for the pairwise heatmap.');
  const options = {
    ngramRange: [1, maxNgram] as [number, number], sublinearTf, smoothIdf, useIdf: true,
    stopWords: useStopWords ? stopWords : [], lowercase: true, norm: 'l2' as const,
  };
  const vectorizer = new FeatureExtraction.TfidfVectorizer(options);
  const sparse = vectorizer.fitTransform(docs);
  const matrix = sparse.toDense();
  const terms = vectorizer.getFeatureNamesOut();
  const idf = vectorizer.idf;
  const similarities = computeCosineSimilarityMatrix(matrix);
  let pairTotal = 0;
  let bestScore = -1;
  let bestPair = '—';
  for (let j = 1; j < docs.length; j++) {
    for (let i = 0; i < j; i++) {
      const score = similarities[i][j];
      pairTotal += score;
      if (score > bestScore) {
        bestScore = score;
        bestPair = `D${i + 1} / D${j + 1}`;
      }
    }
  }
  const [rows, columns] = sparse.shape;
  return {
    vectorizer, vocabulary: vectorizer.vocabulary, docs, matrix, terms, idf, options, similarities, bestPair, nnz: sparse.nnz,
    mean: rows > 1 ? (2 * pairTotal / (rows * (rows - 1))).toFixed(3) : '—',
    sparsity: `${(100 * (1 - sparse.nnz / (rows * columns))).toFixed(1)}%`,
    corpusTerms: rankCorpusTerms(matrix, terms, idf, 20),
    docTerms: rankTopTermsPerDocument(matrix, terms, 8),
  };
}

function snippets(result: ReturnType<typeof fitCorpus>, query: string) {
  const { docs, options } = result;
  const javascript = `import { FeatureExtraction } from '@kanaries/ml';

const docs = ${JSON.stringify(docs, null, 2)};
const query = ${JSON.stringify(query)};
const vectorizer = new FeatureExtraction.TfidfVectorizer(${JSON.stringify(options, null, 2)});
const matrix = vectorizer.fitTransform(docs).toDense();
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
console.log(vectorizer.getFeatureNamesOut(), vectorizer.idf, matrix);
console.table(matrix.map(a => matrix.map(b => dot(a, b))));
if (query.trim()) {
  const [q] = vectorizer.transform([query]).toDense();
  console.table(matrix.map((row, i) => ({ doc: i + 1, score: dot(q, row) }))
    .sort((a, b) => b.score - a.score));
}`;
  const python = `from sklearn.feature_extraction.text import TfidfVectorizer

docs = ${JSON.stringify(docs, null, 2)}
query = ${JSON.stringify(query)}
vectorizer = TfidfVectorizer(
    ngram_range=(1, ${options.ngramRange[1]}), lowercase=True, norm="l2",
    sublinear_tf=${options.sublinearTf ? 'True' : 'False'}, smooth_idf=${options.smoothIdf ? 'True' : 'False'},
    use_idf=True, stop_words=${JSON.stringify(options.stopWords)},
)
matrix = vectorizer.fit_transform(docs)
print(vectorizer.get_feature_names_out(), vectorizer.idf_, matrix.toarray())
print((matrix @ matrix.T).toarray())
if query.strip():
    q = vectorizer.transform([query])
    scores = (matrix @ q.T).toarray().ravel()
    print(sorted(enumerate(scores, start=1), key=lambda match: -match[1]))`;
  return { javascript, python };
}

function exportMatrix(filename: string, headers: string[], matrix: number[][]) {
  const csv = [['Doc ID', ...headers].join(','), ...matrix.map((row, i) => [`D${i + 1}`, ...row].join(','))];
  downloadText(filename, csv.join('\r\n'));
}

export function TfidfCalculator() {
  const [state, setState] = useState(initial);
  const [ready, setReady] = useState(false);
  const [selected, setSelected] = useState(-1);
  const heatmap = useRef<SVGSVGElement>(null);
  const bars = useRef<SVGSVGElement>(null);
  const { docsText, query, maxNgram, sublinearTf, useStopWords, smoothIdf } = state;
  useEffect(() => {
    const saved = readUrlToolState();
    if (saved) setState({
      docsText: typeof saved.docsText === 'string' ? saved.docsText : initial.docsText,
      query: typeof saved.query === 'string' ? saved.query : '',
      maxNgram: saved.maxNgram === 2 ? 2 : 1,
      sublinearTf: saved.sublinearTf === true,
      useStopWords: saved.useStopWords !== false,
      smoothIdf: saved.smoothIdf !== false,
    });
    setReady(true);
  }, []);
  useEffect(() => { if (ready) writeUrlToolState(state); }, [state, ready]);
  function update(patch: Partial<typeof initial>) {
    setState(previous => ({ ...previous, ...patch }));
  }

  const calculation = useMemo(() => {
    try { return { result: fitCorpus(docsText, maxNgram, sublinearTf, useStopWords, smoothIdf) }; }
    catch (error) { return { error: error instanceof Error ? error.message : 'Unable to fit the documents.' }; }
  }, [docsText, maxNgram, sublinearTf, useStopWords, smoothIdf]);
  const { result } = calculation;
  const ranking = useMemo(() => {
    if (!result) return [];
    if (!query.trim()) return result.docs.map((_, docIndex) => ({ docIndex, similarity: 0 }));
    const [vector] = result.vectorizer.transform([query]).toDense();
    return rankQueryAgainstCorpus(vector, result.matrix);
  }, [result, query]);
  const active = result && selected < result.docs.length ? selected : -1;
  const weights = !result ? [] : active < 0
    ? result.corpusTerms.slice(0, 8).map(item => ({ ...item, weight: item.maxTfidf }))
    : result.docTerms[active].map(item => ({ ...item, idf: result.idf[result.vocabulary.get(item.term)!] }));
  const size = 40 + ranking.length * 42;
  const hasQuery = Boolean(query.trim());
  return (
    <div className={styles.calculator}>
      <section className={styles.panel}>
        <label className={styles.panelTitle} htmlFor="tfidf-docs">Documents</label>
        <p className={styles.panelHint}>Enter one document per line, up to 64 documents. Blank lines are ignored.</p>
        <textarea id="tfidf-docs" className={styles.textarea} value={docsText} onChange={e => update({ docsText: e.target.value })} />
        <div className={styles.sampleActions} aria-label="Load preset">
          {Object.entries(presets).map(([name, text]) => <button type="button" className={styles.sampleButton} key={name} onClick={() => { update({ docsText: text }); setSelected(-1); }}>{name}</button>)}
        </div>
        <div className={styles.matrixInputs}>
          <label className={styles.field}>Live Search Query
            <input className={styles.input} value={query} placeholder="e.g. browser search" onChange={e => update({ query: e.target.value })} />
          </label>
          <label className={styles.field}>N-gram range
            <select className={styles.input} value={maxNgram} onChange={e => update({ maxNgram: Number(e.target.value) })}>
              <option value={1}>Unigrams [1, 1]</option><option value={2}>Unigrams + Bigrams [1, 2]</option>
            </select>
          </label>
        </div>
        <div className={styles.actions}>
          <label><input type="checkbox" checked={sublinearTf} onChange={e => update({ sublinearTf: e.target.checked })} /> Sublinear TF · 1 + log(tf)</label>
          <label><input type="checkbox" checked={useStopWords} onChange={e => update({ useStopWords: e.target.checked })} /> Remove common English stop words</label>
          <label><input type="checkbox" checked={smoothIdf} onChange={e => update({ smoothIdf: e.target.checked })} /> Smooth IDF</label>
        </div>
      </section>
      {calculation.error && <p role="alert" className={styles.error}>{calculation.error}</p>}
      {result && <section className={styles.panel}>
        <StatCards items={[
          { label: 'Documents', value: result.docs.length }, { label: 'Vocabulary Size', value: result.terms.length },
          { label: 'Non-Zero Entries (nnz)', value: result.nnz }, { label: 'Matrix Sparsity', value: result.sparsity },
          { label: 'Mean Pairwise Similarity', value: result.mean }, { label: 'Most Similar Pair', value: result.bestPair },
          ...(hasQuery ? [{ label: 'Top Query Match', value: ranking[0].similarity > 0 ? `D${ranking[0].docIndex + 1} · ${ranking[0].similarity.toFixed(2)}` : 'No overlap' }] : []),
          { label: 'N-gram Range', value: `[1, ${maxNgram}]` },
        ]} />
        <div className={styles.visualGrid}>
          <div className={styles.chartCard}>
            <h3 className={styles.chartTitle}>Document × document cosine similarity</h3>
            <div style={{ overflow: 'auto', maxHeight: 450 }}>
              <svg ref={heatmap} role="img" aria-label="Pairwise cosine similarity heatmap" className={styles.chartSvg} style={{ minWidth: ranking.length * 31, maxWidth: Math.min(430, size * 1.4) }} viewBox={`0 0 ${size} ${size}`} fontSize={12} textAnchor="middle">
                {result.similarities.map((row, i) => <g key={i}>
                  <text x={57 + 42 * i} y={22} fill="currentColor">D{i + 1}</text>
                  <text x={17} y={61 + 42 * i} fill="currentColor">D{i + 1}</text>
                  {row.map((score, j) => <g key={j}>
                    <title>{`D${i + 1} × D${j + 1}: ${score.toFixed(4)}`}</title>
                    <rect x={36 + 42 * j} y={36 + 42 * i} width={41} height={41} rx={2} fill={`rgb(${239 - Math.round(210 * score)},${244 - Math.round(181 * score)},${249 - Math.round(135 * score)})`} />
                    <text x={57 + 42 * j} y={61 + 42 * i} fill={score > 0.6 ? 'white' : '#172f4e'}>{score.toFixed(2)}</text>
                  </g>)}
                </g>)}
              </svg>
            </div>
          </div>
          <div className={styles.chartCard}>
            <h3 className={styles.chartTitle}>Top TF-IDF terms</h3>
            <label className={styles.field}>Show terms for
              <select className={styles.input} value={active} onChange={e => setSelected(Number(e.target.value))}>
                <option value={-1}>Corpus · peak TF-IDF</option>
                {result.docs.map((_, i) => <option value={i} key={i}>Document D{i + 1}</option>)}
              </select>
            </label>
            {weights.length === 0 && <p className={styles.hint}>This document has no retained terms.</p>}
            <svg ref={bars} role="img" aria-label={active < 0 ? 'Peak corpus term weights and IDF' : `Term weights and IDF for D${active + 1}`} className={styles.chartSvg} viewBox={`0 0 390 ${38 + weights.length * 27}`} fontSize={12} fill="currentColor">
              <text x={4} y={23}>Term</text><text x={238} y={23}>TF-IDF</text><text x={332} y={23}>IDF</text>
              {weights.map(({ term, weight, idf }, i) => <g key={term} transform={`translate(0 ${46 + i * 27})`}>
                <title>{term}</title><text x={4}>{term.length > 18 ? term.slice(0, 17) + '…' : term}</text>
                <rect x={143} y={-11} width={87 * weight / weights[0].weight} height={12} rx={2} fill="#6086ae" />
                <text x={238}>{weight.toFixed(3)}</text><text x={332}>{idf.toFixed(3)}</text>
              </g>)}
            </svg>
          </div>
        </div>
        <h3 className={styles.modelTable}>Documents{hasQuery ? ' ranked by query similarity' : ''}</h3>
        <div className={styles.preview}><table className={styles.table}>
          <thead><tr><th>Doc ID</th><th>Snippet</th><th>Top 3 TF-IDF keywords</th>{hasQuery && <th>Query cosine similarity</th>}</tr></thead>
          <tbody>{ranking.map(({ docIndex, similarity }) => <tr key={docIndex}>
            <td>D{docIndex + 1}</td><td title={result.docs[docIndex]} style={{ textAlign: 'left', whiteSpace: 'normal', maxWidth: '35em' }}>{result.docs[docIndex].slice(0, 120)}{result.docs[docIndex].length > 120 && '…'}</td>
            <td>{result.docTerms[docIndex].slice(0, 3).map(item => item.term).join(', ') || '—'}</td>
            {hasQuery && <td>{similarity.toFixed(4)}</td>}
          </tr>)}</tbody>
        </table></div>
        <h3 className={styles.modelTable}>Top vocabulary IDF weights</h3>
        <div className={styles.preview}><table className={styles.table}>
          <thead><tr><th>Term</th><th>Doc freq</th><th>IDF weight</th><th>Peak TF-IDF</th></tr></thead>
          <tbody>{result.corpusTerms.map(item => <tr key={item.term}><td>{item.term}</td><td>{item.docFreq}</td><td>{item.idf.toFixed(4)}</td><td>{item.maxTfidf.toFixed(4)}</td></tr>)}</tbody>
        </table></div>
        <div className={styles.actions}>
          <button className={styles.button} onClick={() => exportMatrix('tfidf-matrix.csv', result.terms, result.matrix)}>Download TF-IDF Matrix CSV</button>
          <button className={styles.buttonSecondary} onClick={() => exportMatrix('similarity-matrix.csv', result.docs.map((_, i) => `D${i + 1}`), result.similarities)}>Download Similarity Matrix CSV</button>
          <button className={styles.buttonSecondary} onClick={() => downloadSvgAsPng(heatmap.current, 'tfidf-heatmap.png')}>Download Heatmap PNG</button>
          <button className={styles.buttonSecondary} onClick={() => downloadSvgAsPng(bars.current, 'tfidf-terms.png')}>Download Terms PNG</button>
        </div>
        <CodeTabs {...snippets(result, query)} />
      </section>}
    </div>
  );
}
