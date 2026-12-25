import { Bayes, Decomposition, FeatureExtraction } from '@kanaries/ml';
import {
  attributes, COUNT_DOCUMENTS, drawTickets, HASH_DOCUMENTS, HASH_EXPONENTS, HASH_RECORDS, HELD_OUT, LARGE_CLASS, ngramNames, NORMAL,
  RARE, rareCount, RATIOS, SAMPLES, SPAM, SPAM_MESSAGE, STOP_WORDS, ticketModelNames, ticketNames, TOP_WORDS, TOPIC_CORPUS, TOPIC_DOCUMENT, TOPIC_SEED, vectorizerNames, WEATHER,
  type CountInput, type CountOutput, type Evidence, type HashInput, type HashOutput, type Input, type Ngrams, type Score, type SpamInput, type SpamOutput,
  type TicketInput, type TicketModel, type TicketOutput, type TopicInput, type TopicOutput, type Vectorizer, type WeatherInput, type WeatherOutput,
} from './shared';

const { CountVectorizer, DictVectorizer, FeatureHasher, HashingVectorizer } = FeatureExtraction;
type CountProps = ConstructorParameters<typeof CountVectorizer>[0];

/** The library throws when no term is left. That is an expected result of a demo, not a failure. */
function vectorize(documents: string[], props: CountProps = {}) {
  const vectorizer = new CountVectorizer(props);
  try {
    const counts = vectorizer.fitTransform(documents).toDense();
    return { vectorizer, terms: vectorizer.getFeatureNamesOut(), counts, message: null };
  } catch (error) {
    if (!(error instanceof Error) || !/^empty vocabulary|^maxDf corresponds/.test(error.message)) throw error;
    return { vectorizer: null, terms: [] as string[], counts: documents.map((): number[] => []), message: error.message };
  }
}

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
const indexOfLargest = (values: number[]) => values.indexOf(Math.max(...values));

function countTerms({ documents, ngrams, stopWords, minDf, maxDf, binary }: CountInput): CountOutput {
  const ngramRange = ngrams.split('-').map(Number) as [number, number];
  const { terms, counts, message } = vectorize(documents, { ngramRange, stopWords: stopWords ? STOP_WORDS : [], minDf, maxDf, binary });
  const identical: [number, number][] = [];
  if (terms.length) {
    counts.forEach((row, second) => {
      for (let first = 0; first < second; first++) if (row.every((value, term) => value === counts[first][term])) identical.push([first, second]);
    });
  }
  return { terms, counts, unfiltered: vectorize(documents, { ngramRange }).terms.length, identical, message };
}

/** "city=Paris temp=22" as an object. A word without "=" becomes a flag with the value 1. */
function parseRecord(line: string): Record<string, string | number> {
  return Object.fromEntries(line.split(/[\s,]+/).filter(Boolean).map(field => {
    const at = field.indexOf('=');
    if (at < 1) return [field, 1];
    const value = field.slice(at + 1);
    return [field.slice(0, at), /^-?\d{1,6}(\.\d{1,4})?$/.test(value) ? Number(value) : value];
  }));
}

function hash({ vectorizer, documents, exponent, alternateSign }: HashInput): HashOutput {
  const text = vectorizer === 'hashing';
  const records = documents.map(parseRecord);
  let names: string[];
  let plain: number[][];
  if (text) {
    ({ terms: names, counts: plain } = vectorize(documents));
  } else {
    const dict = new DictVectorizer({ sparse: false });
    dict.fit(records);
    names = dict.getFeatureNamesOut();
    plain = names.length ? dict.transform(records) as number[][] : records.map(() => []);
  }
  if (vectorizer === 'dict') {
    return {
      vectorizer, columns: names, matrix: plain, width: names.length, buckets: names.map(name => ({ column: name, features: [{ name, sign: 1 }] })),
      features: names.length, shared: 0, cancelled: 0, sharedBySize: null,
    };
  }
  // Hashing one feature per row shows the column and the sign that the library gives it.
  const locate = (nFeatures: number) => {
    if (!names.length) return [];
    const cells = text
      ? new HashingVectorizer({ nFeatures, alternateSign, norm: null }).transform(names)
      : new FeatureHasher({ nFeatures, alternateSign, inputType: 'string' }).transform(names.map(name => [name]));
    return names.map((name, row) => ({ name, column: cells.indices[row], sign: cells.data[row] }));
  };
  const countShared = (features: { column: number }[]) => {
    const load = new Map<number, number>();
    for (const { column } of features) load.set(column, (load.get(column) ?? 0) + 1);
    return features.filter(({ column }) => load.get(column)! > 1).length;
  };
  const width = 2 ** exponent;
  const located = locate(width);
  let dense: number[][] = [];
  if (documents.length) {
    dense = text
      ? new HashingVectorizer({ nFeatures: width, alternateSign, norm: null }).transform(documents).toDense()
      : new FeatureHasher({ nFeatures: width, alternateSign }).transform(records).toDense();
  }
  const used = [...new Set(located.map(({ column }) => column))].sort((a, b) => a - b);
  const shown = width <= 16 ? Array.from({ length: width }, (_, column) => column) : used;
  let cancelled = 0;
  dense.forEach((row, document) => {
    for (const column of used) {
      const touched = located.some((feature, index) => feature.column === column && plain[document][index] !== 0);
      if (touched && row[column] === 0) cancelled++;
    }
  });
  return {
    vectorizer,
    columns: shown.map(String),
    matrix: dense.map(row => shown.map(column => row[column])),
    width,
    buckets: used.map(column => ({
      column: String(column),
      features: located.filter(feature => feature.column === column).map(({ name, sign }) => ({ name, sign })),
    })),
    features: names.length,
    shared: countShared(located),
    cancelled,
    sharedBySize: HASH_EXPONENTS.map(size => countShared(locate(2 ** size))),
  };
}

function findTopics({ topics, document, seed }: TopicInput): TopicOutput {
  const { vectorizer, terms } = vectorize(TOPIC_CORPUS.map(({ text }) => text), { stopWords: STOP_WORDS });
  const counts = vectorizer!.transform(TOPIC_CORPUS.map(({ text }) => text));
  const model = new Decomposition.LatentDirichletAllocation({ nComponents: topics, maxIter: 40, randomState: seed });
  const mixes = model.fitTransform(counts);
  const themes = Array.from({ length: topics }, () => new Map<number, number>());
  mixes.forEach((mix, index) => {
    const members = themes[indexOfLargest(mix)];
    const { theme } = TOPIC_CORPUS[index];
    members.set(theme, (members.get(theme) ?? 0) + 1);
  });
  const words = vectorize([document], { stopWords: STOP_WORDS }).terms;
  const known = words.filter(word => terms.includes(word));
  return {
    topics: model.components.map(weights => {
      const total = sum(weights);
      return terms.map((word, index) => ({ word, probability: weights[index] / total }))
        .sort((a, b) => b.probability - a.probability).slice(0, TOP_WORDS);
    }),
    mixes,
    grouped: sum(themes.map(members => Math.max(0, ...members.values()))),
    used: themes.filter(members => members.size > 0).length,
    document: {
      mix: known.length ? model.transform(vectorizer!.transform([document]))[0] : null,
      known,
      unknown: words.filter(word => !terms.includes(word)),
    },
  };
}

/** What a naive Bayes model learned. The classes have no accessor for it, but toJSON() contains it. */
function learned<State>(model: { toJSON(): { state: unknown } }) {
  return model.toJSON().state as State;
}
type TextState = { classLogPrior: number[]; featureLogProb: number[][] };

function fitSpam(spam: string[], normal: string[], alpha: number) {
  const { vectorizer, terms, counts } = vectorize([...spam, ...normal]);
  if (!vectorizer || !spam.length || !normal.length) return null;
  const y = counts.map((_, index) => index < spam.length ? 1 : 0);
  const multinomial = new Bayes.MultinomialNB({ alpha });
  multinomial.fit(counts, y);
  const bernoulli = new Bayes.BernoulliNB({ alpha });
  bernoulli.fit(counts, y);
  return { vectorizer, terms, counts, multinomial, bernoulli };
}

/** Correct predictions when each training message is left out once. */
function leaveOneOut({ spam, normal, alpha }: SpamInput) {
  const result = { judged: 0, multinomial: 0, bernoulli: 0 };
  [...spam, ...normal].forEach((message, index) => {
    const label = index < spam.length ? 1 : 0;
    const models = fitSpam(spam.filter((_, i) => i !== index), normal.filter((_, i) => i !== index - spam.length), alpha);
    if (!models) return;
    const x = models.vectorizer.transform([message]);
    result.judged++;
    result.multinomial += Number(models.multinomial.predict(x)[0] === label);
    result.bernoulli += Number(models.bernoulli.predict(x)[0] === label);
  });
  return result;
}

function classifySpam(input: SpamInput): SpamOutput {
  const { spam, normal, alpha, repeat } = input;
  const models = fitSpam(spam, normal, alpha);
  if (!models) return null;
  const { vectorizer, terms, counts, multinomial, bernoulli } = models;
  const message = Array.from({ length: repeat }, () => input.message).join(' ');
  const x = vectorizer.transform([message]);
  const row = x.toDense()[0];
  const correct = leaveOneOut(input);
  const presence = (term: number) => {
    const inSpam = counts.slice(0, spam.length).filter(document => document[term] > 0).length;
    return { inSpam, inNormal: counts.filter(document => document[term] > 0).length - inSpam };
  };
  const evidence = (value: (term: number) => number, terms_: number[]): Evidence[] => terms_
    .map(term => ({ word: terms[term], count: row[term], ...presence(term), value: value(term) }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value) || (a.word < b.word ? -1 : 1));
  const inMessage = terms.map((_, term) => term).filter(term => row[term] > 0);
  const notInMessage = terms.map((_, term) => term).filter(term => row[term] === 0);

  const difference = ([normalRow, spamRow]: number[][], term: number) => spamRow[term] - normalRow[term];
  const m = learned<TextState>(multinomial);
  const b = learned<TextState & { negLogProb: number[][] }>(bernoulli);
  const words = evidence(term => row[term] * difference(m.featureLogProb, term), inMessage);
  const missing = evidence(term => difference(b.negLogProb, term), notInMessage);
  const score = (state: TextState, present: number, absent: number, spamLabel: boolean, hits: number): Score => {
    const prior = state.classLogPrior[1] - state.classLogPrior[0];
    const total = prior + present + absent;
    return { prior, present, absent, total, probability: 1 / (1 + Math.exp(-total)), spam: spamLabel, correct: hits };
  };
  return {
    judged: correct.judged,
    unseen: vectorize([message]).terms.filter(word => !terms.includes(word)),
    words,
    missing,
    multinomial: score(m, sum(words.map(({ value }) => value)), 0, multinomial.predict(x)[0] === 1, correct.multinomial),
    bernoulli: score(b, sum(inMessage.map(term => difference(b.featureLogProb, term))), sum(missing.map(({ value }) => value)),
      bernoulli.predict(x)[0] === 1, correct.bernoulli),
  };
}

const TICKET_MODELS = Object.keys(ticketModelNames) as TicketModel[];
const HELD_OUT_TICKETS = drawTickets(ticketNames.map(() => HELD_OUT), 99);
// Extra rare tickets are drawn once per sample, so a higher ratio only removes documents.
const TRAINING_TICKETS = Array.from({ length: SAMPLES }, (_, sample) => drawTickets(ticketNames.map(() => LARGE_CLASS), 100 + sample));

function classifyTickets(ratio: number, alpha: number, norm: boolean) {
  const rare = rareCount(ratio);
  return TRAINING_TICKETS.map(tickets => {
    const training = tickets.filter(({ subject }, index) => subject !== RARE || index - RARE * LARGE_CLASS < rare);
    const vectorizer = new CountVectorizer();
    const X = vectorizer.fitTransform(training.map(({ text }) => text));
    const y = training.map(({ subject }) => subject);
    const held = vectorizer.transform(HELD_OUT_TICKETS.map(({ text }) => text));
    const predict = (model: Bayes.MultinomialNB | Bayes.ComplementNB) => {
      model.fit(X, y);
      return model.predict(held);
    };
    return {
      multinomial: predict(new Bayes.MultinomialNB({ alpha })),
      uniform: predict(new Bayes.MultinomialNB({ alpha, fitPrior: false })),
      complement: predict(new Bayes.ComplementNB({ alpha, norm })),
    };
  });
}

const rareRecall = (predictions: number[][]) =>
  sum(predictions.map(labels => HELD_OUT_TICKETS.filter(({ subject }, index) => subject === RARE && labels[index] === RARE).length)) / (HELD_OUT * predictions.length);

function compareTickets({ ratio, alpha, norm }: TicketInput): TicketOutput {
  const byRatio = RATIOS.map(value => classifyTickets(value, alpha, norm));
  const samples = byRatio[RATIOS.indexOf(ratio)];
  const perModel = <Value>(make: (model: TicketModel) => Value) =>
    Object.fromEntries(TICKET_MODELS.map(model => [model, make(model)])) as Record<TicketModel, Value>;
  return {
    ratio,
    scores: perModel(model => {
      const predictions = samples.map(sample => sample[model]);
      const called = sum(predictions.map(labels => labels.filter(label => label === RARE).length));
      const recall = rareRecall(predictions);
      const others = sum(predictions.map(labels => HELD_OUT_TICKETS.filter(({ subject }, index) => subject !== RARE && labels[index] === subject).length));
      return {
        recall,
        precision: called ? recall * HELD_OUT * SAMPLES / called : null,
        others: others / (HELD_OUT * (ticketNames.length - 1) * SAMPLES),
      };
    }),
    curves: perModel(model => byRatio.map(entry => rareRecall(entry.map(sample => sample[model])))),
    examples: HELD_OUT_TICKETS.map(({ text }, index) => ({ text, multinomial: samples[0].multinomial[index], complement: samples[0].complement[index] }))
      .slice(RARE * HELD_OUT, RARE * HELD_OUT + 6),
  };
}

function classifyWeather({ choice, alpha }: WeatherInput): WeatherOutput {
  const X = WEATHER.map(row => row.slice(0, attributes.length));
  const y = WEATHER.map(row => row[attributes.length]);
  const model = new Bayes.CategoricalNB({ alpha, minCategories: attributes.map(({ values }) => values.length) });
  model.fit(X, y);
  const { classLogPrior, featureLogProb, categoryCount } =
    learned<{ classLogPrior: number[]; featureLogProb: number[][][]; categoryCount: number[][][] }>(model);
  const joint = classLogPrior.map((prior, label) => Math.exp(prior + sum(choice.map((value, attribute) => featureLogProb[attribute][label][value]))));
  return {
    prior: classLogPrior.map(Math.exp),
    posterior: joint.map(value => value / sum(joint)),
    predicted: model.predict([choice])[0],
    tables: attributes.map((_, attribute) => ({
      probability: featureLogProb[attribute].map(row => row.map(Math.exp)),
      count: categoryCount[attribute],
    })),
  };
}

export function run(input: Input) {
  switch (input.kind) {
    case 'count': return countTerms(input);
    case 'hash': return hash(input);
    case 'topics': return findTopics(input);
    case 'spam': return classifySpam(input);
    case 'tickets': return compareTickets(input);
    case 'weather': return classifyWeather(input);
  }
}

export function smokeInputs(id: string): Input[] {
  const odd = [[], ['word'], ['a'], ['?!'], ['__proto__ constructor=1 =x y='], ['x'.repeat(120), '\u4f60\u597d \u00e9t\u00e9 \u{1f600}']];
  if (id === 'count-vectorizer') {
    const base: CountInput = { kind: 'count', documents: COUNT_DOCUMENTS, ngrams: '1-1', stopWords: false, minDf: 1, maxDf: 1, binary: false };
    return [
      base, { ...base, stopWords: true }, { ...base, binary: true }, { ...base, minDf: 4 }, { ...base, maxDf: 0.2 }, { ...base, minDf: 4, maxDf: 0.2 },
      ...(Object.keys(ngramNames) as Ngrams[]).flatMap(ngrams => [COUNT_DOCUMENTS, ...odd].map(documents => ({ ...base, ngrams, documents }))),
    ];
  }
  if (id === 'hashing-and-dict-vectorizers') {
    return (Object.keys(vectorizerNames) as Vectorizer[]).flatMap(vectorizer =>
      [vectorizer === 'hashing' ? HASH_DOCUMENTS : HASH_RECORDS, ...odd].flatMap(documents => [2, 3, 8].flatMap(exponent => [true, false].map(alternateSign =>
        ({ kind: 'hash' as const, vectorizer, documents, exponent, alternateSign })))));
  }
  if (id === 'latent-dirichlet-allocation') {
    return [2, 3, 4, 5, 6].flatMap(topics => [TOPIC_DOCUMENT, '', 'soup', 'quantum'].map((document, index) =>
      ({ kind: 'topics' as const, topics, document, seed: TOPIC_SEED + index })));
  }
  if (id === 'complement-nb') {
    return [1, 10, 20].flatMap(ratio => [0.01, 1, 10].flatMap(alpha => [true, false].map(norm => ({ kind: 'tickets' as const, ratio, alpha, norm }))));
  }
  if (id === 'categorical-nb') {
    return [0.01, 1, 10].flatMap(alpha => [[0, 0, 0, 0], [1, 1, 0, 1], [3, 2, 1, 1]].map(choice => ({ kind: 'weather' as const, choice, alpha })));
  }
  const spam: SpamInput = { kind: 'spam', message: SPAM_MESSAGE, repeat: 1, alpha: 1, spam: SPAM, normal: NORMAL };
  return [
    ...[0.01, 1, 10].flatMap(alpha => [spam.message, '', 'free', 'zebra', 'a'].flatMap(message => [1, 5].map(repeat => ({ ...spam, alpha, message, repeat })))),
    { ...spam, spam: [] }, { ...spam, normal: [] }, { ...spam, spam: [], normal: [] }, { ...spam, spam: ['a'], normal: ['?'] },
    { ...spam, spam: ['free'], normal: ['a'] }, { ...spam, spam: ['free'], normal: ['lunch'] },
  ];
}
