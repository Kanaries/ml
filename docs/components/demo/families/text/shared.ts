import { createRandom, type Random } from '../../data';

/** Limits of the text a reader can enter. They keep every run short and every table readable. */
export const MAX_DOCUMENTS = 8;
export const MAX_TRAINING = 16;
export const MAX_LENGTH = 120;

/** One document per line; blank lines do not count. */
export function parseDocuments(text: string, limit: number): string[] {
  return text.split('\n').map(line => line.trim().slice(0, MAX_LENGTH)).filter(Boolean).slice(0, limit);
}

export const ngramNames = {
  '1-1': 'Single words',
  '1-2': 'Words and pairs',
  '2-2': 'Pairs only',
  '1-3': 'Up to three words',
} as const;
export type Ngrams = keyof typeof ngramNames;

export const STOP_WORDS = [
  'after', 'an', 'and', 'around', 'at', 'before', 'by', 'for', 'from', 'has', 'in', 'into', 'is', 'it', 'its', 'of', 'on', 'one', 'same', 'so', 'the',
  'then', 'to', 'when', 'with',
];

export const COUNT_DOCUMENTS = [
  'The cat sat on the mat',
  'The dog sat on the rug',
  'The cat chased the dog',
  'The dog chased the cat',
  'A bird sat in the tree',
];

export type CountInput = {
  kind: 'count'; documents: string[]; ngrams: Ngrams; stopWords: boolean; minDf: number; maxDf: number; binary: boolean;
};
export type CountOutput = {
  terms: string[];
  counts: number[][];
  /** Vocabulary size for the same n-grams without any filter. */
  unfiltered: number;
  /** Pairs of documents (row numbers) that the matrix cannot tell apart. */
  identical: [number, number][];
  /** What the library throws when no term is left. */
  message: string | null;
};

export const vectorizerNames = {
  hashing: 'HashingVectorizer',
  hasher: 'FeatureHasher',
  dict: 'DictVectorizer',
} as const;
export type Vectorizer = keyof typeof vectorizerNames;

export const HASH_DOCUMENTS = [
  'red fox jumps over the lazy dog',
  'blue bird sings in the green tree',
  'quick red squirrel climbs the old tree',
];
export const HASH_RECORDS = [
  'city=Paris sky=clear temp=22',
  'city=Oslo sky=snow temp=4',
  'city=Rome sky=clear wind=weak temp=27',
  'city=Cairo wind=strong temp=35',
];
/** Exponents of the number of columns: 4 to 256. */
export const HASH_EXPONENTS = [2, 3, 4, 5, 6, 7, 8];

export type HashInput = { kind: 'hash'; vectorizer: Vectorizer; documents: string[]; exponent: number; alternateSign: boolean };
export type HashOutput = {
  vectorizer: Vectorizer;
  /** Shown columns: every one up to 16, above that only those in use. */
  columns: string[];
  matrix: number[][];
  width: number;
  /** Columns in use, with the features that share each one. */
  buckets: { column: string; features: { name: string; sign: number }[] }[];
  features: number;
  shared: number;
  /** Cells where features of one row add up to exactly zero. */
  cancelled: number;
  /** How many features share a column at each size in HASH_EXPONENTS; null for DictVectorizer. */
  sharedBySize: number[] | null;
};

export const themeNames = ['Space', 'Cooking', 'Football'] as const;
export const TOPIC_CORPUS: { theme: number; text: string }[] = [
  ['the rocket launch put a satellite in orbit around the planet', 'astronauts in orbit watched the rocket launch from the moon',
    'the telescope in orbit photographed the planet and its moon', 'the rocket took the astronauts from orbit to the moon',
    'a satellite and a telescope orbit the same planet', 'after the launch the astronauts repaired the telescope in orbit',
    'the planet has one moon and the satellite photographed the moon', 'engineers checked the rocket before the launch into orbit'],
  ['bake the bread with flour butter and salt in a hot oven', 'cook the soup with garlic onion butter and salt',
    'fry the onion and garlic in butter for the soup', 'mix flour butter and salt then bake the bread',
    'the oven is hot so bake the bread and warm the soup', 'add salt garlic and onion to the soup',
    'bake garlic bread with butter in the oven', 'serve the onion soup with bread and butter'],
  ['the striker scored a late goal and the team won the match', 'the goalkeeper of the team saved a penalty in the match',
    'the coach praised the team after the match', 'the team won the league with a goal in the last match',
    'fans cheered when the striker scored the goal', 'the striker scored the penalty and the team won',
    'the coach changed the goalkeeper before the match', 'fans of the team celebrated the league and the last goal'],
].flatMap((texts, theme) => texts.map(text => ({ theme, text })));

export const TOPIC_DOCUMENT = 'The team ate garlic soup and bread after the match';
/** A start that finds the three themes. About half of the starts do, also in scikit-learn. */
export const TOPIC_SEED = 8;
export const TOP_WORDS = 5;
export type TopicInput = { kind: 'topics'; topics: number; document: string; seed: number };
export type TopicOutput = {
  topics: { word: string; probability: number }[][];
  /** Topic shares of each corpus document. */
  mixes: number[][];
  /** Documents that agree with the most common theme of their main topic. */
  grouped: number;
  /** Topics that are the main topic of at least one document. */
  used: number;
  document: { mix: number[] | null; known: string[]; unknown: string[] };
};

export const SPAM = [
  'win a free phone today', 'claim your free prize now', 'free entry win cash now', 'your account needs a check call now',
  'cheap loans approved today apply now', 'you won a cash prize call today', 'limited offer buy two get one free',
  'click the link to claim your reward', 'earn cash from home apply today', 'free tickets text win to claim',
  'your loan is approved claim cash now', 'special offer free trial ends today',
];
export const NORMAL = [
  'are we still on for lunch today', 'can you send me the report', 'the meeting moved to three',
  'i will call you after work', 'thanks for the lovely dinner', 'please buy milk on the way home',
  'see you at the station tonight', 'the train is late again', 'happy birthday and have a great day',
  'did you finish the project report', 'we meet for coffee tomorrow', 'dinner is at seven tonight',
];
export const SPAM_MESSAGE = 'Call me about the free pizza tomorrow';
/** Messages on which MultinomialNB and BernoulliNB disagree at the default settings. */
export const DISAGREEMENTS = { absent: 'Approved the loan', repeated: 'Free free free! Are you on the way' } as const;
/** Slider positions of alpha: powers of ten from 0.01 to 10. */
export const alphaOf = (exponent: number) => Number((10 ** exponent).toPrecision(2));

export type SpamInput = { kind: 'spam'; message: string; repeat: number; alpha: number; spam: string[]; normal: string[] };
export type Evidence = {
  word: string;
  /** Occurrences in the reader's message. */
  count: number;
  /** Training messages of each class that contain the word. */
  inSpam: number;
  inNormal: number;
  /** Log-likelihood ratio that this word adds. Positive favors spam. */
  value: number;
};
export type Score = { prior: number; present: number; absent: number; total: number; probability: number; spam: boolean; correct: number };
export type SpamOutput = {
  /** Training messages that can be left out while both classes keep at least one. `correct` counts among them. */
  judged: number;
  /** Words of the message that the training messages do not contain. */
  unseen: string[];
  /** Words of the message under MultinomialNB. */
  words: Evidence[];
  /** Vocabulary words missing from the message under BernoulliNB, strongest first. */
  missing: Evidence[];
  multinomial: Score;
  bernoulli: Score;
} | null;

export const ticketNames = ['Billing', 'Delivery', 'Account', 'Outage'] as const;
/** The class whose training documents become scarce. */
export const RARE = 3;
export const LARGE_CLASS = 40;
export const HELD_OUT = 40;
export const SAMPLES = 8;
/** Divisors of LARGE_CLASS, so that every ratio is exact. */
export const RATIOS = [1, 2, 4, 5, 8, 10, 20];
export const rareCount = (ratio: number) => LARGE_CLASS / ratio;

const TICKET_WORDS = [
  'invoice charge refund card price payment receipt tax plan month bank fee discount yearly currency credit total overdue budget coupon',
  'parcel courier address late track box street driver damaged return warehouse shipment door weight customs stamp van city pickup label',
  'password login email profile reset code name locked settings phone username session verify token avatar language privacy device signup birthday',
  'server down error timeout offline crash slow unreachable failed status network restart database gateway latency monitor cluster backup memory traffic',
].map(words => words.split(' '));
const COMMON_WORDS = ('please help today still order website page support problem again cannot need customer since question update thanks hello team '
  + 'morning week now know tell work open first time new other look check happen message wait answer long day try soon').split(' ');
const SPECIFIC = 0.3;
const OTHER = 0.1;

/** A made-up support ticket: words of its own subject, of other subjects, and words every ticket uses. */
export function drawTicket(subject: number, random: Random): string {
  const pick = (words: string[]) => words[Math.floor(random() * words.length)];
  return Array.from({ length: 8 + Math.floor(random() * 5) }, () => {
    const draw = random();
    if (draw < SPECIFIC) return pick(TICKET_WORDS[subject]);
    if (draw < SPECIFIC + OTHER) return pick(TICKET_WORDS[Math.floor(random() * TICKET_WORDS.length)]);
    return pick(COMMON_WORDS);
  }).join(' ');
}

export function drawTickets(sizes: number[], seed: number): { text: string; subject: number }[] {
  const random = createRandom(seed);
  return sizes.flatMap((size, subject) => Array.from({ length: size }, () => ({ text: drawTicket(subject, random), subject })));
}

export type TicketModel = 'multinomial' | 'uniform' | 'complement';
export const ticketModelNames: Record<TicketModel, string> = {
  multinomial: 'MultinomialNB',
  uniform: 'MultinomialNB, equal priors',
  complement: 'ComplementNB',
};
/** `ratio` is one of RATIOS. */
export type TicketInput = { kind: 'tickets'; ratio: number; alpha: number; norm: boolean };
export type TicketScore = { recall: number; precision: number | null; others: number };
export type TicketOutput = {
  ratio: number;
  scores: Record<TicketModel, TicketScore>;
  /** Recall of the rare class at each of RATIOS. */
  curves: Record<TicketModel, number[]>;
  /** Held-out tickets of the rare class and their predictions after the first training set. */
  examples: { text: string; multinomial: number; complement: number }[];
};

export const attributes = [
  { name: 'Outlook', values: ['Sunny', 'Overcast', 'Rain', 'Fog'] },
  { name: 'Temperature', values: ['Hot', 'Mild', 'Cool'] },
  { name: 'Humidity', values: ['High', 'Normal'] },
  { name: 'Wind', values: ['Weak', 'Strong'] },
] as const;
export const playNames = ['Stay home', 'Play'] as const;
/** Category codes per attribute, then 1 for "Play". No row has fog. */
export const WEATHER: number[][] = [
  [0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [1, 0, 0, 0, 1], [2, 1, 0, 0, 1], [2, 2, 1, 0, 1], [2, 2, 1, 1, 0], [1, 2, 1, 1, 1],
  [0, 1, 0, 0, 0], [0, 2, 1, 0, 1], [2, 1, 1, 0, 1], [0, 1, 1, 1, 1], [1, 1, 0, 1, 1], [1, 0, 1, 0, 1], [2, 1, 0, 1, 0],
];
export type WeatherInput = { kind: 'weather'; choice: number[]; alpha: number };
export type WeatherOutput = {
  /** Prior and posterior probability of each class. */
  prior: number[];
  posterior: number[];
  predicted: number;
  /** Per attribute: P(value | class) and the row counts behind it, as [class][value]. */
  tables: { probability: number[][]; count: number[][] }[];
};

export type Input = CountInput | HashInput | TopicInput | SpamInput | TicketInput | WeatherInput;
