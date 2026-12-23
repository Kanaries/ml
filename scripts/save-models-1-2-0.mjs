/**
 * Writes test_data/saved_models_1_2_0_calls.json.gz with the published 1.2.0
 * package: models that the conformance fixture (saved_models_1_2_0.json.gz)
 * leaves out, and what they returned. The file is a frozen record of 1.2.0.
 *
 *   npm pack @kanaries/ml@1.2.0 && tar xzf kanaries-ml-1.2.0.tgz
 *   node scripts/save-models-1-2-0.mjs ./package
 */
import { createRequire } from 'module';
import { writeFileSync } from 'fs';
import path from 'path';
import { gzipSync } from 'zlib';

const root = path.resolve(process.argv[2]);
const require = createRequire(import.meta.url);
const { version } = require(path.join(root, 'package.json'));
if (version !== '1.2.0') throw new Error(`expected 1.2.0, got ${version}`);
const ml = require(path.join(root, 'build/index.js'));
const { Bayes, Clusters, Ensemble, FeatureExtraction, FeatureSelection, Isotonic, Kernel, Linear, Manifold, MultiOutput, Multiclass, Neighbors, SVM, Tree, utils } = ml;
const { Preprocessing, ModelSelection, MultiLabelBinarizer } = utils;

let state = 7;
const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
const round = value => Math.round(value * 1000) / 1000;
const labels = Array.from({ length: 45 }, (_, i) => i % 3);
const X = labels.map(label => [round(random() * 4 + label * 1.5), round(random() * 4 - label), round(random() * 3), round(random())]);
const binary = X.map(row => Number(row[0] + row[1] > 3.5));
const target = X.map(row => round(2 * row[0] - row[1] + random()));
const Y = X.map((_, i) => [binary[i], Number(X[i][2] > 1.5)]);
const targets = X.map((row, i) => [target[i], round(row[2] - row[0])]);
const rows = X.slice(0, 15);
const texts = ['the cat sat on the mat', 'a dog and a cat', 'the dog barked', 'on the mat, a mouse'];
const table = [['red', 1], ['blue', 2], ['red', 3], ['green', 1]];
const records = [{ city: 'Oslo', size: 3 }, { city: 'Rome', size: 1 }, { size: 2 }];
const counts = [[1, 0, 2], [0, 3, 1], [4, 0, 0]];

const saved = [];
/** `calls` are run on the fitted model, each a method name followed by its arguments. */
function save(name, model, fit, ...calls) {
    if (fit) model.fit(...fit);
    const results = calls.map(([method, ...args]) => ({ method, args, result: model[method](...args) }));
    saved.push(JSON.parse(JSON.stringify({ name, model, calls: results })));
}

const logistic = () => new Linear.LogisticRegression({ learningRate: 0.1, maxIter: 100 });
const tree = props => new Tree.DecisionTreeClassifier({ max_depth: 3, randomState: 1, ...props });
const predict = ['predict', rows];
const transform = ['transform', rows];

save('Pipeline', new ml.Pipeline({ steps: [['scale', new Preprocessing.StandardScaler()], ['model', logistic()]] }), [X, binary], predict, ['predictProba', rows]);
save('Pipeline of a LinearSVC', new ml.Pipeline({ steps: [['scale', new Preprocessing.MinMaxScaler()], ['model', new SVM.LinearSVC({ maxIter: 50 })]] }), [X, binary], predict);
save('ColumnTransformer', new ml.ColumnTransformer({ transformers: [['a', new Preprocessing.StandardScaler(), [0, 1]], ['b', new Preprocessing.MinMaxScaler(), [2]]], remainder: 'passthrough' }), [X], transform);
save('FeatureUnion', new ml.FeatureUnion({ transformerList: [['a', new Preprocessing.StandardScaler()], ['b', new Preprocessing.MinMaxScaler()]] }), [X], transform);
for (const name of ['CountVectorizer', 'TfidfVectorizer', 'HashingVectorizer']) save(name, new FeatureExtraction[name](name === 'HashingVectorizer' ? { nFeatures: 16 } : {}), [texts], ['transform', texts]);
save('DictVectorizer', new FeatureExtraction.DictVectorizer(), [records], ['transform', records]);
save('TfidfTransformer', new FeatureExtraction.TfidfTransformer(), [counts], ['transform', counts]);
save('FeatureHasher', new FeatureExtraction.FeatureHasher({ nFeatures: 16 }), [records], ['transform', records]);
save('IsotonicRegression', new Isotonic.IsotonicRegression(), [X.map(row => row[0]), target], ['predict', [0.5, 1.7, 3, 4.2]]);
save('MultiLabelBinarizer', new MultiLabelBinarizer(), [[['a', 'b'], ['c'], ['a']]], ['transform', [['b'], ['a', 'c']]], ['inverseTransform', [[1, 0, 1]]]);
save('LabelEncoder', new Preprocessing.LabelEncoder(), [[5, 3, 9, 3]], ['transform', [9, 3, 5]], ['inverseTransform', [0, 2]]);
save('LabelBinarizer', new Preprocessing.LabelBinarizer(), [[5, 3, 9, 3]], ['transform', [9, 3, 5]]);
for (const name of ['OrdinalEncoder', 'OneHotEncoder']) save(name, new Preprocessing[name](), [table], ['transform', table]);
save('GridSearchCV', new ModelSelection.GridSearchCV({ estimator: tree(), paramGrid: { max_depth: [1, 3] }, cv: 3 }), [X, labels], predict);
save('RandomizedSearchCV', new ModelSelection.RandomizedSearchCV({ estimator: tree(), paramDistributions: { max_depth: [1, 2, 3] }, nIter: 2, cv: 3, randomState: 1 }), [X, labels], predict);
save('ClassifierChain', new MultiOutput.ClassifierChain({ estimator: logistic() }), [X, Y], predict, ['predictProba', rows]);
save('MultiOutputClassifier', new MultiOutput.MultiOutputClassifier({ estimator: logistic() }), [X, Y], predict, ['predictProba', rows]);
save('MultiOutputRegressor', new MultiOutput.MultiOutputRegressor({ estimator: new Linear.LinearRegression() }), [X, targets], predict);
save('RegressorChain', new MultiOutput.RegressorChain({ estimator: new Linear.LinearRegression() }), [X, targets], predict);
save('SelectFromModel', new FeatureSelection.SelectFromModel({ estimator: tree() }), [X, labels], transform);
save('RFE', new FeatureSelection.RFE({ estimator: tree(), nFeaturesToSelect: 2 }), [X, labels], transform, predict);
save('RFECV', new FeatureSelection.RFECV({ estimator: tree(), cv: 3 }), [X, labels], transform, predict);
save('KernelDensity', new Kernel.KernelDensity({ bandwidth: 0.7 }), [X], ['scoreSamples', rows]);
save('NearestNeighbors', new Neighbors.NearestNeighbors({ nNeighbors: 3 }), [X], ['kneighbors', rows]);

// these keep no result of fitPredict, so what must survive is the parameters
save('DBScan', new Clusters.DBScan({ eps: 1.2, minSamples: 3 }), null, ['fitPredict', X]);
save('OPTICS', new Clusters.OPTICS({ minSamples: 4 }), null, ['fitPredict', X]);
for (const [name, props] of [['MDS', { nComponents: 2, randomState: 1 }], ['SpectralEmbedding', { nComponents: 2 }], ['TSNE', { perplexity: 5, nIter: 50, randomState: 1 }]]) {
    const model = new Manifold[name](props);
    model.fitTransform(X);
    save(name, model, null, ['getEmbedding']);
}

// members without scores in 1.2.0
const members = {
    LinearSVC: () => new SVM.LinearSVC({ maxIter: 50 }),
    RidgeClassifier: () => new Linear.RidgeClassifier(),
    KNearestNeighbors: () => new Neighbors.KNearestNeighbors({ nNeighbors: 3 }),
    MultinomialNB: () => new Bayes.MultinomialNB(),
    DecisionTreeClassifier: tree,
    RandomForestClassifier: () => new Ensemble.RandomForestClassifier({ nEstimators: 5, randomState: 1 }),
};
const positive = X.map(row => row.map(Math.abs));
for (const [name, create] of Object.entries(members)) {
    for (const wrapper of ['OneVsRestClassifier', 'OneVsOneClassifier']) {
        save(`${wrapper} of ${name}`, new Multiclass[wrapper]({ estimator: create() }), [positive, labels], ['predict', positive]);
    }
}

// parameters that 2.0 refuses
save('DecisionTreeClassifier, maxDepth 0', tree({ max_depth: 0 }), [X, labels], predict);
save('DecisionTreeRegressor, maxDepth 2.5', new Tree.DecisionTreeRegressor({ max_depth: 2.5 }), [X, target], predict);
save('DecisionTreeRegressor, minSamplesSplit 1', new Tree.DecisionTreeRegressor({ max_depth: 3, min_samples_split: 1 }), [X, target], predict);
save('RandomForestClassifier, two spellings', new Ensemble.RandomForestClassifier({ nEstimators: 5, randomState: 1, maxFeatures: 'sqrt', max_features: 'log2' }), [X, labels], predict);
save('LinearSVC, tol 0', new SVM.LinearSVC({ maxIter: 50, tol: 0 }), [X, binary], predict);
save('LinearSVR, tol 0', new SVM.LinearSVR({ maxIter: 50, tol: 0 }), [X, target], predict);
save('IsolationForest, contamination 0', new Ensemble.IsolationForest({ contamination: 0, randomState: 1 }), [X], ['anomalyScore', X[0]]);
save('DecisionTreeClassifier, null parameters', tree({ min_samples_split: null, criterion: null }), [X, labels], predict);
save('KNeighborsRegressor, weights null', new Neighbors.KNeighborsRegressor({ nNeighbors: 3, weights: null }), [X, target], predict);
save('RadiusNeighborsRegressor, weights foo', new Neighbors.RadiusNeighborsRegressor({ radius: 6, weights: 'foo' }), [X, target], predict);

// leaves in which two classes tie
const coarse = X.map(row => row.map(value => Math.round(value / 3)));
save('ExtraTreeClassifier with ties', new Tree.ExtraTreeClassifier({ max_depth: 2, randomState: 3 }), [[...coarse, [9, 9, 9, 9], [9, 9, 9, 9]], [...labels, 2, 0]], ['predict', [...coarse, [9, 9, 9, 9]]]);
save('BaggingClassifier of small trees', new Ensemble.BaggingClassifier({ nEstimators: 3, max_depth: 2, randomState: 1 }), [X, labels], predict);
save('BaggingClassifier, two spellings', new Ensemble.BaggingClassifier({ nEstimators: 3, maxDepth: 3, max_depth: 2, randomState: 1 }), [X, labels], predict);
save('BaggingClassifier, refused parameters', new Ensemble.BaggingClassifier({ nEstimators: 3, max_depth: 0, min_samples_split: 1, criterion: null, randomState: 1 }), [X, labels], predict);
const kmeans = new Clusters.KMeans({ n_clusters: 3, random_state: 1, n_init: 0 });
kmeans.fitPredict(X);
save('KMeans, nInit 0', kmeans, null, ['getCentroids'], ['getInertia']);

const out = new URL('../test_data/saved_models_1_2_0_calls.json.gz', import.meta.url);
writeFileSync(out, gzipSync(JSON.stringify(saved), { level: 9 }));
console.log(`${saved.length} models`);
