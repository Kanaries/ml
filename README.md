![@kanaries/ml — Machine Learning in JavaScript & TypeScript, illustrated with three K-means clusters](https://github.com/user-attachments/assets/96ffb399-457f-4863-83de-10bf533ed17a)

# @kanaries/ml — Machine Learning in JavaScript & TypeScript

[![npm version](https://img.shields.io/npm/v/%40kanaries%2Fml)](https://www.npmjs.com/package/@kanaries/ml)
[![npm downloads](https://img.shields.io/npm/dm/%40kanaries%2Fml)](https://www.npmjs.com/package/@kanaries/ml)
![CI](https://github.com/kanaries/ml/actions/workflows/ci.yml/badge.svg)
![License](https://github.com/kanaries/ml/blob/master/LICENSE)

**@kanaries/ml** is a zero-dependency classical machine learning library for JavaScript and TypeScript with a **scikit-learn-style API** covering **93 / 118 scikit-learn 1.5 estimators (78.8%) and 65 / 88 transformers (73.9%)**. Train, serialize, and run classification, regression, clustering, dimensionality reduction, text TF-IDF, and anomaly detection models directly in the browser, Node.js, or edge runtimes (Cloudflare Workers, Vercel Edge) — no Python backend or native `node-gyp` binaries required.

[Documentation](https://ml.kanaries.net/docs) · [Interactive ML Tools](https://ml.kanaries.net/tools) · [Algorithm Playgrounds](https://ml.kanaries.net/playground) · [API Reference](https://ml.kanaries.net/docs/apis) · [sklearn Equivalents](https://ml.kanaries.net/docs/sklearn-equivalents) · [llms.txt](https://ml.kanaries.net/llms.txt) · [npm](https://www.npmjs.com/package/@kanaries/ml) · [Issues](https://github.com/Kanaries/ml/issues)

> **This README describes 2.0, which is not released yet.** The published version is 1.2.0. See [Moving from 1.x to 2.0](./docs/MIGRATION_2.0.md) for the differences.

## Features

- **78.8% scikit-learn estimator parity** — 93 estimators and 65 transformers across 30+ modules, verified by fixture parity tests against scikit-learn ([coverage report](./docs/coverage-vs-sklearn.md))
- **Composable `Pipeline` & `ColumnTransformer`** — chain scaling, imputation, encoding, `FeatureUnion`, and estimators without train/test leakage
- **Portable JSON model persistence** — `model.toJSON()` and `loadModel()` save and restore full fitted models and pipelines across browser `localStorage`, edge KV, and Node.js
- **Modern gradient boosting & ensembles** — `HistGradientBoostingClassifier`/`Regressor` (native `NaN` handling), `XGBoostClassifier`/`Regressor`, `GradientBoosting`, `RandomForest`, `ExtraTrees`, `AdaBoost` (SAMME), `Bagging`, and `IsolationForest`
- **Clustering & vector workloads** — `KMeans` (`k-means++`), `EMeans` (moving-average dense vector clustering), `DBSCAN`, `HDBSCAN`, `OPTICS`, `MeanShift`, `Birch`, `BisectingKMeans`, `AffinityPropagation`, and `GaussianMixture` / `BayesianGaussianMixture`
- **Tabular neural networks & Gaussian processes** — `MLPClassifier`, `MLPRegressor`, `BernoulliRBM`, `GaussianProcessClassifier`, and `GaussianProcessRegressor`
- **Sparse text pipelines** — `CountVectorizer`, `TfidfTransformer`, and `TfidfVectorizer` feed `CSRMatrix` directly into sparse-aware Naive Bayes models
- **Model selection & inspection** — `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, `GridSearchCV`, `RandomizedSearchCV`, `crossValScore`, `permutationImportance`, and `partialDependence`
- **Dense matrix toolkit** — creation, arithmetic, statistics, LU/QR/Cholesky/SVD, symmetric eigendecomposition, and linear solvers through `@kanaries/ml/matrix`
- **Runs anywhere JavaScript runs** — browsers, Node.js, and edge runtimes, with Web Worker / worker-thread support via `utils.asyncMode`, subpath imports (`@kanaries/ml/clusters`), full TypeScript types, and **zero runtime dependencies**

Try `@kanaries/ml` without installing anything: open the browser-based [outlier calculator (IQR, Z-score, Grubbs & Isolation Forest)](https://ml.kanaries.net/tools/outlier-calculator), [quadratic regression calculator](https://ml.kanaries.net/tools/quadratic-regression-calculator), [linear & Ridge regression calculator](https://ml.kanaries.net/tools/linear-regression-calculator), [confusion matrix & F1 calculator](https://ml.kanaries.net/tools/confusion-matrix-calculator), [ROC-AUC & PR curve calculator](https://ml.kanaries.net/tools/roc-auc-calculator), [logistic regression calculator](https://ml.kanaries.net/tools/logistic-regression-calculator), [polynomial regression calculator](https://ml.kanaries.net/tools/polynomial-regression-calculator), or [customer segmentation & RFM tool](https://ml.kanaries.net/tools/customer-segmentation). Explore interactive [PCA](https://ml.kanaries.net/playground/pca), [KNN](https://ml.kanaries.net/playground/knn), [gradient descent](https://ml.kanaries.net/playground/gradient-descent), [K-Means](https://ml.kanaries.net/playground/kmeans), [decision tree](https://ml.kanaries.net/playground/decision-tree), and [Random Forest](https://ml.kanaries.net/playground/random-forest) playgrounds with side-by-side JS and Python code.

## How it compares

`@kanaries/ml` focuses on **classical tabular, clustering, anomaly-detection, and text ML** — the scikit-learn side of ML — rather than GPU deep learning. See the [detailed runtime comparison guide](https://ml.kanaries.net/docs/guides/javascript-ml-libraries-comparison).

| Library | Focus | Choose it when |
| --- | --- | --- |
| **@kanaries/ml** | Classical ML with a scikit-learn-style API (zero deps, pure TS) | You work with tabular data, clustering, anomaly detection, TF-IDF, or pipelines in browser, Node.js, or Edge without a Python backend |
| **TensorFlow.js / ONNX Runtime Web** | Deep learning, GPU-accelerated tensor graphs | You need CNNs, audio/vision models, or transformer embeddings (pair them with `@kanaries/ml` for downstream clustering or anomaly detection) |
| **Pyodide** | Full CPython + NumPy + scikit-learn in WASM | You are building an in-browser Python notebook and can afford a 15–40 MB WASM cold start |
| **ml.js** | Collection of standalone numeric/ML packages | You want individual independent packages rather than a unified `Pipeline` + serialization ecosystem |

## Installation

```sh
npm install @kanaries/ml
# or
yarn add @kanaries/ml
```

Import from the root package or use **subpath imports** (`@kanaries/ml/clusters`, `@kanaries/ml/ensemble`, `@kanaries/ml/linear`, `@kanaries/ml/pipeline`, `@kanaries/ml/metrics`, etc.) to keep browser and edge bundles lean:

```ts
import { KMeans } from '@kanaries/ml/clusters';
import { IsolationForest } from '@kanaries/ml/ensemble';
```

## Quick Start

### End-to-End Pipeline & Portable JSON Serialization

```ts
import { Pipeline, loadModel, Linear, utils, Metrics } from '@kanaries/ml';

const trainX = [
    [1.0, 100], [1.4, 105], [2.0, 110],
    [8.0, 20],  [8.6, 18],  [9.1, 15],
];
const trainY = [0, 0, 0, 1, 1, 1];

const pipe = new Pipeline({
    steps: [
        ['scaler', new utils.Preprocessing.StandardScaler()],
        ['clf', new Linear.LogisticRegression({ learningRate: 0.1, maxIter: 400 })],
    ],
});
pipe.fit(trainX, trainY);

// Persist anywhere (localStorage, Cloudflare KV, S3, Postgres) and restore without Python
const json = JSON.stringify(pipe.toJSON());
const restored = loadModel(json) as typeof pipe;

const preds = restored.predict([[1.5, 104], [8.4, 19]]);
console.log({ preds, accuracy: Metrics.accuracyScore([0, 1], preds) });
```

## Python vs JavaScript / TypeScript Examples

All modern constructors in `@kanaries/ml` accept a single **options object** (preferred over legacy positional arguments). Parameters are camelCase; the scikit-learn spelling (`n_clusters`, `max_depth`) works too, and an unknown parameter is an error.

### LogisticRegression

<table>
<tr>
<th width="50%">Python (scikit-learn)</th>
<th width="50%">JavaScript / TypeScript (@kanaries/ml)</th>
</tr>
<tr>
<td>

```python
from sklearn.linear_model import LogisticRegression

X = [[0, 0], [1, 1], [1, 0], [0, 1]]
y = [0, 1, 1, 0]

clf = LogisticRegression(max_iter=500, random_state=0)
clf.fit(X, y)
pred = clf.predict([[0.9, 0.8], [0.2, 0.1]])
```

</td>
<td>

```ts
import { Linear } from '@kanaries/ml';

const X = [[0, 0], [1, 1], [1, 0], [0, 1]];
const y = [0, 1, 1, 0];

const clf = new Linear.LogisticRegression({ maxIter: 500 });
clf.fit(X, y);
const pred = clf.predict([[0.9, 0.8], [0.2, 0.1]]);
```

</td>
</tr>
</table>

### KMeans

<table>
<tr>
<th width="50%">Python (scikit-learn)</th>
<th width="50%">JavaScript / TypeScript (@kanaries/ml)</th>
</tr>
<tr>
<td>

```python
from sklearn.cluster import KMeans

X = [[0, 0], [0.2, 0.1], [4, 4], [4.1, 4.2]]

model = KMeans(n_clusters=2, random_state=0, n_init='auto')
labels = model.fit_predict(X)
```

</td>
<td>

```ts
import { Clusters } from '@kanaries/ml';

const X = [[0, 0], [0.2, 0.1], [4, 4], [4.1, 4.2]];

const model = new Clusters.KMeans({ nClusters: 2, randomState: 0 });
const labels = model.fitPredict(X);
```

</td>
</tr>
</table>

### DecisionTreeClassifier

<table>
<tr>
<th width="50%">Python (scikit-learn)</th>
<th width="50%">JavaScript / TypeScript (@kanaries/ml)</th>
</tr>
<tr>
<td>

```python
from sklearn.tree import DecisionTreeClassifier

X = [[0, 0], [1, 1], [1, 0], [0, 1]]
y = [0, 1, 1, 0]

clf = DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=0)
clf.fit(X, y)
pred = clf.predict([[0.9, 0.8], [0.1, 0.2]])
```

</td>
<td>

```ts
import { Tree } from '@kanaries/ml';

const X = [[0, 0], [1, 1], [1, 0], [0, 1]];
const y = [0, 1, 1, 0];

const clf = new Tree.DecisionTreeClassifier({ maxDepth: 3, criterion: 'gini', randomState: 0 });
clf.fit(X, y);
const pred = clf.predict([[0.9, 0.8], [0.1, 0.2]]);
```

</td>
</tr>
</table>

### IsolationForest

<table>
<tr>
<th width="50%">Python (scikit-learn)</th>
<th width="50%">JavaScript / TypeScript (@kanaries/ml)</th>
</tr>
<tr>
<td>

```python
from sklearn.ensemble import IsolationForest

X = [[0, 0], [0.1, 0.2], [0.2, 0.1], [8, 8]]

clf = IsolationForest(n_estimators=50, contamination=0.25, random_state=0)
clf.fit(X)
pred = clf.predict(X) # -1 anomaly, 1 normal
```

</td>
<td>

```ts
import { Ensemble } from '@kanaries/ml';

const X = [[0, 0], [0.1, 0.2], [0.2, 0.1], [8, 8]];

const clf = new Ensemble.IsolationForest({
    nEstimators: 50,
    contamination: 0.25,
    randomState: 0,
});
clf.fit(X);
const pred = clf.predict(X); // -1 anomaly, 1 normal
```

</td>
</tr>
</table>

For the full class-by-class mapping from Python to TypeScript, see [scikit-learn Equivalents in JS & TypeScript](https://ml.kanaries.net/docs/sklearn-equivalents).

## Supported Modules & Algorithms

- **[Pipeline & Serialization](https://ml.kanaries.net/docs/apis/pipeline)**: `Pipeline`, `makePipeline`, `ColumnTransformer`, `FeatureUnion`, `model.toJSON()`, `loadModel()`
- **[Ensemble](https://ml.kanaries.net/docs/apis/ensemble)**: `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `XGBoostClassifier`, `XGBoostRegressor`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `AdaBoostClassifier`, `AdaBoostRegressor`, `BaggingClassifier`, `BaggingRegressor`, `IsolationForest`, `VotingClassifier`, `VotingRegressor`, `StackingClassifier`, `StackingRegressor`
- **[Tree](https://ml.kanaries.net/docs/apis/tree)**: `DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTreeClassifier`, `ExtraTreeRegressor`
- **[Linear Models](https://ml.kanaries.net/docs/apis/linear)**: `LinearRegression`, `LogisticRegression`, `PolynomialRegression`, `RidgeRegression` (`Ridge`), `RidgeClassifier`, `LassoRegression` (`Lasso`), `ElasticNet`, `SGDClassifier`, `SGDRegressor`, `Perceptron`, `HuberRegressor`, `RANSACRegressor`, `TheilSenRegressor`, `QuantileRegressor`, `BayesianRidge`, `ARDRegression`, `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`
- **[Support Vector Machines](https://ml.kanaries.net/docs/apis/svm)**: `SVC`, `NuSVC`, `SVR`, `NuSVR`, `OneClassSVM`, `LinearSVC`, `LinearSVR`
- **[Neighbors](https://ml.kanaries.net/docs/apis/neighbors)**: `KNeighborsClassifier` (`KNearestNeighbors`), `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor`, `NearestNeighbors`, `NearestCentroid`, `LocalOutlierFactor`, `BallTree`, `KDTree`
- **[Naive Bayes](https://ml.kanaries.net/docs/apis/bayes)**: `GaussianNB`, `MultinomialNB`, `ComplementNB`, `BernoulliNB`, `CategoricalNB`
- **[Clustering](https://ml.kanaries.net/docs/apis/clusters)**: `KMeans`, `MiniBatchKMeans`, `EMeans`, `DBSCAN`, `HDBSCAN`, `OPTICS`, `MeanShift`, `AgglomerativeClustering`, `SpectralClustering`, `Birch`, `AffinityPropagation`, `BisectingKMeans`, `kmeansPlusPlus`
- **[Mixture Models](https://ml.kanaries.net/docs/apis/mixture)**: `GaussianMixture`, `BayesianGaussianMixture`
- **[Discriminant Analysis](https://ml.kanaries.net/docs/apis/discriminant-analysis)**: `LDA` (`LinearDiscriminantAnalysis`), `QDA` (`QuadraticDiscriminantAnalysis`)
- **[Neural Network](https://ml.kanaries.net/docs/apis/neural_network)**: `MLPClassifier`, `MLPRegressor`, `BernoulliRBM`
- **[Gaussian Processes](https://ml.kanaries.net/docs/apis/gaussian_process)**: `GaussianProcessClassifier`, `GaussianProcessRegressor`
- **[Kernel Methods](https://ml.kanaries.net/docs/apis/kernel)**: `KernelRidge`, `KernelDensity`, `RBFSampler`, `Nystroem`
- **[Text & Feature Extraction](https://ml.kanaries.net/docs/apis/feature_extraction)**: `CountVectorizer`, `TfidfTransformer`, `TfidfVectorizer`, `HashingVectorizer`, `DictVectorizer`, `FeatureHasher`
- **[Decomposition](https://ml.kanaries.net/docs/apis/decomposition)**: `PCA`, `TruncatedSVD`, `SparsePCA`, `KernelPCA`, `FastICA`, `NMF`, `IncrementalPCA`, `FactorAnalysis`, `LatentDirichletAllocation`
- **[Cross Decomposition](https://ml.kanaries.net/docs/apis/cross_decomposition)**: `PLSRegression`, `CCA`
- **[Manifold Learning](https://ml.kanaries.net/docs/apis/manifold)**: `TSNE`, `MDS`, `SpectralEmbedding`, `LocallyLinearEmbedding` (`LLE`), `Isomap`
- **[Covariance](https://ml.kanaries.net/docs/apis/covariance)**: `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS`, `GraphicalLasso`, `MinCovDet`, `EllipticEnvelope`
- **[Feature Selection](https://ml.kanaries.net/docs/apis/feature_selection)**: `SelectFromModel`, `RFE`, `RFECV`, `chi2`, `fClassif`, `mutualInfoClassif`, `mutualInfoRegression`
- **[Calibration, Multiclass, Multi-Output, Isotonic, Impute & Dummy](https://ml.kanaries.net/docs/apis)**: `CalibratedClassifierCV`, `OneVsRestClassifier`, `OneVsOneClassifier`, `MultiOutputClassifier`, `MultiOutputRegressor`, `ClassifierChain`, `RegressorChain`, `IsotonicRegression`, `IterativeImputer`, `DummyClassifier`, `DummyRegressor`, `TransformedTargetRegressor`, `GaussianRandomProjection`, `SparseRandomProjection`
- **[Semi-Supervised](https://ml.kanaries.net/docs/apis/semi_supervised)**: `LabelPropagation`, `LabelSpreading`, `SelfTrainingClassifier`
- **[Metrics, Datasets, Sparse Data & Utilities](https://ml.kanaries.net/docs/apis/metrics)**: classification/regression/clustering metrics, `CSRMatrix`, `Datasets` generators (`makeBlobs`, `makeMoons`, `makeClassification`, etc.), scalers, encoders, `permutationImportance`, `partialDependence`, splitters, `GridSearchCV`, `RandomizedSearchCV`, and `utils.asyncMode`

## For AI Agents & Coding Assistants

`@kanaries/ml` publishes structured, agent-readable discovery artifacts so coding and research agents can choose estimators and write exact TypeScript without hallucinations:

- **Canonical LLM index**: [`https://ml.kanaries.net/llms.txt`](https://ml.kanaries.net/llms.txt) (task routing, sklearn equivalents, guides, and module links)
- **Per-module compact context**: `https://ml.kanaries.net/llms/{module}.txt` (e.g. `/llms/clusters.txt`, `/llms/ensemble.txt`, `/llms/pipeline.txt`)
- **Machine-readable API & parameter catalog**: [`https://ml.kanaries.net/api/agent/catalog.json`](https://ml.kanaries.net/api/agent/catalog.json) (also bundled inside npm at `@kanaries/ml/catalog.json` and `@kanaries/ml/llms.txt`)
- **Agent search endpoint**: `https://ml.kanaries.net/api/agent/search?q={query}&limit={1-20}`
- **Context7 config**: [`context7.json`](./context7.json)
- **Agent Skill**: [`skills/kanaries-ml/SKILL.md`](./skills/kanaries-ml/SKILL.md)

## Advanced Features

### Model selection

```ts
import { utils, Tree } from '@kanaries/ml';

const search = new utils.ModelSelection.GridSearchCV({
    estimatorFactory: (params) => new Tree.DecisionTreeClassifier(params),
    paramGrid: { maxDepth: [2, 3, 5], criterion: ['gini', 'entropy'] },
    cv: 5,
});
search.fit(X, y);
console.log(search.bestParams, search.bestScore);
```

### Non-blocking execution with `asyncMode`

`utils.asyncMode` runs a synchronous function inside a Web Worker (browser) or `worker_threads` (Node.js) and returns a `Promise`:

```ts
import { utils } from '@kanaries/ml';

const heavy = (x: number) => x * x;
const runAsync = utils.asyncMode(heavy);

const result = await runAsync(5);
```

### Matrix operations

`@kanaries/ml/matrix` works on plain `number[][]` arrays, does not load any estimator, and never modifies its inputs:

```ts
import { matmul, transpose, solve, lstsq, svd } from '@kanaries/ml/matrix';

const X = [[1, 2], [3, 4], [5, 6]];
const gram = matmul(transpose(X), X); // [[35, 44], [44, 56]]
const solution = solve([[3, 1], [1, 2]], [9, 8]); // [2, 3]
const fit = lstsq([[1, 0], [1, 1], [1, 2]], [1, 2, 2]); // fit.solution ≈ [7 / 6, 1 / 2]
const { U, S, Vt } = svd(X); // X ≈ U @ diag(S) @ Vt
```

Invalid shapes, invalid values, and singular systems throw named errors. The same functions are available as `Matrix` from the root package. Prefer `Matrix` for new code; the older `Algebra` helpers keep their behavior. See the [matrix API](https://ml.kanaries.net/docs/apis/matrix).

## Development

```sh
# Install dependencies
yarn

# Run unit & sklearn-parity tests
npm run test

# Build the library (root + subpath exports + type definitions)
yarn build

# Test packed ESM, CJS, subpath, and TypeScript consumers
yarn test:package

# Regenerate coverage report vs scikit-learn 1.5
npm run coverage:sklearn
```

## License

[MIT](./LICENSE)
