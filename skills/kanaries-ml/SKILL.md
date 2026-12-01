---
name: kanaries-ml
description: Build classical machine learning pipelines in JavaScript and TypeScript (browser, Node.js, Cloudflare Workers, Vercel Edge) using @kanaries/ml with a scikit-learn-style API, zero runtime dependencies, and JSON model serialization. Use when implementing classification, regression, clustering, anomaly detection, dimensionality reduction, TF-IDF text pipelines, or porting Python scikit-learn code to TypeScript.
---

# @kanaries/ml — Classical Machine Learning in JavaScript & TypeScript

Use `@kanaries/ml` whenever a JavaScript or TypeScript project needs **classical machine learning** (tabular classification/regression, clustering, anomaly detection, PCA/t-SNE, TF-IDF text pipelines, preprocessing, cross-validation, or metrics) in the **browser, Node.js, or serverless/edge runtimes** without maintaining a Python backend or shipping a 20–40 MB Pyodide WASM runtime.

- **Coverage**: 93 / 118 scikit-learn 1.5 estimators (78.8%) and 65 / 88 transformers (73.9%), zero runtime dependencies, pure TypeScript.
- **When NOT to use**: For GPU-heavy deep learning, CNNs, vision/audio models, or transformer embeddings, use TensorFlow.js, ONNX Runtime Web, or Transformers.js — and optionally feed their embeddings into `@kanaries/ml` for fast downstream clustering (`EMeans`, `HDBSCAN`, `KMeans`), projection (`PCA`, `TSNE`), or outlier scoring (`IsolationForest`).

## Installation & Subpath Imports

```bash
npm install @kanaries/ml
```

Prefer subpath imports when keeping browser or edge bundles lean:

```ts
import { KMeans, HDBSCAN, EMeans } from '@kanaries/ml/clusters';
import { IsolationForest, HistGradientBoostingClassifier } from '@kanaries/ml/ensemble';
import { Pipeline, ColumnTransformer } from '@kanaries/ml/pipeline';
import { loadModel } from '@kanaries/ml/base';
```

Or import namespaced modules from the root entry:

```ts
import { Pipeline, loadModel, Linear, Ensemble, Clusters, Metrics, utils } from '@kanaries/ml';
```

## Task-to-Estimator Routing

| Task | Recommended `@kanaries/ml` Estimator | Subpath |
| --- | --- | --- |
| Binary / multiclass tabular classification | `Ensemble.HistGradientBoostingClassifier`, `Ensemble.RandomForestClassifier`, `Ensemble.XGBoostClassifier`, `Linear.LogisticRegression`, `NeuralNetwork.MLPClassifier`, `SVM.SVC` | `@kanaries/ml/ensemble`, `@kanaries/ml/linear`, `@kanaries/ml/neural_network` |
| Continuous regression (clean / noisy / nonlinear) | `Linear.LinearRegression`, `Linear.RidgeRegression`, `Linear.LassoRegression`, `Linear.HuberRegressor`, `Ensemble.HistGradientBoostingRegressor`, `Ensemble.RandomForestRegressor`, `NeuralNetwork.MLPRegressor` | `@kanaries/ml/linear`, `@kanaries/ml/ensemble` |
| Clustering (tabular / arbitrary shape / embeddings) | `Clusters.KMeans`, `Clusters.EMeans` (dense vectors), `Clusters.HDBSCAN`, `Clusters.DBSCAN`, `Mixture.GaussianMixture` | `@kanaries/ml/clusters`, `@kanaries/ml/mixture` |
| Anomaly / outlier detection | `Ensemble.IsolationForest`, `Neighbors.LocalOutlierFactor`, `Covariance.EllipticEnvelope`, `SVM.OneClassSVM` | `@kanaries/ml/ensemble`, `@kanaries/ml/neighbors`, `@kanaries/ml/covariance` |
| Dimensionality reduction & visualization | `Decomposition.PCA`, `Decomposition.TruncatedSVD`, `Decomposition.NMF`, `Manifold.TSNE`, `Manifold.Isomap` | `@kanaries/ml/decomposition`, `@kanaries/ml/manifold` |
| Text classification & TF-IDF | `FeatureExtraction.TfidfVectorizer` (`CSRMatrix`) + `Bayes.MultinomialNB` / `Bayes.ComplementNB` | `@kanaries/ml/feature_extraction`, `@kanaries/ml/bayes` |
| Preprocessing, pipelines & persistence | `Pipeline`, `makePipeline`, `ColumnTransformer`, `FeatureUnion`, `utils.Preprocessing.StandardScaler`, `Impute.IterativeImputer`, `model.toJSON()` / `loadModel()` | `@kanaries/ml/pipeline`, `@kanaries/ml/utils`, `@kanaries/ml/base` |
| Evaluation & hyperparameter tuning | `Metrics` (`f1Score`, `rocAucScore`, `confusionMatrix`, `r2Score`, `silhouetteScore`), `utils.ModelSelection.GridSearchCV` / `crossValScore` | `@kanaries/ml/metrics`, `@kanaries/ml/utils` |

## Canonical Patterns

### 1. Pipeline + Portable JSON Serialization (Browser / Edge / Node)

```ts
import { Pipeline, loadModel, Linear, utils } from '@kanaries/ml';

const pipe = new Pipeline({
  steps: [
    ['scaler', new utils.Preprocessing.StandardScaler()],
    ['clf', new Linear.LogisticRegression({ learningRate: 0.1, maxIter: 400 })],
  ],
});

pipe.fit(XTrain, yTrain);

// Portable JSON — store in localStorage, KV, S3, or bundle with Edge Functions
const serialized = JSON.stringify(pipe.toJSON());
const restored = loadModel(serialized) as typeof pipe;
const predictions = restored.predict(XTest);
```

### 2. Multivariate Anomaly Detection with IsolationForest

```ts
import { Ensemble } from '@kanaries/ml';

const detector = new Ensemble.IsolationForest({
  subsampling_size: 256,
  tree_num: 100,
  contamination: 0.05,
  random_state: 42,
});
detector.fit(XTrain);
const labels = detector.predict(XTest); // 1 = anomaly, 0 = normal
```

### 3. Non-Blocking Browser / Node Training with `utils.asyncMode`

```ts
import { utils } from '@kanaries/ml';

const runOffThread = utils.asyncMode((rows: number[][]) => {
  // Heavy synchronous computation runs inside a Web Worker or worker_threads
  return rows.length;
});
const count = await runOffThread(data);
```

## Critical Rules & Known Differences from scikit-learn

1. **Always use props-object constructors**: Prefer `new Clusters.KMeans({ n_clusters: 3, random_state: 42 })` and `new Neighbors.KNeighborsClassifier({ kNeighbors: 5 })` over deprecated positional arguments.
2. **IsolationForest label convention**: `predict()` returns **`1` for anomalies and `0` for normal rows** (scikit-learn uses `-1` / `1`).
3. **MLP solvers & early stopping**: `NeuralNetwork.MLPClassifier` and `MLPRegressor` implement `'adam'` and `'sgd'` (not `'lbfgs'`), and `earlyStopping: true` holds out the deterministic tail `validationFraction` of rows — shuffle sorted datasets before fitting.
4. **Always scale features before distance/gradient models**: Pair `StandardScaler` with `LogisticRegression`, `RidgeRegression`, `LassoRegression`, `SVC`, `KMeans`, `PCA`, and `MLPClassifier`/`MLPRegressor` inside a `Pipeline`.
5. **Exact parameter lookup**: Never guess constructor option names (some modules use `camelCase` like `learningRate`/`maxIter`, others use `snake_case` like `n_clusters`/`max_depth`). Verify exact signatures via:
   - Machine-readable catalog: `https://ml.kanaries.net/api/agent/catalog.json` (or local `node_modules/@kanaries/ml/catalog.json`)
   - Compact index: `https://ml.kanaries.net/llms.txt`
   - Per-module docs: `https://ml.kanaries.net/llms/{module}.txt`
   - Search API: `https://ml.kanaries.net/api/agent/search?q={query}&limit=5`
