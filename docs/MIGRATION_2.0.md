# Moving from 1.x to 2.0

2.0 makes the core estimators give the same answers as scikit-learn, and makes
wrong calls fail with a clear error instead of returning a plausible number.
Most code needs few changes: the old snake_case parameter names still work, and
models saved by 1.x still load.

**2.0 is not released yet.** This page describes the code on the `master` branch.

## Check these first

These changes give different results without an error.

| What | 1.x | 2.0 | To keep the 1.x result |
| --- | --- | --- | --- |
| `IsolationForest.predict` | 1 = outlier, 0 = inlier | **-1 = outlier, 1 = inlier**, like the other detectors | `labels.map(label => (label === -1 ? 1 : 0))` |
| `LogisticRegression` | no penalty; 1000 steps of gradient descent | `C: 1` (L2 penalty); L-BFGS until `tol` | `C: null` for no penalty. The result is the true optimum, so it still differs from a fit that had not converged |
| `LinearSVC`, `LinearSVR` | subgradient steps, often far from the optimum | the solvers of LIBLINEAR, which reach it; `LinearSVC` uses the squared hinge loss | none; `loss: 'hinge'` selects the loss `LinearSVC` had in 1.x |
| `LinearSVC`, `LinearSVR` intercept | hardly penalized | penalized like a coefficient, as in scikit-learn | `interceptScaling: 10` weakens the penalty |
| `DecisionTreeClassifier`, `ExtraTreeClassifier` | `criterion: 'entropy'` | `criterion: 'gini'` | `criterion: 'entropy'` |
| `RandomForestClassifier`, `BaggingClassifier` | majority of the trees' labels | average of the trees' probabilities | none |
| Everything with a `randomState`: splits, folds, generated data, models | small seeds began with a number close to 0, so `trainTestSplit` put the first row in the test set for almost every seed below 50 | the seed is mixed first, so **the same seed gives another split, dataset or model** | none; store the split, or load the saved model |
| Trees, forests, bagging and `IsolationForest` with a `randomState` | | the trees are also built in another order, so predictions and `anomalyScore` change after a refit | none; load the saved model |
| `LocallyLinearEmbedding` | an approximation that depended on `randomState` and could be far off | the exact eigenvectors, as in scikit-learn with `eigen_solver='dense'`; `reg` applies only to the local weights and `randomState` has no effect. Slower above a few hundred rows | none |
| `SparsePCA` | started from one fixed random vector, and often threw *alpha too large* | starts from the leading eigenvector; throws only when no loading can survive `alpha` | none |
| `OneVsRestClassifier` around a classifier that had only `predict` (`LinearSVC`, `RidgeClassifier`, `KNearestNeighbors`, `DecisionTreeClassifier`, ...) | the first class whose member says yes | the class with the highest score | none; saved models keep the old rule |
| `QuantileRegressor` | could stop far from the optimum | an exact simplex method; `tol` and `maxIter` hardly matter | none |
| `maxDepth: null` of `GradientBoosting*` | 3 | no limit | leave it out |
| `KMeans` | `maxIter: 30`; `tol` compared the inertia | `maxIter: 300`; `tol` compares the movement of the centers | `maxIter: 30` |

## Calls that now throw

These errors have a name you can test for: `InvalidParameterError`,
`InvalidInputError` or `NotFittedError`, exported from `Base`.

- **Unknown parameters.** 1.x ignored them, so a typo trained a default model.
  `new KMeans({ nClustres: 3 })` now says *Did you mean "nClusters"?*
- **Removed parameters.** `learningRate` of `LogisticRegression`, `LinearSVC` and
  `LinearSVR`: the new solvers choose their own steps. Delete it. `splitter` of
  `ExtraTreeRegressor` and `ExtraTreesRegressor` also went: the splits are always random.
- **Bad input.** Empty `X`, rows of different lengths, `NaN` or infinite values,
  strings, and `y` of another length. 1.x returned `[]` or `NaN` for some of
  these. `NaN` still means *missing* for `HistGradientBoosting*`, the imputers,
  `RobustScaler`, `PowerTransformer` and `QuantileTransformer`.
- **A row of targets per sample** for a model with one output. Use the
  `MultiOutput` wrappers, or `PLSRegression`.
- **Another number of features** at prediction than at training.
- **Prediction before `fit`.**
- **`sampleWeight` where it has no effect.** 1.x accepted and ignored it.
- **Limits of trees.** `maxDepth` must be an integer of at least 1, or `null` for
  no limit; `minSamplesSplit` an integer of at least 2.
- **`KMeans` with more clusters than samples.**
- **`NuSVC` without a finite solution**, usually because `nu` is at the largest
  value the class sizes allow. 1.x predicted one class for every row.
- **`LocallyLinearEmbedding` with `nComponents` not below the number of samples.**
- **Values that made no sense**, such as `weights: 'foo'`, `nEstimators: 0` or
  `learningRate: 0`.

`LinearRegression` does the opposite: collinear columns used to throw, and now
give the least-squares solution with the smallest coefficients.

## Names

Parameters are camelCase everywhere. The scikit-learn spelling (`n_clusters`,
`max_depth`, `random_state`) and the old names below are accepted too, so
constructors keep working. `getParams()` returns only the camelCase names, so
code that reads its result must change.

| Class | Old name | Name in 2.0 |
| --- | --- | --- |
| `KNearestNeighbors` | `kNeighbors`, `weightType`, `distanceType`, `pNorm` | `nNeighbors`, `weights`, `metric`, `p` |
| `DBScan`, `MeanShift` | `distanceType` | `metric` |
| `IsolationForest` | `subsampling_size`, `tree_num` | `maxSamples`, `nEstimators` |
| `XGBoostClassifier`, `XGBoostRegressor` | `reg_lambda`, `colsample_bytree` | `lambda`, `colsampleByTree` |

Passing one parameter under two names with different values throws.

**In TypeScript** the constructors accept all these names, but the `*Props` types
now have only the camelCase ones. Annotate a configuration written with other
names as `Base.ParamsInput<Ensemble.RandomForestClassifierProps>`, or rename its keys.

## Fitted models

- **Clusterers** all have `fit(X)`, `fitPredict(X)` and `labels`. Those with
  centers also have `predict(X)` and `clusterCenters`; `KMeans`, `MiniBatchKMeans`,
  `BisectingKMeans` and `EMeans` have `inertia`. `getLabels()`, `getCentroids()`
  and `getInertia()` still work, and return copies.
- **`coef` of two-class linear classifiers** is one weight per feature, and
  `intercept` a number, for `LogisticRegression`, `LinearSVC`, `RidgeClassifier`,
  `SGDClassifier` and `Perceptron`. 1.x had one row per class in some of them.
- **`IsolationForest`** has `scoreSamples(X)` and `decisionFunction(X)`; higher
  means more normal, and `decisionFunction` is negative for outliers.
  `anomalyScore(x)` has the same definition as before.

## New

- `predictProba` on decision trees, forests, bagging, `KNearestNeighbors`,
  `RadiusNeighborsClassifier` and every naive Bayes classifier.
- `sampleWeight` in `fit` of trees, forests, bagging, naive Bayes, linear models
  and the linear SVMs.
- Linear models and support vector machines print a warning when they stop at
  `maxIter` before converging.
- `fitIntercept` on `LinearRegression`, `LogisticRegression`, `LinearSVC` and `LinearSVR`.

## For authors of estimators

- `ClusterBase.fit(X, sampleWeight?)` is abstract: a subclass implements `fit`
  and stores `labelsState`, and gets `fitPredict` and `labels`.
- `Ensemble.fitForest` takes `(X, y, sampleWeight, options)`; pass `undefined`
  when there are no weights. `Ensemble.predictForestClassification` is gone:
  average the members' `predictProba`.
- [estimator-contract.md](estimator-contract.md) describes the checks that
  `registerEstimator` adds.

## Saved models

`loadModel()` reads files written by 1.x. A test loads models of every 1.2.0
estimator, saved by that release, and compares their results with the ones
1.2.0 gave; they are equal, apart from the `IsolationForest` labels above and
`DummyClassifier` with the strategy `stratified` or `uniform`, which draws other
random labels from the same seed. A
parameter value that 2.0 refuses, such as `max_depth: 0`, is replaced by the
nearest valid one or by the one 1.x used in its place, which matters only if you
fit the model again.

1.x cannot read files written by 2.0: it stops with *Unsupported model format
version 2*. Update every reader before the first writer.
