---
title: JavaScript Machine Learning APIs with @kanaries/ml
description: "Browse @kanaries/ml JavaScript and TypeScript ML APIs: clustering, linear models, trees, ensembles, SVM, decomposition, metrics, and preprocessing utilities."
---

# JavaScript Machine Learning APIs

## Module overview

This page is the entry point to the full `@kanaries/ml` API catalog. It helps JavaScript and TypeScript teams choose the right algorithm family before diving into individual estimators such as K-Means, Logistic Regression, Isolation Forest, PCA, or k-Nearest Neighbors.

Use this catalog when you already know the kind of problem you need to solve, such as:

- classification or regression on tabular data
- clustering or segmentation without labels
- anomaly detection on product, telemetry, or transaction data
- dimensionality reduction for embeddings, charts, or preprocessing
- utility workflows such as non-blocking execution in browser or Node.js apps

## JavaScript implementation

`@kanaries/ml` provides a scikit-learn-like machine learning API for JavaScript and TypeScript so teams can build ML workflows directly in browser applications and Node.js services. Instead of treating ML as a separate Python-only layer, you can keep feature engineering, inference logic, interactive visualizations, and product code inside the same JS stack.

This is especially useful when someone searches for "machine learning in JavaScript", "TypeScript machine learning APIs", or "scikit-learn for JavaScript" and needs a practical module map rather than a single algorithm page.

## Quick navigation

- **[Pipeline](/docs/apis/pipeline)**: chain preprocessing, `ColumnTransformer`, `FeatureUnion`, and estimators without train/test leakage.
- **[Model Serialization](/docs/apis/serialization)**: save and load fitted models and pipelines with `toJSON()`, `loadModel()`, and `fromJSON()`.
- **[Clusters](/docs/apis/clusters)**: segment unlabeled data with K-Means, E-Means, Birch, Affinity Propagation, HDBSCAN, and related methods.
- **[Mixture Models](/docs/apis/mixture)**: fit soft probabilistic clusters and densities with `GaussianMixture` and `BayesianGaussianMixture`.
- **[Decomposition](/docs/apis/decomposition)**: reduce dimensions or separate latent structure with PCA, Kernel PCA, FastICA, NMF, Incremental PCA, Sparse PCA, and Truncated SVD.
- **[Discriminant Analysis](/docs/apis/discriminant-analysis)**: classify and project data with closed-form `LDA` and `QDA`.
- **[Ensemble](/docs/apis/ensemble)**: use Isolation Forest, AdaBoost, random forest, gradient boosting, XGBoost, and bagging models for anomaly detection, classification, and regression.
- **[Calibration](/docs/apis/calibration)**: calibrate classifier probabilities with Platt scaling (`sigmoid`) or isotonic regression via `CalibratedClassifierCV`.
- **[Multiclass](/docs/apis/multiclass)**: extend binary classifiers to multiclass tasks with `OneVsRestClassifier` and `OneVsOneClassifier`.
- **[Isotonic Regression](/docs/apis/isotonic)**: fit non-parametric monotonic 1D curves via Pool-Adjacent-Violators (`IsotonicRegression`).
- **[Dummy Baselines](/docs/apis/dummy)**: sanity-check classifiers and regressors with `DummyClassifier` and `DummyRegressor`.
- **[Covariance](/docs/apis/covariance)**: estimate empirical, shrunk, robust, or sparse inverse covariance.
- **[Feature Selection](/docs/apis/feature_selection)**: select columns with model importance, recursive elimination, or univariate scores.
- **[Feature Extraction](/docs/apis/feature_extraction)**: turn raw text into sparse count and TF-IDF features.
- **[Imputation](/docs/apis/impute)**: estimate correlated numeric values missing from feature matrices.
- **[Linear](/docs/apis/linear)**: use classical, robust, Bayesian, quantile, and generalized linear models.
- **[Kernel Methods](/docs/apis/kernel)**: fit kernel ridge regression or density estimates, or approximate a kernel with random Fourier features and Nyström landmarks.
- **[Gaussian Processes](/docs/apis/gaussian_process)**: estimate a continuous target with uncertainty or predict class probabilities on small datasets.
- **[Cross Decomposition](/docs/apis/cross_decomposition)**: model paired blocks with PLS Regression and CCA.
- **[Random Projection](/docs/apis/random_projection)**: reduce dimensions with Gaussian or sparse Johnson-Lindenstrauss maps.
- **[Compose](/docs/apis/compose)**: wrap regression targets in invertible preprocessing transformations.
- **[Metrics](/docs/apis/metrics)**: evaluate classification, regression, clustering, curves, and distance functions.
- **[Manifold](/docs/apis/manifold)**: build lower-dimensional embeddings for visualization and neighborhood analysis.
- **[Neighbors](/docs/apis/neighbors)**: run k-nearest neighbors and fast nearest-neighbor search structures.
- **[SVM](/docs/apis/svm)**: train support vector models for classification and regression.
- **[Tree](/docs/apis/tree)**: use interpretable decision tree and extra tree models.
- **[Bayes](/docs/apis/bayes)**: apply naive Bayes models to binary or categorical features.
- **[Neural Network](/docs/apis/neural_network)**: train tabular `MLPClassifier`, `MLPRegressor`, and `BernoulliRBM` models in pure TypeScript.
- **[Semi-Supervised](/docs/apis/semi_supervised)**: spread labels through partially labeled datasets.
- **[Multi-Output](/docs/apis/multioutput)**: predict related label or regression targets with estimator chains.
- **[Datasets](/docs/apis/datasets)**: generate seeded synthetic datasets (`makeBlobs`, `makeMoons`, `makeCircles`, `makeClassification`, `makeRegression`).
- **[Sparse Data (`CSRMatrix`)](/docs/apis/data)**: store and slice high-dimensional sparse feature matrices efficiently.
- **[Utils](/docs/apis/utils)**: use preprocessing, sampling, model selection, statistics, and async workflow helpers.
- **[Matrix](/docs/apis/matrix)**: create and reshape matrices, compute products, statistics and decompositions, and solve linear systems. Use it for new linear algebra code.
- **[Algebra](/docs/apis/algebra)**: keep using the original lightweight matrix helpers such as transpose, determinants, and inverse.
- **[KMath](/docs/apis/KMath)**: compute lightweight descriptive statistics.

## Detailed module guide

### How to choose a module

1. Start from the task type: classification, regression, clustering, anomaly detection, embedding, or workflow support.
2. Open the matching module page and compare one simple baseline against one stronger alternative.
3. Read the algorithm-specific guidance to balance model quality with browser latency, Node.js throughput, and implementation complexity.

### Recommended learning path

1. If you are new to the library, start with [Linear](/docs/apis/linear), [Tree](/docs/apis/tree), or [Clusters](/docs/apis/clusters).
2. Move to [Ensemble](/docs/apis/ensemble) and [SVM](/docs/apis/svm) when simple baselines are not expressive enough.
3. Use [Metrics](/docs/apis/metrics), [Decomposition](/docs/apis/decomposition), [Manifold](/docs/apis/manifold), and [Utils](/docs/apis/utils) to improve evaluation, preprocessing, visualization, and application integration.

### sklearn-compatible naming aliases

Canonical sklearn spellings are available alongside the legacy names so existing JavaScript code remains compatible:

| Canonical export | Legacy export | Namespace |
| --- | --- | --- |
| `DBSCAN` | `DBScan` | `Clusters` |
| `HDBSCAN` | `HDBScan` | `Clusters` |
| `KNeighborsClassifier` | `KNearestNeighbors` | `Neighbors` |
| `LDA` | `LinearDiscriminantAnalysis` | `DiscriminantAnalysis` |
| `QDA` | `QuadraticDiscriminantAnalysis` | `DiscriminantAnalysis` |
| `LLE` | `LocallyLinearEmbedding` | `Manifold` |

Both names reference the same constructor; aliases do not duplicate estimator coverage or change serialized model names.
