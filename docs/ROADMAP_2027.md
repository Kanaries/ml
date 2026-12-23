# @kanaries/ml: Codebase Evaluation & 2027 Roadmap

_Evaluated 2026-12-23 against `origin/master` @ `e5aeb42` (npm 1.2.0). Follows
[ML_ROADMAP_NEXT.md](./ML_ROADMAP_NEXT.md), whose Phases 0–3 have shipped, and replaces the
"Phase 4" list in [TODO.md](../TODO.md)._

## 1. Summary

Breadth is no longer the constraint: 165 registered estimators, 78.8% / 73.9% sklearn
estimator / transformer coverage, and a shared contract, pipelines and JSON persistence.
What holds the library back is **trust in the most-used estimators**. Several popular models
have missing methods, silently ignored inputs or a solver that does not converge, while
long-tail estimators match sklearn to 1e-8 or better.

Order of work: **land stranded work → fix the core (2.0) → tighten CI → speed → JS-native features.**
Stop adding estimators to raise the coverage number.

## 2. What is solid

- 221 suites / 2,563 tests pass in about 12 s. Zero runtime dependencies.
- In a randomized comparison with sklearn 1.9.0 (12 generated datasets), Ridge, Lasso, ElasticNet,
  GaussianNB, PCA and SVR agreed to between 1e-6 and 1e-16. SVC, KNN and LDA labels, and DBSCAN and
  Ward clusters, were identical. On 8 larger datasets,
  regression trees matched exactly and classification trees differed on 1 of 480 predictions.
- `HistGradientBoosting` (typed arrays) runs at about 3x sklearn's single-thread time.
- Subpath imports work: `KMeans` alone bundles to 15.6 kB gzip, against 127 kB for the root entry.

## 3. Findings

### 3.1 Wrong or misleading results

| # | Finding | Evidence |
|---|---|---|
| F1 | `LogisticRegression` is fixed-step gradient descent (rate 0.1, 1000 steps) with no convergence check or warning. | On unscaled age/income data: 48% training accuracy, probabilities of exactly 0 or 1; sklearn gets 89%. On milder data, probabilities are off by up to 0.11 at `C=1`. Default is unregularized; sklearn's is `C=1`. |
| F2 | Constructors silently ignore unknown parameters. `setParams` rejects them. | `KMeans({ nClusters: 3 })` gives 2 clusters; `DBSCAN({ min_samples: 9 })` uses 5; `IsolationForest({ nEstimators: 7 })` uses 100. |
| F3 | `sampleWeight` is in the base signature but mostly ignored. | 2 of 31 non-meta classifiers declare it. `LogisticRegression.fit(X, y, w)` returns the same model with or without `w`. |
| F4 | Input validation varies by estimator. | Decision tree, random forest, gradient boosting, SVC and PCA accept `NaN` or the wrong number of columns and return a value. `LinearRegression` reports `NaN` as "X is singular". |
| F5 | `IsolationForest.predict` returns 1 = outlier, 0 = inlier. The other three detectors return -1 / 1. | `1` means opposite things within one library. |
| F6 | `LinearSVC` (Pegasos) stops short of the optimum. | Hinge objective 0.4%–14% above optimal on 8 datasets. `LinearSVR` is within 1.5%. |

### 3.2 Gaps in the most-used models

| # | Finding | Impact |
|---|---|---|
| F7 | No `predictProba` on 9 classifiers: RandomForest, DecisionTree, Bagging, KNN, RadiusNeighbors, and Multinomial/Bernoulli/Complement/Categorical NB. | No ROC-AUC for a random forest; soft voting and `CalibratedClassifierCV` throw. |
| F8 | `KMeans` has only `fitPredict`: no `fit`, no `predict`. | A saved KMeans model cannot label new points. `MiniBatchKMeans` can. |
| F9 | `LinearRegression` throws on collinear features. | sklearn returns the minimum-norm solution. |
| F10 | `utils.asyncMode` sends `fn.toString()` to a worker, so the function cannot use anything outside itself, including this library. | The README and MLP docs recommend it for training; `asyncMode(X => new KMeans(...).fitPredict(X))` fails with "is not defined". |
| F11 | Mixed parameter naming: 113 estimators use camelCase, 11 mix styles, 3 use snake_case. | Makes F2 easy to hit. |

### 3.3 Speed (single thread, Apple silicon, one run each)

| Workload | JS | sklearn | Cause |
|---|---:|---:|---|
| KNN predict, 1k queries / 10k rows | 1,842 ms | 16 ms | Full scan and sort per query; the existing KDTree is not used |
| LogisticRegression, 10k × 20 | 393 ms | 4 ms | Fixed 1000 passes |
| RandomForest, 5k × 20, 20 trees | 1,294 ms | 114 ms | Re-sorts every feature at every node, `Map` counters |
| DecisionTree, 10k × 20 | 790 ms | 102 ms | Same |
| GaussianMixture, 5k, k=4 | 184 ms | 19 ms | Nested arrays |
| HistGradientBoosting, 10k, 20 rounds | 178 ms | 58 ms | Already typed arrays |

### 3.4 Engineering

- **Stranded local work.** The main checkout is 46 commits behind. Its one unpushed commit
  (`619fa7f`) makes repeated KD-tree queries about 400x faster (78 → 0.19 ms for 16), BayesianRidge 12x (against its own parent, before pull request 160) and
  dense DBSCAN 18x; it has one conflict, in `bayesianRidge.ts`. The `src/matrix/` module (20 files,
  about 2,700 lines with tests) is uncommitted and predates the current subpath build.
- **Loose parity tests.** Some `*.compare.test.ts` files accept accuracy ≥ 0.5 (trees) or squared error
  < 10,000 (tree regressors). This is how F1 and F6 stay green.
- **Strict TypeScript is off**, yet only 38 errors appear with it on, 20 of them in `tree/`.
- **CI gaps.** `test:package` and `test:examples` exist but do not run. No lint, bundle budget,
  benchmark or changelog; one Node version. Minified class names leak into errors
  ("N must be fitted").

## 4. Roadmap

Sizes are relative scope: S = one focused PR, M = a few PRs, L = a multi-PR project.

### R0: Land stranded work (S)

- [x] Port `619fa7f`; resolve `bayesianRidge.ts`. The QR posterior from pull request 160 stays for stability; reducing the
      design once makes the 512 x 96 fit about 2x faster than before.
- [x] Port `src/matrix/` to the subpath build as `@kanaries/ml/matrix`. State how it relates to `Algebra`,
      so there are not two public linear-algebra APIs with no guidance.
- [x] Sync `TODO.md`.
- [ ] Remove merged branches.

**Done when** local and remote match and nothing exists only on one machine.

### R1: Trustworthy core, released as 2.0 (L)

Breaking changes are batched into one release.

- [ ] **LogisticRegression**: L-BFGS or Newton, `tol`, `C = 1` default, convergence warning (F1). _M_
- [ ] **Reject unknown parameters** in every constructor, with a "did you mean" hint (F2). _S_
- [ ] **One naming rule**: camelCase, with snake_case aliases everywhere (F11). _M_
- [ ] **Shared `validateX` / `checkIsFitted`** in all estimators; explicit names in errors (F4). _M_
- [ ] **`predictProba`** on the 9 classifiers (F7). _M_
- [ ] **`sampleWeight`** for trees, forests, linear models and NB; throw where unsupported (F3). _M_
- [ ] **KMeans** `fit` / `predict`, and one fitted-attribute convention for clusterers (F8). _S_
- [ ] **IsolationForest** returns -1 / 1 (F5); **LinearRegression** uses minimum-norm least squares (F9). _S_
- [ ] **LinearSVC / LinearSVR**: dual coordinate descent (F6). _M_
- [ ] **Differential test harness**: random datasets against sklearn, with a written tolerance per estimator,
      replacing the loose comparison tests. Build this first; it verifies the items above. _M_

**Done when** the 20 most-used estimators pass the harness; bad input always throws a named error; a
2.0 migration note covers each breaking change; 1.x saved models load or fail with a clear message.

### R2: Engineering guardrails (S–M, alongside R1)

- [ ] Turn on `strict`.
- [ ] Run `test:package` and `test:examples` in CI; add current Node LTS versions and lint.
- [ ] Bundle budget per subpath.
- [ ] Benchmark script with a stored baseline, covering the table in §3.3.
- [ ] `CHANGELOG.md`, and a GitHub release per npm version.

**Done when** a size, type or packaging regression fails CI.

### R3: Speed (L)

Algorithmic fixes first, then memory layout. Each item reports before/after numbers.

- [ ] KNN family uses KDTree/BallTree plus partial selection. Builds on R0. _S_
- [ ] Trees: sort once per fit, typed-array counters, flat node storage. Speeds up every forest and boosting model. _L_
- [ ] Accept a flat `Float64Array` matrix as input beside `number[][]`; move distance, GMM and linear-solver loops to it. _L_
- [ ] Decide on WASM only after this, from the benchmark.

**Done when** KNN and trees are within 3–5x of single-thread sklearn on the §3.3 workloads, with unchanged predictions.

### R4: What sklearn cannot offer (L)

- [ ] **Worker training that works**: a worker entry that loads the library, sends params and data, and returns a
      fitted model via `toJSON`, with progress and cancel. Replaces `asyncMode` (F10). _M_
- [ ] **XGBoost introspection**, [issue 143](https://github.com/Kanaries/ml/issues/143) P0: tree dump, eval sets, early
      stopping, staged prediction, and the `gamma` scale check. Then missing values and TreeSHAP. _L_
- [ ] **Import sklearn models**: Python exporter to our JSON format, starting with linear models, trees, forests,
      scalers and pipelines. _L_
- [ ] **`partialFit`** for SGD, MiniBatchKMeans and NB. _M_

**Done when** a model trained in Python runs in the browser with matching predictions, and a browser demo trains
without blocking the page and can be cancelled.

### Until R4 ships: correct the docs (S, do now)

- [ ] Say in the `asyncMode`, README and MLP docs that the wrapped function must be self-contained.
- [ ] Tell `LogisticRegression` users to scale features.

## 5. Not planned

- **The remaining 25 estimators / 23 transformers.** Mostly `*CV` variants and rarely used models. Add on request.
- **WebGPU and deep learning.** Out of scope, as already stated in the README.
- **Text-to-speech** ([issue 144](https://github.com/Kanaries/ml/issues/144)). Needs model weights and an inference
  runtime; use a separate repository.

## 6. Decisions needed

1. Accept a breaking 2.0 for R1? Recommended: yes; it fixes defaults and names once.
2. Is `Matrix` a supported public API? Recommended: yes, as a subpath, with `Algebra` deprecated in 2.0.
3. After R3, worker training or XGBoost first? Recommended: worker training; the docs already promise it.

## 7. How this was measured

Tests, build and probes ran on a clean export of `origin/master`. Speed is one run per workload, so treat the ratios
as orders of magnitude. The accuracy comparison used 12 random datasets, plus 8 larger ones for logistic regression,
linear SVM and trees. Not covered: every estimator individually, real browsers, the documentation site, and search
or download numbers.
