"""Random datasets fitted by scikit-learn, for src/__test__/differential.test.ts.

Every case holds the training data, the parameters given to both libraries and
what scikit-learn returned. The tolerances live in the test, one per estimator.

To keep the fixture reproducible on every platform:
  - inputs are rounded, so they have the same bits everywhere;
  - iterative solvers run far past the tolerance the test asks for;
  - tree cases are kept only when the fit does not depend on how ties between
    equally good splits are broken;
  - randomized estimators are recorded as an average score, not per sample.
"""
import gzip
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    BaggingClassifier, GradientBoostingRegressor, IsolationForest,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (
    ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge, RidgeClassifier,
)
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.naive_bayes import (
    BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB,
)
from sklearn.neighbors import (
    KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsClassifier,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.simplefilter('error', ConvergenceWarning)

SEEDS = range(6)
N_TEST = 25
cases = []


def rounded(values, digits=3):
    return np.round(np.asarray(values, dtype=float), digits) + 0.0


def regression(seed, collinear=False):
    rng = np.random.RandomState(seed)
    n, d = int(rng.randint(30, 80)), int(rng.randint(2, 7))
    scale = rng.choice([0.3, 1.0, 5.0], d)
    shift = rng.choice([0.0, 2.0, -10.0], d)
    X = rounded(rng.randn(n + N_TEST, d) * scale + shift)
    if collinear:
        X = np.hstack([X, X[:, :1] + 2 * X[:, 1:2], X[:, :1]])
    coef = rng.randn(d) * 3 / scale
    y = rounded(X[:, :d] @ coef + rng.randn(n + N_TEST) + 4)
    return X[:n], y[:n], X[n:], y[n:]


def classification(seed, n_classes=2, spread=1.2):
    rng = np.random.RandomState(100 + seed)
    n, d = int(rng.randint(45, 90)), int(rng.randint(2, 6))
    # labels are neither 0..k-1 nor in order of appearance
    labels = np.array([3, 1, 7, 4])[:n_classes]
    centers = rng.uniform(-2, 2, (n_classes, d))
    which = np.concatenate([np.arange(n_classes), rng.randint(0, n_classes, n + N_TEST - n_classes)])
    scale = rng.choice([0.5, 1.0, 4.0], d)
    X = rounded((centers[which] + rng.randn(n + N_TEST, d) * spread) * scale + rng.choice([0.0, 3.0], d))
    y = labels[which]
    return X[:n], y[:n], X[n:], y[n:]


def counts(seed, n_classes, high=6):
    rng = np.random.RandomState(200 + seed)
    n, d = int(rng.randint(40, 80)), int(rng.randint(3, 8))
    labels = np.array([5, 2, 9])[:n_classes]
    which = np.concatenate([np.arange(n_classes), rng.randint(0, n_classes, n + N_TEST - n_classes)])
    upper = rng.randint(2, high + 1, (n_classes, d))
    X = np.floor(rng.random_sample((n + N_TEST, d)) * upper[which])
    X[:, 0] += 1
    return X[:n], labels[which][:n], X[n:], labels[which][n:]


def weights(seed, n):
    # zero weights included: such a sample must act as if it were absent
    return np.random.RandomState(300 + seed).randint(0, 5, n).astype(float)


def listed(values):
    return np.asarray(values).tolist()


def add(estimator, params, data, expected, sample_weight=None):
    X, y, X_test = data[:3]
    case = {
        'estimator': estimator,
        'params': params,
        'X': listed(X),
        'y': None if y is None else listed(y),
        'XTest': listed(X_test),
        'expected': expected,
    }
    if sample_weight is not None:
        case['sampleWeight'] = listed(sample_weight)
    if len(data) > 3 and 'score' in expected:
        case['yTest'] = listed(data[3])
    cases.append(case)


def outputs(model, X_test, methods):
    return {name: listed(getattr(model, name)(X_test)) for name in methods}


def both_weightings(seed, n):
    return (None, weights(seed, n))


def linear_models():
    for seed in SEEDS:
        data = regression(seed)
        X, y, X_test, _ = data
        alpha = [0.01, 0.1, 1.0, 10.0, 0.5, 100.0][seed]
        for w in both_weightings(seed, len(X)):
            for name, params, model in [
                ('LinearRegression', {}, LinearRegression()),
                ('RidgeRegression', {'alpha': alpha}, Ridge(alpha=alpha, solver='svd')),
                ('LassoRegression', {'alpha': alpha / 5}, Lasso(alpha=alpha / 5, tol=1e-12, max_iter=1000000)),
                ('ElasticNet', {'alpha': alpha / 5, 'l1_ratio': 0.4},
                 ElasticNet(alpha=alpha / 5, l1_ratio=0.4, tol=1e-12, max_iter=1000000)),
            ]:
                model.fit(X, y, sample_weight=w)
                add(name, params, data, {'coef': listed(model.coef_), **outputs(model, X_test, ['predict'])}, w)
        no_intercept = Ridge(alpha=alpha, fit_intercept=False, solver='svd').fit(X, y)
        add('RidgeRegression', {'alpha': alpha, 'fit_intercept': False}, data,
            {'coef': listed(no_intercept.coef_), **outputs(no_intercept, X_test, ['predict'])})

        # duplicated and dependent columns, and fewer rows than columns: the
        # minimum-norm solution
        for data in (regression(seed, collinear=True), tuple(part[:3] for part in regression(seed + 50, collinear=True))):
            model = LinearRegression().fit(data[0], data[1])
            add('LinearRegression', {}, data, {'coef': listed(model.coef_), **outputs(model, data[2], ['predict'])})

        C = [1.0, 0.1, 10.0, 1.0, 0.5, 100.0][seed]
        for n_classes in (2, 3):
            data = classification(seed, n_classes)
            X, y, X_test, _ = data
            for w in both_weightings(seed, len(X)):
                model = LogisticRegression(C=C, solver='newton-cholesky', tol=1e-12, max_iter=1000).fit(X, y, sample_weight=w)
                add('LogisticRegression', {'C': C}, data, {
                    'coef': listed(model.coef_[0] if n_classes == 2 else model.coef_),
                    **outputs(model, X_test, ['predict', 'predict_proba']),
                }, w)
                model = RidgeClassifier(alpha=C, solver='svd').fit(X, y, sample_weight=w)
                add('RidgeClassifier', {'alpha': C}, data, outputs(model, X_test, ['predict']), w)


def linear_svms():
    for seed in SEEDS:
        C = [1.0, 0.1, 0.5, 1.0, 0.2, 2.0][seed]
        for n_classes in (2, 3):
            data = classification(seed, n_classes)
            X, y, X_test, _ = data
            for loss in ('squared_hinge', 'hinge'):
                for w in both_weightings(seed, len(X)):
                    model = LinearSVC(C=C, loss=loss, tol=1e-9, max_iter=20000000, random_state=0).fit(X, y, sample_weight=w)
                    add('LinearSVC', {'C': C, 'loss': loss}, data, {
                        'coef': listed(model.coef_[0] if n_classes == 2 else model.coef_),
                        **outputs(model, X_test, ['predict', 'decision_function']),
                    }, w)
        data = regression(seed)
        X, y, X_test, _ = data
        for loss, epsilon in (('epsilon_insensitive', 0.0), ('epsilon_insensitive', 0.5), ('squared_epsilon_insensitive', 0.3)):
            for w in both_weightings(seed, len(X)):
                model = LinearSVR(C=C, epsilon=epsilon, loss=loss, tol=1e-9, max_iter=20000000, random_state=0)
                model.fit(X, y, sample_weight=w)
                add('LinearSVR', {'C': C, 'epsilon': epsilon, 'loss': loss}, data,
                    {'coef': listed(model.coef_), **outputs(model, X_test, ['predict'])}, w)


def kernel_svms():
    for seed in SEEDS:
        kernel = ['rbf', 'linear', 'poly', 'rbf', 'rbf', 'linear'][seed]
        params = {'kernel': kernel, 'C': [1.0, 0.5, 1.0, 10.0, 0.3, 1.0][seed]}
        for n_classes in (2, 3):
            data = classification(seed, n_classes)
            model = SVC(**params, tol=1e-10, break_ties=False).fit(data[0], data[1])
            expected = outputs(model, data[2], ['predict'])
            if n_classes == 2:
                expected.update(outputs(model, data[2], ['decision_function']))
            add('SVC', params, data, expected)
        data = regression(seed)
        if kernel != 'poly':
            model = SVR(**params, epsilon=0.2, tol=1e-10).fit(data[0], data[1])
            add('SVR', {**params, 'epsilon': 0.2}, data, outputs(model, data[2], ['predict']))


def neighbors():
    for seed in SEEDS:
        k = [1, 3, 5, 7, 4, 9][seed]
        params = {'n_neighbors': k, 'weights': ['uniform', 'distance'][seed % 2]}
        for n_classes in (2, 3):
            data = classification(seed, n_classes)
            model = KNeighborsClassifier(**params).fit(data[0], data[1])
            add('KNearestNeighbors', params, data, outputs(model, data[2], ['predict', 'predict_proba']))
            radius = {'radius': 25.0, 'weights': params['weights']}
            model = RadiusNeighborsClassifier(**radius).fit(data[0], data[1])
            add('RadiusNeighborsClassifier', radius, data, outputs(model, data[2], ['predict', 'predict_proba']))
        data = regression(seed)
        model = KNeighborsRegressor(**params).fit(data[0], data[1])
        add('KNeighborsRegressor', params, data, outputs(model, data[2], ['predict']))


def naive_bayes():
    for seed in SEEDS:
        for n_classes in (2, 3):
            data = classification(seed, n_classes)
            for w in both_weightings(seed, len(data[0])):
                model = GaussianNB().fit(data[0], data[1], sample_weight=w)
                add('GaussianNB', {}, data, outputs(model, data[2], ['predict', 'predict_proba']), w)
            alpha = [1.0, 0.5, 0.1, 2.0, 1.0, 0.01][seed]
            data = counts(seed, n_classes)
            wide = np.full(data[0].shape[1], 8)
            for w in both_weightings(seed, len(data[0])):
                for name, params, model in [
                    ('MultinomialNB', {'alpha': alpha}, MultinomialNB(alpha=alpha)),
                    ('ComplementNB', {'alpha': alpha, 'norm': seed % 2 == 1}, ComplementNB(alpha=alpha, norm=seed % 2 == 1)),
                    ('BernoulliNB', {'alpha': alpha, 'binarize': 1.5}, BernoulliNB(alpha=alpha, binarize=1.5)),
                    ('CategoricalNB', {'alpha': alpha, 'min_categories': 8}, CategoricalNB(alpha=alpha, min_categories=wide)),
                ]:
                    model.fit(data[0], data[1], sample_weight=w)
                    add(name, params, data, outputs(model, data[2], ['predict', 'predict_proba']), w)


def tie_free(make, X, y, X_test, w, methods):
    """The model's outputs, or None if they depend on the feature order."""
    results = []
    for state in range(12):
        model = make(state).fit(X, y, sample_weight=w)
        results.append(outputs(model, X_test, methods))
    first = results[0]
    same = all(np.allclose(other[name], first[name], rtol=0, atol=1e-9) for other in results for name in methods)
    # Two different splits can score the same on paper while scikit-learn always
    # rounds one of them higher. Tiny random weight changes reveal such ties.
    noise = np.random.default_rng(0)
    for state in range(8):
        weights = (np.ones(len(X)) if w is None else np.asarray(w)) * (1 + 1e-9 * noise.uniform(-1, 1, len(X)))
        other = outputs(make(state).fit(X, y, sample_weight=weights), X_test, methods)
        same = same and all(np.allclose(other[name], first[name], rtol=0, atol=1e-6) for name in methods)
    return first if same else None


def off_thresholds(data):
    """Move the test points off the data grid: scikit-learn stores X as float32, so a point on a threshold can go either way."""
    X, y, X_test, *rest = data
    return (X, y, np.round(X_test + 0.0002, 4), *rest)


def trees():
    dropped = 0
    for seed in range(18):
        params = {
            'max_depth': [2, 3, 4, None][seed % 4],
            'min_samples_split': [2, 5, 10][seed % 3],
        }
        for n_classes in (2, 3):
            data = off_thresholds(classification(seed, n_classes, spread=2.0))
            for criterion in ('gini', 'entropy'):
                for w in both_weightings(seed, len(data[0])):
                    expected = tie_free(
                        lambda state: DecisionTreeClassifier(**params, criterion=criterion, random_state=state),
                        *data[:3], w, ['predict', 'predict_proba'])
                    if expected is None:
                        dropped += 1
                        continue
                    add('DecisionTreeClassifier', {**params, 'criterion': criterion}, data, expected, w)
        data = off_thresholds(regression(seed))
        for w in both_weightings(seed, len(data[0])):
            expected = tie_free(lambda state: DecisionTreeRegressor(**params, random_state=state), *data[:3], w, ['predict'])
            if expected is None:
                dropped += 1
                continue
            add('DecisionTreeRegressor', params, data, expected, w)
            boost = {'n_estimators': 10, 'max_depth': 2, 'learning_rate': 0.2}
            if w is None:
                expected = tie_free(lambda state: GradientBoostingRegressor(**boost, random_state=state), *data[:3], None, ['predict'])
                if expected is not None:
                    add('GradientBoostingRegressor', boost, data, expected)
    print(f'trees: {dropped} cases with tied splits dropped')


def average_score(make, data, score, w=None):
    X, y, X_test, y_test = data
    return float(np.mean([score(y_test, make(state).fit(X, y, sample_weight=w).predict(X_test)) for state in range(10)]))


def forests():
    for seed in SEEDS:
        for n_classes in (2, 3):
            data = classification(seed, n_classes, spread=1.0)
            for w in both_weightings(seed, len(data[0])):
                make = lambda state: RandomForestClassifier(n_estimators=50, random_state=state)
                add('RandomForestClassifier', {'n_estimators': 50}, data, {'score': average_score(make, data, accuracy_score, w)}, w)
            make = lambda state: BaggingClassifier(n_estimators=30, random_state=state)
            add('BaggingClassifier', {'n_estimators': 30}, data, {'score': average_score(make, data, accuracy_score)})
        data = regression(seed)
        for w in both_weightings(seed, len(data[0])):
            make = lambda state: RandomForestRegressor(n_estimators=50, random_state=state)
            add('RandomForestRegressor', {'n_estimators': 50}, data, {'score': average_score(make, data, r2_score, w)}, w)


def unsupervised():
    for seed in SEEDS:
        rng = np.random.RandomState(400 + seed)
        k, d = int(rng.randint(2, 6)), int(rng.randint(2, 5))
        centers = rng.uniform(-10, 10, (k, d))
        X = rounded(centers[rng.randint(0, k, 125)] + rng.randn(125, d))
        data = (X[:100], None, X[100:])
        for w in both_weightings(seed, 100):
            model = KMeans(n_clusters=k, n_init=50, tol=0, max_iter=1000, random_state=0).fit(data[0], sample_weight=w)
            add('KMeans', {'n_clusters': k}, data, {'inertia': float(model.inertia_)}, w)
        for name, params, model in [
            ('StandardScaler', {}, StandardScaler()),
            ('MinMaxScaler', {}, MinMaxScaler()),
            ('PCA', {'n_components': 2}, PCA(n_components=2, svd_solver='full')),
        ]:
            add(name, params, data, outputs(model.fit(data[0]), data[2], ['transform']))

        # ten of the 100 training points are far away
        X = X.copy()
        X[:10] = rounded(rng.uniform(25, 40, (10, d)) * rng.choice([-1, 1], (10, d)))
        for contamination in ('auto', 0.1):
            aucs = [
                roc_auc_score(np.arange(100) >= 10, IsolationForest(contamination=contamination, random_state=state).fit(X[:100]).decision_function(X[:100]))
                for state in range(10)
            ]
            add('IsolationForest', {'contamination': contamination}, (X[:100], None, X[100:]),
                {'auc': float(np.mean(aucs)), 'outliers': 10})


linear_models()
linear_svms()
kernel_svms()
neighbors()
naive_bayes()
trees()
forests()
unsupervised()

out = Path(__file__).resolve().parent.parent / 'test_data' / 'differential.json.gz'
with open(out, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as f:
    f.write(json.dumps(cases).encode())
print(f'{len(cases)} cases, {out.stat().st_size // 1024} KiB')
