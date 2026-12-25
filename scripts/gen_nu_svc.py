from sklearn.datasets import make_circles
from sklearn.svm import NuSVC
import json, os

X, y = make_circles(n_samples=160, noise=0.1, factor=0.4, random_state=0)
trainX, trainY = X[:120], y[:120]
testX, testY = X[120:], y[120:]

cases = {}
for nu in (0.3, 0.6):
    clf = NuSVC(nu=nu, kernel='rbf', gamma='scale')
    clf.fit(trainX, trainY)
    cases['nu_%s' % str(nu).replace('.', '_')] = {
        'nu': nu,
        'expected': clf.predict(testX).tolist(),
        'decision': clf.decision_function(testX).tolist(),
        'nSupport': clf.n_support_.tolist()
    }

# nu around its largest feasible value, 2 * min(n+, n-) / n. There every sample of
# the smaller class is at its upper bound and scikit-learn refuses the solution,
# unless rounding leaves the last sample just below the bound.
def limit_case(name, X, y, nu, kernel):
    case = {'name': name, 'X': X, 'y': y, 'nu': nu, 'kernel': kernel}
    try:
        clf = NuSVC(nu=nu, kernel=kernel, gamma=0.5, tol=1e-8).fit(X, y)
        case['decision'] = clf.decision_function(X).tolist()
    except ValueError as error:
        case['error'] = str(error)
    return case


limits = []
for n_neg, n_pos in [(1, 1), (2, 2), (3, 3), (5, 5), (1, 2), (1, 3), (2, 3), (2, 4), (3, 7), (4, 6), (6, 2), (7, 3)]:
    line = [[float(i), 0.0] for i in range(n_neg)] + [[n_neg + 1.0 + i, 0.5 * i] for i in range(n_pos)]
    labels = [0] * n_neg + [1] * n_pos
    limit = 2 * min(n_neg, n_pos) / (n_neg + n_pos)
    for kernel in ('linear', 'rbf'):
        for share in (1, 0.9, 0.5):
            limits.append(limit_case(f'{n_neg}+{n_pos} {kernel} {share}', line, labels, limit * share, kernel))
limits.append(limit_case('issue', [[0, 0], [1, 0], [3, 0], [4, 0]], [0, 0, 1, 1], 1, 'linear'))
limits.append(limit_case('equal rows', [[1, 1]] * 4, [0, 0, 1, 1], 0.5, 'linear'))
limits.append(limit_case('crossed', [[0, 0], [1, 1], [1, 0], [0, 1]], [0, 0, 1, 1], 0.5, 'linear'))

os.makedirs('test_data', exist_ok=True)
with open('test_data/nu_svc.json', 'w') as f:
    json.dump({
        'trainX': trainX.tolist(),
        'trainY': trainY.tolist(),
        'testX': testX.tolist(),
        'cases': cases,
        'limits': limits
    }, f)
