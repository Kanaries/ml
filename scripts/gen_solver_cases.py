"""Real datasets with features on very different scales, where a solver that
stops early gives a visibly worse model. Holds the optimum found by scikit-learn."""
import gzip
import json
import pathlib
import warnings

import numpy as np
from sklearn.datasets import load_diabetes, load_wine
from sklearn.linear_model import QuantileRegressor
from sklearn.svm import LinearSVC, LinearSVR

warnings.filterwarnings("ignore")
OUT = pathlib.Path(__file__).resolve().parent.parent / "test_data" / "solver_cases.json.gz"

wine = load_wine()
diabetes = load_diabetes(scaled=False)
X, y = diabetes.data[:200], diabetes.target[:200]
exact = {"tol": 1e-8, "max_iter": 100_000}


def rounded(values):
    return np.round(np.asarray(values, dtype=float), 8).tolist()


classifier = LinearSVC(C=1, **exact).fit(wine.data, wine.target)
regressor = LinearSVR(loss="squared_epsilon_insensitive", epsilon=0.5, **exact).fit(X, y)

quantiles = []
for quantile in (0.1, 0.5, 0.9):
    for alpha in (0, 0.01, 1):
        model = QuantileRegressor(quantile=quantile, alpha=alpha).fit(X, y)
        error = y - model.predict(X)
        pinball = np.where(error > 0, quantile * error, (quantile - 1) * error).mean()
        quantiles.append({"quantile": quantile, "alpha": alpha, "objective": round(float(pinball + alpha * np.abs(model.coef_).sum()), 8)})

payload = {
    "wine": {"X": wine.data.tolist(), "y": wine.target.tolist()},
    "diabetes": {"X": X.tolist(), "y": y.tolist()},
    "linearSVC": {"coef": rounded(classifier.coef_), "score": round(classifier.score(wine.data, wine.target), 8)},
    "linearSVR": {"coef": rounded(regressor.coef_), "intercept": round(float(np.ravel(regressor.intercept_)[0]), 8)},
    "quantiles": quantiles,
}
with gzip.GzipFile(OUT, "wb", compresslevel=9, mtime=0) as file:
    file.write(json.dumps(payload, separators=(",", ":")).encode())
