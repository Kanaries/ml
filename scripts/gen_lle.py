import numpy as np
from sklearn.manifold import LocallyLinearEmbedding
import json, os

np.random.seed(0)
X = np.random.randn(40, 5)
lle = LocallyLinearEmbedding(n_neighbors=5, n_components=2, random_state=0)
lle.fit(X)
X_test = np.random.randn(10, 5)
trans = lle.transform(X_test)

# A bent strip: position along it is the only large-scale structure, so the first
# axis must follow the row number. The eigenvalues of M are far below `reg` here.
# The noise removes neighbours at equal distances, where either choice is right.
n = 60
a = 2 * np.pi * ((np.arange(n) + 0.5) / n - 0.5)
strip = np.column_stack([
    10 * np.sin(a),
    20 * ((np.arange(n) * 0.6180339887498949) % 1),
    10 * np.sign(a) * (np.cos(a) - 1),
]) + 0.05 * np.random.randn(n, 3)
strip_test = (strip[:-1:10] + strip[1::10]) / 2
strip_lle = LocallyLinearEmbedding(n_neighbors=12, n_components=2, eigen_solver='dense').fit(strip)
# the sign of an eigenvector is arbitrary: make the largest entry of each axis positive
largest = np.argmax(np.abs(strip_lle.embedding_), axis=0)
signs = np.sign(strip_lle.embedding_[largest, [0, 1]])

os.makedirs('test_data', exist_ok=True)
with open('test_data/lle.json', 'w') as f:
    json.dump({
        'X': X.tolist(),
        'X_test': X_test.tolist(),
        'expected': trans.tolist(),
        'strip': {
            'X': strip.tolist(),
            'X_test': strip_test.tolist(),
            'embedding': (strip_lle.embedding_ * signs).tolist(),
            'expected': (strip_lle.transform(strip_test) * signs).tolist()
        }
    }, f)
