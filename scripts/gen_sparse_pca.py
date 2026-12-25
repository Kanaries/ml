import numpy as np
from sklearn.decomposition import SparsePCA
import json, os

np.random.seed(0)
X = np.random.randn(50, 10)
spca = SparsePCA(n_components=5, alpha=0, random_state=0)
spca.fit(X)
X_test = np.random.randn(10, 10)
trans = spca.transform(X_test)

# One sparse component with an obvious support. alpha is scaled differently from
# the JavaScript implementation, so only the direction of the component compares.
def leading_component(data):
    return SparsePCA(n_components=1, alpha=0.1, random_state=0, tol=1e-12, max_iter=5000).fit(data).components_[0].tolist()


pair = np.zeros((4, 5))
pair[:, 3:] = [[-2, -2], [2, 2], [-2, -2], [2, 2]]
opposite = pair * [1, 1, 1, 1, -1]
planted = np.outer(np.tile([-1.0, 1.0, 3.0, -3.0], 5), [0, 2, 0, 0, -1, 0, 2])
sparse_cases = {
    name: {'X': data.tolist(), 'component': leading_component(data)}
    for name, data in [('pair', pair), ('opposite', opposite), ('planted', planted)]
}

os.makedirs('test_data', exist_ok=True)
with open('test_data/sparse_pca.json', 'w') as f:
    json.dump({
        'X': X.tolist(),
        'X_test': X_test.tolist(),
        'expected': trans.tolist(),
        'sparse': sparse_cases
    }, f)
