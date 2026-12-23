"""Generate deterministic NumPy reference values for the public dense matrix API."""
import json
from pathlib import Path
import numpy as np


def make_case(rows, columns):
    # Integer arithmetic fixes the inputs independently of RNG/platform versions.
    a = np.array([[(i * 7 + j * 3 + i * j) % 19 - 9 for j in range(columns)]
                  for i in range(rows)], dtype=float)
    b = np.array([[(i * 5 - j * 2 + 11) % 13 - 6 for j in range(rows)]
                  for i in range(columns)], dtype=float)
    v = np.arange(1, columns + 1, dtype=float)
    return {
        'A': a.tolist(), 'B': b.tolist(), 'v': v.tolist(),
        'matmul': (a @ b).tolist(), 'matvec': (a @ v).tolist(),
        'sum': float(a.sum()), 'mean': float(a.mean()),
        'sum0': a.sum(axis=0).tolist(), 'mean1': a.mean(axis=1).tolist(),
        'variance0': a.var(axis=0, ddof=1).tolist(),
        'std1': a.std(axis=1).tolist(),
        'norm': float(np.linalg.norm(a, 'fro')),
        'covariance': np.atleast_2d(np.cov(a, rowvar=False)).tolist(),
        'corrcoef': np.atleast_2d(np.corrcoef(a, rowvar=False)).tolist(),
    }


target = Path(__file__).resolve().parent.parent / 'test_data' / 'matrix_basics.json'
target.write_text(json.dumps([make_case(4, 3), make_case(3, 5), make_case(8, 2)], indent=2, allow_nan=False) + '\n')
print(f'Wrote {target.name}')
