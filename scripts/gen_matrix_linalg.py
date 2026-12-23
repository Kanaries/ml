"""NumPy reference fixtures for dense decompositions and solvers (no random inputs)."""
import json
from pathlib import Path
import numpy as np


def case(name, values):
    a = np.array(values, dtype=float)
    m, n = a.shape
    b = np.array([[i + 1, (i * 3) % 7 - 2] for i in range(m)], dtype=float)
    rcond = np.finfo(float).eps * max(m, n)
    x, residuals, rank, singular = np.linalg.lstsq(a, b, rcond=rcond)
    q, r = np.linalg.qr(a, mode='reduced')
    out = dict(name=name, A=a.tolist(), B=b.tolist(), solution=x.tolist(),
               residuals=residuals.tolist(), rank=int(rank), singularValues=singular.tolist(),
               pinv=np.linalg.pinv(a, rcond=rcond).tolist(), Q=q.tolist(), R=r.tolist())
    if m == n:
        sign, logdet = np.linalg.slogdet(a)
        out.update(det=float(np.linalg.det(a)), sign=float(sign),
                   logAbsDet=float(logdet) if sign else None)
        if rank == n:
            out.update(solve=np.linalg.solve(a, b).tolist(), inv=np.linalg.inv(a).tolist())
    return out


cases = [
    case('pivoted_square', [[0, 2, 1], [1, -2, -3], [3, -1, 2]]),
    case('tall', [[1, 1], [1, 2], [1, 3], [1, 4]]),
    case('wide', [[1, 0, 2, -1], [0, 1, 1, 2]]),
    case('rank_deficient', [[1, 2, 3], [2, 4, 6], [0, 0, 0]]),
    case('zero', [[0, 0], [0, 0], [0, 0]]),
    case('one_row', [[1, 2, -3]]),
    case('one_column', [[2], [-1], [4]]),
    case('scalar', [[-2]]),
    case('ill_conditioned', [[1, 1], [1, 1 + 1e-8], [1, 1 - 1e-8]]),
]
for scale in [1e-150, 1e150]:
    cases.append(case(f'scale_{scale}', (np.array([[1., 2], [3, -1], [2, 4]]) * scale).tolist()))

symmetric = []
for name, a in [
    ('indefinite', [[1, 0], [0, -1]]),
    ('repeated', [[2, 0, 0], [0, 2, 0], [0, 0, 0]]),
    ('positive_definite', [[4, 1, 2], [1, 3, 0], [2, 0, 5]]),
    ('small', [[4e-200, 1e-200], [1e-200, 3e-200]]),
    ('large', [[4e200, 1e200], [1e200, 3e200]]),
]:
    values, vectors = np.linalg.eigh(a)
    entry = dict(name=name, A=a, values=values.tolist(), vectors=vectors.tolist())
    if min(values) > 0:
        entry['L'] = np.linalg.cholesky(a).tolist()
    symmetric.append(entry)

target = Path(__file__).resolve().parent.parent / 'test_data' / 'matrix_linalg.json'
target.write_text(json.dumps(dict(cases=cases, symmetric=symmetric), indent=2, allow_nan=False) + '\n')
print(f'Wrote {target.name}')
