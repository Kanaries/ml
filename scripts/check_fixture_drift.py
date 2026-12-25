"""Compare regenerated fixtures in test_data/ against the committed baseline.

Byte-identical reproduction is impossible across platforms: np.random.randn
goes through libm log/sqrt, and glibc (linux) vs Apple libm (macOS) differ in
the last ULP, so even the raw X matrices differ in low bits between the
machine that committed a fixture and the CI runner. This checker therefore
compares NUMERICALLY:

  - integers (labels, counts, indices) must match exactly
  - floats default to rel_tol=1e-6 / abs_tol=1e-9
  - structure (keys, lengths, types) must match exactly
  - every tracked fixture must still be generated; newly generated fixtures
    must be committed

Real drift — a sklearn behavior change or an edited gen script without a
committed fixture — still fails loudly; cross-platform float noise does not.

Usage: python scripts/check_fixture_drift.py   (after `yarn gen-data`)
"""
import gzip
import json
import math
import re
import subprocess
import sys
from pathlib import Path

RTOL = 1e-6
ATOL = 1e-9
MAX_REPORTED = 20

# Small numerical differences in t-SNE optimization affect even its
# rotation-invariant scores. The pinned Linux run differs from the committed
# S-curve reference by 0.0029 and 0.0037 points, respectively.
FIELD_ATOL = {
    'test_data/phase3_e2e.json.gz.manifold.expected.tsne.distanceCorrelation': 0.005,
    'test_data/phase3_e2e.json.gz.manifold.expected.tsne.trustworthiness': 0.005,
}

# Average score of a randomized scikit-learn model over ten seeds: a tie between
# two splits that rounds differently on another CPU changes a few predictions.
RANDOMIZED_SCORE = re.compile(r'test_data/differential\.json\.gz.*\.expected\.(score|auc)$')
RANDOMIZED_SCORE_ATOL = 0.02

# Chaotic estimator outputs: sklearn's per-arch wheels are not bit-reproducible
# (FMA contraction differs between linux x86-64 and macOS arm64 builds), and
# AdaBoost's weighted resampling / ExtraTree's random thresholds amplify those
# low-bit differences into visibly different trees EVEN ON bit-identical
# inputs. For these fields we check aggregate similarity (relative RMSE)
# instead of per-entry tolerance: a sklearn behavior change still fails, tree
# reshuffling noise does not. The inputs (trainX/trainY) stay strictly checked.
CHAOTIC_FIELDS = {
    'test_data/ada_boost_regressor.json': {'expected'},
    'test_data/extra_tree_regressor.json': {'expected'},
}
CHAOTIC_REL_RMSE = 0.5

repo = Path(__file__).resolve().parent.parent


FIXTURE_SUFFIXES = ('.json', '.json.gz')


def committed_fixtures():
    out = subprocess.run(
        ['git', 'ls-tree', '-r', '--name-only', 'HEAD', '--', 'test_data'],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [name for name in out if name.endswith(FIXTURE_SUFFIXES)]


def parse_fixture(path, data):
    if path.endswith('.gz'):
        data = gzip.decompress(data)
    return json.loads(data)


def committed_content(path):
    out = subprocess.run(
        ['git', 'show', f'HEAD:{path}'],
        cwd=repo, capture_output=True, check=True,
    ).stdout
    return parse_fixture(path, out)


def compare(a, b, path, errors):
    if len(errors) > MAX_REPORTED:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(a.keys()) != sorted(b.keys()):
            errors.append(f'{path}: keys {sorted(a.keys())} != {sorted(b.keys())}')
            return
        for k in a:
            compare(a[k], b[k], f'{path}.{k}', errors)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errors.append(f'{path}: length {len(a)} != {len(b)}')
            return
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{path}[{i}]', errors)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            errors.append(f'{path}: {a} != {b}')
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                errors.append(f'{path}: {a} != {b} (integer mismatch)')
            return
        atol = RANDOMIZED_SCORE_ATOL if RANDOMIZED_SCORE.search(path) else FIELD_ATOL.get(path, ATOL)
        if not math.isclose(a, b, rel_tol=RTOL, abs_tol=atol):
            errors.append(f'{path}: {a} !~ {b} (beyond rtol={RTOL}, atol={atol})')
        return
    if a != b:
        errors.append(f'{path}: {a!r} != {b!r}')


def compare_chaotic(a, b, path, errors):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        errors.append(f'{path}: structure changed on a chaotic field')
        return
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    rel = math.sqrt(num / den) if den > 0 else math.sqrt(num)
    if rel > CHAOTIC_REL_RMSE:
        errors.append(f'{path}: relative RMSE {rel:.3f} > {CHAOTIC_REL_RMSE} (chaotic-field budget)')


def main():
    failed = []
    tracked = committed_fixtures()
    for rel in tracked:
        f = repo / rel
        if not f.exists():
            failed.append((rel, [f'{rel}: committed fixture was not regenerated']))
            continue
        baseline = committed_content(rel)
        try:
            regenerated = parse_fixture(rel, f.read_bytes())
        except (OSError, EOFError, ValueError) as error:
            failed.append((rel, [f'{rel}: invalid fixture: {error}']))
            continue
        errors = []
        chaotic = CHAOTIC_FIELDS.get(rel, set())
        if chaotic and isinstance(baseline, dict) and isinstance(regenerated, dict):
            for field in sorted(chaotic):
                compare_chaotic(baseline.get(field), regenerated.get(field), f'{rel}.{field}', errors)
            baseline = {k: v for k, v in baseline.items() if k not in chaotic}
            regenerated = {k: v for k, v in regenerated.items() if k not in chaotic}
        compare(baseline, regenerated, rel, errors)
        if errors:
            failed.append((rel, errors))

    # generated fixtures that are not committed at all
    tracked_set = set(tracked)
    for f in sorted((repo / 'test_data').rglob('*')):
        if not f.is_file() or not f.name.endswith(FIXTURE_SUFFIXES):
            continue
        rel = f.relative_to(repo).as_posix()
        if rel not in tracked_set:
            failed.append((rel, [f'{rel}: generated but not committed (git add it)']))

    if failed:
        print(f'FIXTURE DRIFT in {len(failed)} file(s):')
        for rel, errors in failed:
            print(f'\n  {rel}:')
            for e in errors[:MAX_REPORTED]:
                print(f'    {e}')
            if len(errors) > MAX_REPORTED:
                print(f'    ... and more')
        sys.exit(1)
    print(f'OK: {len(tracked)} fixtures match the committed baseline within tolerance.')


if __name__ == '__main__':
    main()
