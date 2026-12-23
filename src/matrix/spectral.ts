import type { MatrixInput } from './types';
import { MatrixConvergenceError, MatrixShapeError, MatrixValueError } from './errors';
import { assertFiniteResult, validateMatrix } from './validation';

/** Relative convergence tolerance and maximum number of cyclic Jacobi sweeps. */
export interface SVDOptions {
    tol?: number;
    maxSweeps?: number;
}

export interface EighOptions extends SVDOptions {
    /** Allowed asymmetry relative to the largest absolute input entry (default 1e-12). */
    symmetryTolerance?: number;
}

export interface SVDResult {
    /** m × k left singular vectors as columns, k = min(m, n). */
    U: number[][];
    /** k nonnegative singular values in descending order. */
    S: number[];
    /** k × n right singular vectors as rows. */
    Vt: number[][];
}

export interface EighResult {
    /** Eigenvalues in ascending order. */
    values: number[];
    /** Corresponding unit eigenvectors as columns. */
    vectors: number[][];
}

function iterationOptions(options: SVDOptions, dimension: number): { tol: number; maxSweeps: number } {
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
        throw new MatrixValueError('options must be an object');
    }
    const tol = options.tol === undefined ? 4 * Number.EPSILON * dimension : options.tol;
    const maxSweeps = options.maxSweeps === undefined ? 100 : options.maxSweeps;
    if (!Number.isFinite(tol) || tol <= 0) throw new MatrixValueError('tol must be a positive finite number');
    if (!Number.isSafeInteger(maxSweeps) || maxSweeps <= 0) {
        throw new MatrixValueError('maxSweeps must be a positive safe integer');
    }
    return { tol, maxSweeps };
}

function identity(n: number): number[][] {
    return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => Number(i === j)));
}

function transpose(A: MatrixInput): number[][] {
    return Array.from({ length: A[0].length }, (_, j) => A.map((row) => row[j]));
}

// Scale once before summing squares: repeated hypot can round away every
// subnormal component. Keep the direction separate from the rounded norm.
function normalized(v: readonly number[]): { length: number; unit: number[] } {
    let scale = 0;
    for (const value of v) scale = Math.max(scale, Math.abs(value));
    if (scale === 0) return { length: 0, unit: v.map(() => 0) };
    let squares = 0;
    for (const value of v) squares += (value / scale) ** 2;
    const relativeLength = Math.sqrt(squares);
    return {
        length: assertFiniteResult(scale * relativeLength),
        unit: v.map((value) => (value / scale) / relativeLength),
    };
}

function correlation(a: readonly number[], b: readonly number[]): number {
    let sum = 0;
    let correction = 0;
    for (let i = 0; i < a.length; i++) {
        const term = a[i] * b[i] - correction;
        const next = sum + term;
        correction = next - sum - term;
        sum = next;
    }
    return Math.max(-1, Math.min(1, sum));
}

/** Complete a missing left singular vector without changing positive singular values. */
function completeColumn(columns: number[][], dimension: number): number[] {
    let best: number[] = [];
    let bestNorm = -1;
    for (let coordinate = 0; coordinate < dimension; coordinate++) {
        const candidate = new Array<number>(dimension).fill(0);
        candidate[coordinate] = 1;
        // Reorthogonalization is necessary when the chosen coordinate nearly
        // belongs to the span of the vectors already computed.
        for (let pass = 0; pass < 2; pass++) {
            for (const column of columns) {
                let projection = 0;
                for (let i = 0; i < dimension; i++) projection += candidate[i] * column[i];
                for (let i = 0; i < dimension; i++) candidate[i] -= projection * column[i];
            }
        }
        const length = normalized(candidate).length;
        if (length > bestNorm) {
            bestNorm = length;
            best = candidate;
        }
    }
    if (!(bestNorm > 0)) throw new MatrixConvergenceError('svd could not complete an orthonormal null space');
    return best.map((value) => value / bestNorm);
}

/**
 * Reduced SVD A = U diag(S) Vt, using one-sided Jacobi rotations without AᵀA.
 * Inputs are copied. No rank cutoff is applied to the returned singular values.
 * tol defaults to 4 * EPSILON * max(m,n); maxSweeps defaults to 100.
 */
export function svd(A: MatrixInput, options: SVDOptions = {}): SVDResult {
    const [m, n] = validateMatrix(A);
    const { tol, maxSweeps } = iterationOptions(options, Math.max(m, n));
    if (m < n) {
        const result = svd(transpose(A), options);
        return { U: transpose(result.Vt), S: result.S, Vt: transpose(result.U) };
    }
    let inputScale = 0;
    for (const row of A) for (const value of row) inputScale = Math.max(inputScale, Math.abs(value));
    // Upscaling all-small matrices is safe and retains subnormal input detail.
    // Do not downscale: that would erase tiny columns next to very large ones.
    inputScale = inputScale > 0 && inputScale < 1 ? inputScale : 1;
    const initial = transpose(A).map((column) => normalized(column.map((value) => value / inputScale)));
    const columns = initial.map((column) => column.unit);
    // V is stored by columns, so it already has the orientation of the final Vt.
    const V = identity(n);
    const lengths = initial.map((column) => column.length);
    const converged = (): boolean => {
        for (let p = 0; p < n - 1; p++) {
            if (lengths[p] === 0) continue;
            for (let q = p + 1; q < n; q++) {
                if (lengths[q] === 0) continue;
                if (Math.abs(correlation(columns[p], columns[q])) > tol) return false;
            }
        }
        return true;
    };
    for (let sweep = 0; sweep < maxSweeps && !converged(); sweep++) {
        for (let p = 0; p < n - 1; p++) {
            for (let q = p + 1; q < n; q++) {
                const np = lengths[p];
                const nq = lengths[q];
                if (np === 0 || nq === 0) continue;
                const rho = correlation(columns[p], columns[q]);
                if (Math.abs(rho) <= tol) continue;
                const pSmall = np < nq;
                const ratio = pSmall ? np / nq : nq / np;
                const delta = pSmall ? 1 - ratio * ratio : ratio * ratio - 1;
                // eta = tan(theta)/ratio, evaluated directly so that rotating a
                // tiny column beside a huge one does not underflow the update.
                const eta = delta === 0
                    ? Math.sign(rho)
                    : rho / (delta / 2 + Math.sign(delta) * Math.hypot(delta / 2, ratio * rho));
                const t = ratio * eta;
                const c = 1 / Math.hypot(1, t);
                const s = c * t;
                // Columns are kept normalized separately from their magnitudes,
                // so even subnormal singular values have unit-length vectors.
                for (let i = 0; i < m; i++) {
                    const a = columns[p][i];
                    const b = columns[q][i];
                    if (pSmall) {
                        columns[p][i] = a - eta * b;
                        columns[q][i] = b + (t * ratio) * a;
                    } else {
                        columns[p][i] = a - (t * ratio) * b;
                        columns[q][i] = b + eta * a;
                    }
                }
                for (let i = 0; i < n; i++) {
                    const a = V[p][i];
                    const b = V[q][i];
                    V[p][i] = c * a - s * b;
                    V[q][i] = s * a + c * b;
                }
                const left = normalized(columns[p]);
                const right = normalized(columns[q]);
                lengths[p] = assertFiniteResult(np * (c * left.length));
                lengths[q] = assertFiniteResult(nq * (c * right.length));
                columns[p] = left.unit;
                columns[q] = right.unit;
            }
        }
    }
    if (!converged()) throw new MatrixConvergenceError(`svd did not converge within ${maxSweeps} sweeps`);
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => lengths[b] - lengths[a]);
    const leftColumns: number[][] = [];
    for (const j of order) {
        leftColumns.push(lengths[j] === 0
            ? completeColumn(leftColumns, m)
            : columns[j].slice());
    }
    return { U: transpose(leftColumns), S: order.map((j) => assertFiniteResult(lengths[j] * inputScale)), Vt: order.map((j) => V[j]) };
}

/**
 * Real symmetric eigendecomposition A = vectors diag(values) vectorsᵀ.
 * Both triangles are checked; accepted asymmetry is replaced by their average.
 * Uses cyclic Jacobi rotations with locally scaled angles and ascending eigenvalues.
 */
export function eigh(A: MatrixInput, options: EighOptions = {}): EighResult {
    const [n, columns] = validateMatrix(A);
    if (n !== columns) throw new MatrixShapeError('eigh requires a square matrix');
    const { tol, maxSweeps } = iterationOptions(options, n);
    const symmetryTolerance = options.symmetryTolerance === undefined ? 1e-12 : options.symmetryTolerance;
    if (typeof symmetryTolerance !== 'number' || !Number.isFinite(symmetryTolerance) || symmetryTolerance < 0) {
        throw new MatrixValueError('symmetryTolerance must be a nonnegative finite number');
    }
    let scale = 0;
    for (const row of A) for (const value of row) scale = Math.max(scale, Math.abs(value));
    const V = identity(n);
    if (scale === 0) return { values: new Array<number>(n).fill(0), vectors: V };
    const B = A.map((row) => row.slice());
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            if (Math.abs(B[i][j] / scale - B[j][i] / scale) > symmetryTolerance) {
                throw new MatrixValueError('eigh requires a symmetric matrix within symmetryTolerance');
            }
            const sum = B[i][j] + B[j][i];
            const average = Number.isFinite(sum) ? sum / 2 : B[i][j] / 2 + B[j][i] / 2;
            B[i][j] = average;
            B[j][i] = average;
        }
    }
    const converged = (): boolean => {
        for (let i = 0; i < n; i++) {
            for (let j = i + 1; j < n; j++) if (Math.abs(B[i][j]) / scale > tol) return false;
        }
        return true;
    };
    for (let sweep = 0; sweep < maxSweeps && !converged(); sweep++) {
        for (let p = 0; p < n - 1; p++) {
            for (let q = p + 1; q < n; q++) {
                const off = B[p][q];
                if (Math.abs(off) / scale <= tol) continue;
                const localScale = Math.max(Math.abs(B[p][p]), Math.abs(B[q][q]), Math.abs(off));
                const delta = (B[q][q] / localScale - B[p][p] / localScale) / 2;
                const scaledOff = off / localScale;
                const t = delta === 0 ? Math.sign(off) : scaledOff / (delta + Math.sign(delta) * Math.hypot(delta, scaledOff));
                const c = 1 / Math.hypot(1, t);
                const s = c * t;
                B[p][p] = assertFiniteResult(B[p][p] - t * off);
                B[q][q] = assertFiniteResult(B[q][q] + t * off);
                B[p][q] = 0;
                B[q][p] = 0;
                for (let i = 0; i < n; i++) {
                    if (i !== p && i !== q) {
                        const a = B[i][p];
                        const b = B[i][q];
                        B[i][p] = c * a - s * b;
                        B[p][i] = B[i][p];
                        B[i][q] = s * a + c * b;
                        B[q][i] = B[i][q];
                    }
                    const a = V[i][p];
                    const b = V[i][q];
                    V[i][p] = c * a - s * b;
                    V[i][q] = s * a + c * b;
                }
            }
        }
    }
    if (!converged()) throw new MatrixConvergenceError(`eigh did not converge within ${maxSweeps} sweeps`);
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => B[a][a] - B[b][b]);
    return {
        values: order.map((i) => assertFiniteResult(B[i][i])),
        vectors: V.map((row) => order.map((i) => row[i])),
    };
}
