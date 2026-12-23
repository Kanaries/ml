import type { MatrixInput } from './types';
import { MatrixShapeError, MatrixValueError } from './errors';
import { assertFiniteResult, validateFinite, validateMatrix } from './validation';

export interface LUResult {
    L: number[][];
    U: number[][];
    /** Row indices satisfying A[permutation, :] = L @ U. */
    permutation: number[];
    /** Parity of the row permutation. */
    sign: 1 | -1;
}

export interface QROptions {
    /** Reduced (the default): k=min(m,n) columns of Q; complete: m columns. */
    mode?: 'reduced' | 'complete';
}

export interface QRResult {
    Q: number[][];
    R: number[][];
}

export interface CholeskyOptions {
    /** Maximum asymmetry relative to max(abs(A)); defaults to 1e-12. */
    symmetryTolerance?: number;
}

function zeros(rows: number, columns: number): number[][] {
    return Array.from({ length: rows }, () => Array(columns).fill(0));
}

/** Partial row-pivoted LU. Rectangular and singular matrices are supported. */
export function lu(A: MatrixInput): LUResult {
    const [m, n] = validateMatrix(A);
    const k = Math.min(m, n);
    const packed = A.map(row => [...row]);
    const permutation = Array.from({ length: m }, (_, i) => i);
    let sign: 1 | -1 = 1;
    for (let j = 0; j < k; j++) {
        let pivot = j;
        for (let i = j + 1; i < m; i++) {
            if (Math.abs(packed[i][j]) > Math.abs(packed[pivot][j])) pivot = i;
        }
        if (pivot !== j) {
            [packed[j], packed[pivot]] = [packed[pivot], packed[j]];
            [permutation[j], permutation[pivot]] = [permutation[pivot], permutation[j]];
            sign = sign === 1 ? -1 : 1;
        }
        // A zero pivot means the remaining column is zero; no division is needed.
        if (packed[j][j] === 0) continue;
        for (let i = j + 1; i < m; i++) {
            packed[i][j] /= packed[j][j];
            for (let column = j + 1; column < n; column++) {
                packed[i][column] = assertFiniteResult(
                    packed[i][column] - packed[i][j] * packed[j][column],
                );
            }
        }
    }
    const L = zeros(m, k);
    const U = zeros(k, n);
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < k; j++) L[i][j] = i === j ? 1 : i > j ? packed[i][j] : 0;
    }
    for (let i = 0; i < k; i++) {
        for (let j = i; j < n; j++) U[i][j] = packed[i][j];
    }
    return { L, U, permutation, sign };
}

/** Householder QR with orthonormal columns of Q; A = Q @ R. */
export function qr(A: MatrixInput, options: QROptions = {}): QRResult {
    const [m, n] = validateMatrix(A);
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
        throw new MatrixValueError('options must be an object');
    }
    const mode = options.mode === undefined ? 'reduced' : options.mode;
    if (mode !== 'reduced' && mode !== 'complete') throw new MatrixValueError('mode must be reduced or complete');
    const k = Math.min(m, n);
    const R = A.map(row => [...row]);
    const reflectors: { start: number; vector: number[] }[] = [];
    for (let j = 0; j < k; j++) {
        let scale = 0;
        for (let i = j; i < m; i++) scale = Math.max(scale, Math.abs(R[i][j]));
        if (scale === 0) continue;
        const vector = Array.from({ length: m - j }, (_, i) => R[i + j][j] / scale);
        let length = 0;
        for (const value of vector) length = Math.hypot(length, value);
        const sign = vector[0] < 0 ? -1 : 1;
        vector[0] += sign * length;
        let vectorLength = 0;
        for (const value of vector) vectorLength = Math.hypot(vectorLength, value);
        for (let i = 0; i < vector.length; i++) vector[i] /= vectorLength;
        // Scale each trailing column separately: a large unrelated column must
        // not erase a small pivot, and reflector dot products must not overflow.
        for (let column = j + 1; column < n; column++) {
            let columnScale = 0;
            for (let i = j; i < m; i++) columnScale = Math.max(columnScale, Math.abs(R[i][column]));
            if (columnScale === 0) continue;
            let dot = 0;
            for (let i = j; i < m; i++) dot += vector[i - j] * (R[i][column] / columnScale);
            for (let i = j; i < m; i++) {
                R[i][column] = assertFiniteResult(
                    (R[i][column] / columnScale - 2 * vector[i - j] * dot) * columnScale,
                );
            }
        }
        R[j][j] = assertFiniteResult(-sign * scale * length);
        for (let i = j + 1; i < m; i++) R[i][j] = 0;
        reflectors.push({ start: j, vector });
    }
    const columnsQ = mode === 'complete' ? m : k;
    const Q = zeros(m, columnsQ);
    for (let i = 0; i < columnsQ; i++) Q[i][i] = 1;
    // Apply reflectors in reverse to the required columns of the identity.
    for (let r = reflectors.length - 1; r >= 0; r--) {
        const { start, vector } = reflectors[r];
        for (let column = 0; column < columnsQ; column++) {
            let dot = 0;
            for (let i = start; i < m; i++) dot += vector[i - start] * Q[i][column];
            for (let i = start; i < m; i++) {
                Q[i][column] = assertFiniteResult(Q[i][column] - 2 * vector[i - start] * dot);
            }
        }
    }
    return { Q, R: R.slice(0, columnsQ) };
}

/** Lower Cholesky factor L with A = L @ L.T, for symmetric positive definite A. */
export function cholesky(A: MatrixInput, options: CholeskyOptions = {}): number[][] {
    const [m, n] = validateMatrix(A);
    if (m !== n) throw new MatrixShapeError('Cholesky requires a square matrix');
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
        throw new MatrixValueError('options must be an object');
    }
    const tolerance = options.symmetryTolerance === undefined ? 1e-12 : options.symmetryTolerance;
    validateFinite(tolerance, 'symmetryTolerance');
    if (tolerance < 0) throw new MatrixValueError('symmetryTolerance must be non-negative');
    let scale = 0;
    for (const row of A) for (const value of row) scale = Math.max(scale, Math.abs(value));
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < i; j++) {
            if (scale !== 0 && Math.abs(A[i][j] / scale - A[j][i] / scale) > tolerance) {
                throw new MatrixValueError('Cholesky requires a symmetric matrix');
            }
        }
    }
    const diagonal = A.map((row, i) => {
        if (row[i] <= 0) throw new MatrixValueError('Cholesky requires a positive definite matrix');
        return Math.sqrt(row[i]);
    });
    // Diagonal equilibration keeps pivots dimensionless while preserving both
    // very small and very large diagonal entries in the same matrix.
    const L = zeros(n, n);
    for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) {
            let value = 1;
            if (i !== j) {
                const a = A[i][j];
                const b = A[j][i];
                const average = (a >= 0) === (b >= 0) ? a + (b - a) / 2 : a / 2 + b / 2;
                value = average / Math.max(diagonal[i], diagonal[j]) / Math.min(diagonal[i], diagonal[j]);
                assertFiniteResult(value);
            }
            for (let k = 0; k < j; k++) value -= L[i][k] * L[j][k];
            if (i === j) {
                if (value <= 0) throw new MatrixValueError('Cholesky requires a positive definite matrix');
                L[i][j] = assertFiniteResult(Math.sqrt(value));
            } else {
                L[i][j] = assertFiniteResult(value / L[j][j]);
            }
        }
    }
    for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) L[i][j] = assertFiniteResult(L[i][j] * diagonal[i]);
    }
    return L;
}
