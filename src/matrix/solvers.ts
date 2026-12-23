import type { MatrixInput, VectorInput } from './types';
import { MatrixShapeError, MatrixSingularError, MatrixValueError } from './errors';
import { validateMatrix, validateVector, assertFiniteResult } from './validation';
import { lu } from './factorizations';
import { svd, SVDOptions } from './spectral';

export interface SolveOptions {
    /** Relative cutoff for row-equilibrated LU pivots. Default: EPS * n. */
    rcond?: number;
}

export interface LeastSquaresOptions extends SVDOptions {
    /** Relative singular-value cutoff. Default: EPS * max(rows, columns). */
    rcond?: number;
}

export interface LeastSquaresResult<T = number[] | number[][]> {
    solution: T;
    /** One squared residual per RHS only for overdetermined full-column-rank input; otherwise []. */
    residuals: number[];
    rank: number;
    singularValues: number[];
}

function cutoff(options: SolveOptions, defaultValue: number): number {
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
        throw new MatrixValueError('options must be an object');
    }
    const value = options.rcond === undefined ? defaultValue : options.rcond;
    if (!Number.isFinite(value) || value < 0) throw new MatrixValueError('rcond must be finite and nonnegative');
    return value;
}

function rightHandSide(b: VectorInput | MatrixInput, rows: number): { B: number[][]; vector: boolean } {
    if (Array.isArray(b) && Array.isArray(b[0])) {
        if (validateMatrix(b as MatrixInput, 'b')[0] !== rows) throw new MatrixShapeError('b must have one row per row of A');
        return { B: (b as MatrixInput).map(row => [...row]), vector: false };
    }
    if (validateVector(b as VectorInput, 'b') !== rows) throw new MatrixShapeError('b must have one entry per row of A');
    return { B: (b as VectorInput).map(value => [value]), vector: true };
}

function sum(values: readonly number[]): number {
    let total = 0, correction = 0;
    for (const value of values) {
        const next = assertFiniteResult(total + value);
        correction += Math.abs(total) >= Math.abs(value) ? (total - next) + value : (value - next) + total;
        total = next;
    }
    return assertFiniteResult(total + correction);
}

/** Binary exponent arithmetic avoids intermediate overflow/underflow in a*b/c. */
function parts(value: number): [number, number] {
    const exponent = Math.min(1023, Math.floor(Math.log2(Math.abs(value))));
    return [value / 2 ** exponent, exponent];
}

function fromParts(mantissa: number, exponent: number): number {
    if (mantissa === 0) return 0;
    while (Math.abs(mantissa) >= 2) { mantissa /= 2; exponent++; }
    while (Math.abs(mantissa) < 1) { mantissa *= 2; exponent--; }
    if (exponent < -1075) return 0;
    if (exponent === -1075) return (mantissa / 2) * Number.MIN_VALUE;
    return assertFiniteResult(mantissa * 2 ** exponent);
}

function multiplyDivide(a: number, b: number, c: number, extra = 1): number {
    if (a === 0 || b === 0 || extra === 0) return 0;
    const [am, ae] = parts(a), [bm, be] = parts(b), [cm, ce] = parts(c);
    const [em, ee] = parts(extra);
    return fromParts(am * bm * em / cm, ae + be + ee - ce);
}

/** Row scaling preserves mixed magnitudes such as diag(1e200, 1e-200). */
function equilibrate(A: MatrixInput): { normalized: number[][]; scales: number[] } {
    const [rows, cols] = validateMatrix(A);
    if (rows !== cols) throw new MatrixShapeError('operation requires a square matrix');
    const scales = A.map(row => row.reduce((largest, value) => Math.max(largest, Math.abs(value)), 0));
    const normalized = A.map((row, i) => row.map(value => scales[i] === 0 ? 0 : value / scales[i]));
    // A row can span more than the floating-point exponent range. Preserve
    // its small nonzero coefficients instead of silently making it singular.
    if (A.some((row, i) => row.some((value, j) => value !== 0 && Math.abs(normalized[i][j]) < 2 ** -1022))) {
        return { normalized: A.map(row => [...row]), scales: new Array(rows).fill(1) };
    }
    return { normalized, scales };
}

export function solve(A: MatrixInput, b: VectorInput, options?: SolveOptions): number[];
export function solve(A: MatrixInput, b: MatrixInput, options?: SolveOptions): number[][];
export function solve(A: MatrixInput, b: VectorInput | MatrixInput, options?: SolveOptions): number[] | number[][];
/** Solve a square system with one or many right-hand sides, using one pivoted LU factorization. */
export function solve(A: MatrixInput, b: VectorInput | MatrixInput, options: SolveOptions = {}): number[] | number[][] {
    const { normalized, scales } = equilibrate(A);
    const n = A.length;
    const { B, vector } = rightHandSide(b, n);
    const rcond = cutoff(options, Number.EPSILON * n);
    if (scales.some(value => value === 0)) throw new MatrixSingularError();
    const { L, U, permutation } = lu(normalized);
    const maxPivot = U.reduce((largest, row, i) => Math.max(largest, Math.abs(row[i])), 0);
    if (maxPivot === 0 || U.some((row, i) => row[i] === 0 || (rcond > 0 && Math.abs(row[i]) / maxPivot <= rcond))) {
        throw new MatrixSingularError();
    }
    const nrhs = B[0].length;
    const X = Array.from({ length: n }, () => new Array<number>(nrhs).fill(0));
    function substitute(rhs: number[]): number[] {
        const y = new Array<number>(n);
        for (let i = 0; i < n; i++) {
            y[i] = assertFiniteResult(rhs[i] - sum(L[i].slice(0, i).map((value, j) => assertFiniteResult(value * y[j]))));
        }
        const x = new Array<number>(n);
        for (let i = n - 1; i >= 0; i--) {
            const residual = assertFiniteResult(y[i] - sum(U[i].slice(i + 1).map((value, j) => assertFiniteResult(value * x[i + 1 + j]))));
            x[i] = assertFiniteResult(residual / U[i][i]);
        }
        return x;
    }
    for (let column = 0; column < nrhs; column++) {
        let solution: number[];
        try {
            solution = substitute(permutation.map(row => assertFiniteResult(B[row][column] / scales[row])));
        } catch (error) {
            if (!(error instanceof MatrixValueError)) throw error;
            // Normalize an overflowing RHS in exponent form, even if its scale
            // itself is unrepresentable (e.g. b / 1e-308). Restore only final x.
            const ratios = permutation.map(row => {
                if (B[row][column] === 0) return [0, 0];
                const [bm, be] = parts(B[row][column]), [sm, se] = parts(scales[row]);
                return [bm / sm, be - se];
            });
            const exponent = Math.max(...ratios.filter(([m]) => m !== 0).map(([, e]) => e), 0);
            solution = substitute(ratios.map(([m, e]) => fromParts(m, e - exponent))).map(value => {
                if (value === 0) return 0;
                const [m, e] = parts(value);
                return fromParts(m, e + exponent);
            });
        }
        for (let i = 0; i < n; i++) X[i][column] = solution[i];
    }
    return vector ? X.map(row => row[0]) : X;
}

/** Inverse via one LU factorization and an identity right-hand side. */
export function inv(A: MatrixInput, options: SolveOptions = {}): number[][] {
    const [n, m] = validateMatrix(A);
    if (n !== m) throw new MatrixShapeError('inv requires a square matrix');
    return solve(A, Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? 1 : 0)), options);
}

function decomposeForRank(A: MatrixInput, options: LeastSquaresOptions) {
    const [rows, columns] = validateMatrix(A);
    const rcond = cutoff(options, Number.EPSILON * Math.max(rows, columns));
    const decomposition = svd(A, options);
    const retained = decomposition.S.map(value => value > 0 && (rcond === 0 || value / decomposition.S[0] > rcond));
    return { ...decomposition, retained, rank: retained.filter(Boolean).length };
}

/** Moore-Penrose inverse, using the same singular-value cutoff as lstsq. */
export function pinv(A: MatrixInput, options: LeastSquaresOptions = {}): number[][] {
    const { U, S, Vt, retained } = decomposeForRank(A, options);
    return Array.from({ length: A[0].length }, (_, i) => Array.from({ length: A.length }, (_, j) =>
        sum(S.map((value, k) => retained[k] ? multiplyDivide(Vt[k][i], U[j][k], value) : 0)),
    ));
}

export function lstsq(A: MatrixInput, b: VectorInput, options?: LeastSquaresOptions): LeastSquaresResult<number[]>;
export function lstsq(A: MatrixInput, b: MatrixInput, options?: LeastSquaresOptions): LeastSquaresResult<number[][]>;
export function lstsq(A: MatrixInput, b: VectorInput | MatrixInput, options?: LeastSquaresOptions): LeastSquaresResult;
/** Minimum-norm least-squares solution, including wide and rank-deficient systems. */
export function lstsq(A: MatrixInput, b: VectorInput | MatrixInput, options: LeastSquaresOptions = {}): LeastSquaresResult {
    const [rows, columns] = validateMatrix(A);
    const { B, vector } = rightHandSide(b, rows);
    const { U, S, Vt, retained, rank } = decomposeForRank(A, options);
    const nrhs = B[0].length;
    const X = Array.from({ length: columns }, () => new Array<number>(nrhs).fill(0));
    for (let column = 0; column < nrhs; column++) {
        const projections = S.map((s, k): [number, number] => {
            if (!retained[k]) return [0, 0];
            const terms = U.map((row, i): [number, number] => {
                if (row[k] === 0 || B[i][column] === 0) return [0, 0];
                const [um, ue] = parts(row[k]), [bm, be] = parts(B[i][column]);
                return [um * bm, ue + be];
            }).filter(([m]) => m !== 0);
            if (terms.length === 0) return [0, 0];
            const exponent = terms.reduce((largest, [, e]) => Math.max(largest, e), -Infinity);
            return [sum(terms.map(([m, e]) => fromParts(m, e - exponent))), exponent];
        });
        for (let i = 0; i < columns; i++) X[i][column] = sum(projections.map(([value, exponent], k) => {
            if (!retained[k] || value === 0 || Vt[k][i] === 0) return 0;
            const [pm, pe] = parts(value), [vm, ve] = parts(Vt[k][i]), [sm, se] = parts(S[k]);
            return fromParts(pm * vm / sm, pe + ve - se + exponent);
        }));
    }
    const residuals: number[] = [];
    if (rows > columns && rank === columns) {
        for (let column = 0; column < nrhs; column++) {
            let residualNorm = 0;
            for (let i = 0; i < rows; i++) {
                const predicted = sum(A[i].map((value, j) => assertFiniteResult(value * X[j][column])));
                residualNorm = Math.hypot(residualNorm, assertFiniteResult(B[i][column] - predicted));
            }
            residuals.push(assertFiniteResult(residualNorm * residualNorm));
        }
    }
    return { solution: vector ? X.map(row => row[0]) : X, residuals, rank, singularValues: S };
}

export function matrixRank(A: MatrixInput, options: LeastSquaresOptions = {}): number {
    return decomposeForRank(A, options).rank;
}

/** Spectral condition number; a computed zero minimum singular value returns Infinity. */
export function cond(A: MatrixInput, options: SVDOptions = {}): number {
    const { S } = svd(A, options);
    return S[S.length - 1] === 0 ? Infinity : S[0] / S[S.length - 1];
}

function determinantFactors(A: MatrixInput): { factors: number[]; sign: number } {
    const { normalized, scales } = equilibrate(A);
    const { U, sign } = lu(normalized);
    return { factors: [...scales, ...U.map((row, i) => row[i])], sign };
}

/** Determinant via pivoted LU; use slogdet when the result would overflow. */
export function det(A: MatrixInput): number {
    const { factors, sign } = determinantFactors(A);
    if (factors.some(value => value === 0)) return 0;
    let mantissa = sign, exponent = 0;
    for (const value of factors) {
        const [m, e] = parts(value);
        mantissa *= m;
        exponent += e;
        while (Math.abs(mantissa) >= 2) { mantissa /= 2; exponent++; }
    }
    return fromParts(mantissa, exponent);
}

export interface SlogdetResult {
    sign: number;
    /** -Infinity exactly when sign is zero (singular input). */
    logAbsDet: number;
}

/** Sign and natural log of absolute determinant; singular input returns {sign:0, logAbsDet:-Infinity}. */
export function slogdet(A: MatrixInput): SlogdetResult {
    const { factors, sign: permutationSign } = determinantFactors(A);
    if (factors.some(value => value === 0)) return { sign: 0, logAbsDet: -Infinity };
    return {
        sign: factors.reduce((sign, value) => sign * Math.sign(value), permutationSign),
        logAbsDet: sum(factors.map(value => Math.log(Math.abs(value)))),
    };
}
