import { MatrixValueError } from './errors';
import type { Axis, MatrixInput, VectorInput } from './types';
import { assertFiniteResult, validateMatrix, validateOffset, validateVector } from './validation';

/** Reduction settings. axis=0 reduces rows, axis=1 reduces columns; omission reduces all entries. */
export interface ReductionOptions {
    axis?: Axis;
    /** Nonnegative integer degrees of freedom, strictly smaller than the number of observations. */
    ddof?: number;
}

function validateAxis(axis: Axis | undefined): void {
    if (axis !== undefined && axis !== 0 && axis !== 1) {
        throw new MatrixValueError('axis must be 0, 1, or undefined.');
    }
}

function validateDof(ddof: number, count: number): void {
    if (!Number.isInteger(ddof) || ddof < 0 || ddof >= count) {
        throw new MatrixValueError('ddof must be a nonnegative integer smaller than the observation count.');
    }
}

function degreesOfFreedom(options: ReductionOptions): number {
    if (typeof options !== 'object' || options === null || Array.isArray(options)) {
        throw new MatrixValueError('Reduction options must be an object.');
    }
    return options.ddof === undefined ? 0 : options.ddof;
}

// Neumaier summation preserves small terms when larger terms cancel.
function compensatedSum(values: readonly number[]): number {
    let total = 0;
    let correction = 0;
    for (const value of values) {
        const next = total + value;
        correction += Math.abs(total) >= Math.abs(value) ? total - next + value : value - next + total;
        total = next;
    }
    return total + correction;
}

function maxAbs(values: readonly number[]): number {
    let scale = 0;
    for (const value of values) scale = Math.max(scale, Math.abs(value));
    return scale;
}

function scaledSum(values: readonly number[], divisor = 1): number {
    const direct = compensatedSum(values);
    if (Number.isFinite(direct)) return direct / divisor;
    const scale = maxAbs(values);
    if (scale === 0) return 0;
    return assertFiniteResult((compensatedSum(values.map(value => value / scale)) / divisor) * scale);
}

function reduceMatrix(A: MatrixInput, axis: Axis | undefined, reducer: (values: readonly number[]) => number): number | number[] {
    const [rows, cols] = validateMatrix(A);
    validateAxis(axis);
    if (axis === 1) return A.map(row => reducer(row));
    if (axis === 0) return Array.from({ length: cols }, (_, column) => reducer(A.map(row => row[column])));
    const values: number[] = [];
    for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) values.push(A[row][col]);
    }
    return reducer(values);
}

/** Sum all entries, or return column (axis=0) or row (axis=1) sums. */
export function sum(A: MatrixInput): number;
export function sum(A: MatrixInput, axis: Axis): number[];
export function sum(A: MatrixInput, axis: Axis | undefined): number | number[];
export function sum(A: MatrixInput, axis?: Axis): number | number[] {
    return reduceMatrix(A, axis, values => scaledSum(values));
}

/** Arithmetic mean of all entries, or of each column/row. */
export function mean(A: MatrixInput): number;
export function mean(A: MatrixInput, axis: Axis): number[];
export function mean(A: MatrixInput, axis: Axis | undefined): number | number[];
export function mean(A: MatrixInput, axis?: Axis): number | number[] {
    return reduceMatrix(A, axis, values => scaledSum(values, values.length));
}

/** Minimum over all entries, or over each column/row. */
export function min(A: MatrixInput): number;
export function min(A: MatrixInput, axis: Axis): number[];
export function min(A: MatrixInput, axis: Axis | undefined): number | number[];
export function min(A: MatrixInput, axis?: Axis): number | number[] {
    return reduceMatrix(A, axis, values => values.reduce((best, value) => Math.min(best, value), Infinity));
}

/** Maximum over all entries, or over each column/row. */
export function max(A: MatrixInput): number;
export function max(A: MatrixInput, axis: Axis): number[];
export function max(A: MatrixInput, axis: Axis | undefined): number | number[];
export function max(A: MatrixInput, axis?: Axis): number | number[] {
    return reduceMatrix(A, axis, values => values.reduce((best, value) => Math.max(best, value), -Infinity));
}

// Subtract an observed value before scaling, retaining small differences at a
// large shared offset. Center normalized differences so the mean need not be
// representable in the original coordinates (including subnormal inputs).
function centered(values: readonly number[]): { values: number[]; scale: number } {
    const differences = values.map(value => value - values[0]);
    const differenceScale = maxAbs(differences);
    if (Number.isFinite(differenceScale)) {
        if (differenceScale === 0) return { values: differences, scale: 0 };
        const normalized = differences.map(value => value / differenceScale);
        const average = compensatedSum(normalized) / values.length;
        return { values: normalized.map(value => value - average), scale: differenceScale };
    }
    const scale = maxAbs(values);
    const normalized = values.map(value => value / scale);
    const normalizedAverage = compensatedSum(normalized) / values.length;
    return { values: normalized.map(value => value - normalizedAverage), scale };
}

function sumSquares(values: readonly number[]): number {
    return compensatedSum(values.map(value => value * value));
}

function euclideanNorm(values: readonly number[]): number {
    const scale = maxAbs(values);
    if (scale === 0) return 0;
    return assertFiniteResult(Math.sqrt(sumSquares(values.map(value => value / scale))) * scale);
}

function standardDeviation(values: readonly number[], ddof: number): number {
    validateDof(ddof, values.length);
    const data = centered(values);
    return assertFiniteResult(Math.sqrt(sumSquares(data.values) / (values.length - ddof)) * data.scale);
}

/** Variance, divided by observation count minus ddof (default 0). */
export function variance(A: MatrixInput, options?: { axis?: undefined; ddof?: number }): number;
export function variance(A: MatrixInput, options: { axis: Axis; ddof?: number }): number[];
export function variance(A: MatrixInput, options: ReductionOptions): number | number[];
export function variance(A: MatrixInput, options: ReductionOptions = {}): number | number[] {
    const ddof = degreesOfFreedom(options);
    return reduceMatrix(A, options.axis, values => {
        const deviation = standardDeviation(values, ddof);
        return assertFiniteResult(deviation * deviation);
    });
}

/** Standard deviation with ddof=0 by default; computed without squaring unscaled entries. */
export function std(A: MatrixInput, options?: { axis?: undefined; ddof?: number }): number;
export function std(A: MatrixInput, options: { axis: Axis; ddof?: number }): number[];
export function std(A: MatrixInput, options: ReductionOptions): number | number[];
export function std(A: MatrixInput, options: ReductionOptions = {}): number | number[] {
    const ddof = degreesOfFreedom(options);
    return reduceMatrix(A, options.axis, values => standardDeviation(values, ddof));
}

/** Sum a rectangular matrix's diagonal. Positive offset selects an upper diagonal. */
export function trace(A: MatrixInput, offset = 0): number {
    const [rows, cols] = validateMatrix(A);
    validateOffset(offset);
    const values: number[] = [];
    for (let row = Math.max(-offset, 0), col = Math.max(offset, 0); row < rows && col < cols; row++, col++) {
        values.push(A[row][col]);
    }
    return scaledSum(values);
}

/** Frobenius norm (default), maximum absolute column sum (1), or row sum (Infinity). */
export function norm(A: MatrixInput, ord: 'fro' | 1 | typeof Infinity = 'fro'): number {
    if (ord === 'fro') {
        return reduceMatrix(A, undefined, euclideanNorm) as number;
    }
    validateMatrix(A);
    if (ord !== 1 && ord !== Infinity) throw new MatrixValueError("Matrix norm order must be 'fro', 1, or Infinity.");
    const sums = reduceMatrix(A, ord === 1 ? 0 : 1, values => scaledSum(values.map(Math.abs))) as number[];
    return sums.reduce((best, value) => Math.max(best, value), 0);
}

/** Vector 1-norm, Euclidean norm (2, default), or maximum absolute entry (Infinity). */
export function vectorNorm(v: VectorInput, ord: 1 | 2 | typeof Infinity = 2): number {
    validateVector(v);
    if (ord === 1) return scaledSum(v.map(Math.abs));
    if (ord === Infinity) return maxAbs(v);
    if (ord !== 2) throw new MatrixValueError('Vector norm order must be 1, 2, or Infinity.');
    return euclideanNorm(v);
}

// Multiplying the smallest and largest magnitudes first avoids avoidable
// overflow/underflow in a product of a normalized covariance and two scales.
function scaleProduct(value: number, scaleA: number, scaleB: number): number {
    if (value === 0 || scaleA === 0 || scaleB === 0) return 0;
    const factors = [Math.abs(value), scaleA, scaleB].sort((a, b) => a - b);
    return assertFiniteResult(Math.sign(value) * (factors[0] * factors[2]) * factors[1]);
}

/** Feature covariance: rows are observations, columns are features; ddof defaults to 1. */
export function covariance(A: MatrixInput, ddof = 1): number[][] {
    const [rows, cols] = validateMatrix(A);
    validateDof(ddof, rows);
    const columns = Array.from({ length: cols }, (_, col) => centered(A.map(row => row[col])));
    const result = Array.from({ length: cols }, () => new Array<number>(cols).fill(0));
    for (let i = 0; i < cols; i++) {
        for (let j = i; j < cols; j++) {
            const product = compensatedSum(columns[i].values.map((value, row) => value * columns[j].values[row])) / (rows - ddof);
            result[i][j] = result[j][i] = scaleProduct(product, columns[i].scale, columns[j].scale);
        }
    }
    return result;
}

/** Feature Pearson correlation; requires at least two observations and no constant columns. */
export function corrcoef(A: MatrixInput): number[][] {
    const [rows, cols] = validateMatrix(A);
    validateDof(1, rows);
    const columns = Array.from({ length: cols }, (_, col) => centered(A.map(row => row[col])));
    const lengths = columns.map(column => Math.sqrt(sumSquares(column.values)));
    if (lengths.some(length => length === 0)) throw new MatrixValueError('Correlation is undefined for constant columns.');
    const result = Array.from({ length: cols }, () => new Array<number>(cols).fill(0));
    for (let i = 0; i < cols; i++) {
        result[i][i] = 1;
        for (let j = i + 1; j < cols; j++) {
            const dot = compensatedSum(columns[i].values.map((value, row) => value * columns[j].values[row]));
            const correlation = assertFiniteResult(dot / lengths[i] / lengths[j]);
            result[i][j] = result[j][i] = Math.max(-1, Math.min(1, correlation));
        }
    }
    return result;
}
