import { inverseMatrix } from '../utils/numerics';
import { createRandomGenerator } from '../utils/random';

export interface QuantileProblem {
    /** One row per sample; every sample must have a positive weight. */
    design: number[][];
    target: number[];
    /** Weight of each sample, 1 on average. */
    weights: number[];
    quantile: number;
    /** Penalty on the absolute value of the first coefficients; the last one may be an intercept without a penalty. */
    penalties: number[];
    maxIter: number;
    tol: number;
}

/**
 * A square T for which the columns of `design * T` are orthogonal, by the
 * Gram-Schmidt method. What is left of a column that depends on earlier ones is
 * rounding, and is not scaled up.
 */
function orthogonalize(design: number[][]): { columns: Float64Array[]; T: number[][] } {
    const n = design.length;
    const d = design[0].length;
    const columns = Array.from({ length: d }, (_, j) => Float64Array.from(design, row => row[j]));
    const T = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => Number(i === j)));
    const product = (a: Float64Array, b: Float64Array) => a.reduce((sum, value, i) => sum + value * b[i], 0);
    for (let j = 0; j < d; j++) {
        const size = Math.sqrt(product(columns[j], columns[j]));
        // the second round removes the rounding errors of the first
        for (let round = 0; round < 2; round++) {
            for (let k = 0; k < j; k++) {
                const norm = product(columns[k], columns[k]);
                if (norm < 0.5 * n) continue;
                const share = product(columns[k], columns[j]) / norm;
                for (let i = 0; i < n; i++) columns[j][i] -= share * columns[k][i];
                for (let i = 0; i < d; i++) T[i][j] -= share * T[i][k];
            }
        }
        const left = Math.sqrt(product(columns[j], columns[j]));
        if (left <= 1e-12 * size) {
            columns[j].fill(0);
            continue;
        }
        const scale = Math.sqrt(n) / left;
        for (let i = 0; i < n; i++) columns[j][i] *= scale;
        for (let i = 0; i < d; i++) T[i][j] *= scale;
    }
    return { columns, T };
}

/**
 * Minimizes `sum weights_i pinball(target_i - design_i.w) + sum penalties_j |w_j|`
 * exactly, by the simplex method of Barrodale and Roberts for absolute errors.
 *
 * The loss is a sum of terms with a kink at 0, one per sample and one per
 * penalized coefficient. Some minimum lies where as many terms as there are
 * coefficients are 0. The method goes from one such point to a better one:
 * it releases a term whose multiplier is out of range, and follows the edge past
 * other kinks for as long as the loss goes down. It works in coordinates `v` with
 * `w = T v`, in which the samples are orthogonal, so that nearly dependent
 * features cost no digits.
 */
export function solveQuantile({ design, target, weights, quantile, penalties, maxIter, tol }: QuantileProblem): { w: number[]; nIter: number; converged: boolean } {
    const n = design.length;
    const p = penalties.length;
    const d = design[0].length;
    const total = n + p;
    // terms: the samples, then `0 - w_j`
    const { columns, T } = orthogonalize(design);
    const rows = new Float64Array(total * d);
    for (let j = 0; j < d; j++) {
        for (let i = 0; i < n; i++) rows[i * d + j] = columns[j][i];
        for (let i = 0; i < p; i++) rows[(n + i) * d + j] = T[i][j];
    }
    // slope of each term for a positive and for a negative residual
    const above = Float64Array.from({ length: total }, (_, k) => (k < n ? weights[k] * quantile : penalties[k - n]));
    const below = Float64Array.from({ length: total }, (_, k) => (k < n ? weights[k] * (quantile - 1) : -penalties[k - n]));
    const exactTarget = [...target, ...new Array<number>(p).fill(0)];
    // Ties could make the method go round in circles. Tiny shifts break them, and
    // the point where it ends is optimal for the exact targets too.
    const random = createRandomGenerator(0);
    const shifted = Float64Array.from(exactTarget, value => value + 1e-10 * (random() - 0.5));

    const basis = Array.from({ length: p }, (_, j) => n + j);
    if (d > p) {
        const order = target.map((_, i) => i).sort((a, b) => target[a] - target[b]);
        let rest = quantile * weights.reduce((sum, weight) => sum + weight, 0);
        basis.push(order.find(i => (rest -= weights[i]) <= 0) ?? order[n - 1]);
    }
    const inBasis = new Uint8Array(total);
    basis.forEach(k => { inBasis[k] = 1; });
    const invert = () => inverseMatrix(basis.map(k => Array.from(rows.subarray(k * d, (k + 1) * d))));
    /** The coordinates `v` where the terms of the basis are 0. */
    const pointOf = (values: ArrayLike<number>) => inverse.map(row => row.reduce((sum, value, b) => sum + value * values[basis[b]], 0));
    let inverse = invert();

    const residual = new Float64Array(total);
    const rate = new Float64Array(total);
    const pull = new Float64Array(d);
    let converged = false;
    let nIter = 0;
    for (; nIter < maxIter; nIter++) {
        // updating the inverse is fast, but its rounding errors add up
        if (nIter > 0 && nIter % 50 === 0) inverse = invert();
        const v = pointOf(shifted);
        pull.fill(0);
        for (let k = 0; k < total; k++) {
            if (inBasis[k]) continue;
            let value = shifted[k];
            for (let j = 0, at = k * d; j < d; j++, at++) value -= rows[at] * v[j];
            residual[k] = value;
            const slope = value > 0 ? above[k] : below[k];
            if (slope !== 0) for (let j = 0, at = k * d; j < d; j++, at++) pull[j] += slope * rows[at];
        }

        // steepest edge that goes down
        let leaving = -1;
        let sign = 1;
        let descent = 0;
        let steepest = 0;
        for (let b = 0; b < d; b++) {
            let multiplier = 0;
            let length = 0;
            let size = 0;
            for (let j = 0; j < d; j++) {
                multiplier -= pull[j] * inverse[j][b];
                size += Math.abs(pull[j] * inverse[j][b]);
                length += inverse[j][b] ** 2;
            }
            const excess = Math.max(multiplier - above[basis[b]], below[basis[b]] - multiplier);
            if (excess > tol + 1e-13 * size && excess / Math.sqrt(length) > steepest) {
                steepest = excess / Math.sqrt(length);
                leaving = b;
                sign = multiplier > above[basis[b]] ? 1 : -1;
                descent = excess;
            }
        }
        if (leaving === -1) {
            converged = true;
            break;
        }

        const kinks: { k: number; distance: number }[] = [];
        for (let k = 0; k < total; k++) {
            if (inBasis[k]) continue;
            let change = 0;
            for (let j = 0, at = k * d; j < d; j++, at++) change += rows[at] * inverse[j][leaving];
            rate[k] = sign * change;
            if (above[k] > below[k] && residual[k] * rate[k] < 0 && Math.abs(rate[k]) > 1e-12) kinks.push({ k, distance: -residual[k] / rate[k] });
        }
        kinks.sort((a, b) => a.distance - b.distance);
        const entering = kinks.find(({ k }) => (descent -= (above[k] - below[k]) * Math.abs(rate[k])) <= 0)?.k;
        // the loss is bounded, so only rounding can hide the end of the edge
        if (entering === undefined) break;

        const released = basis[leaving];
        inBasis[released] = 0;
        inBasis[entering] = 1;
        basis[leaving] = entering;
        const pivot = sign * rate[entering];
        const shares = Array.from({ length: d }, (_, b) => {
            let share = 0;
            for (let j = 0; j < d; j++) share += rows[entering * d + j] * inverse[j][b];
            return share;
        });
        for (const row of inverse) {
            const scaled = row[leaving] / pivot;
            for (let b = 0; b < d; b++) row[b] = b === leaving ? scaled : row[b] - shares[b] * scaled;
        }
    }
    inverse = invert();
    const v = pointOf(exactTarget);
    const w = T.map(row => row.reduce((sum, value, j) => sum + value * v[j], 0));
    // a coefficient whose own term is in the basis is exactly 0
    basis.forEach(k => { if (k >= n) w[k - n] = 0; });
    return { w, nIter, converged };
}
