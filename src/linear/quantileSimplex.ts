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
 * Minimizes `sum weights_i pinball(target_i - design_i.w) + sum penalties_j |w_j|`
 * exactly, by the simplex method of Barrodale and Roberts for absolute errors.
 *
 * The loss is a sum of terms with a kink at 0, one per sample and one per
 * penalized coefficient. Some minimum lies where as many terms as there are
 * coefficients are 0. The method goes from one such point to a better one:
 * it releases a term whose multiplier is out of range, and follows the edge past
 * other kinks for as long as the loss goes down.
 */
export function solveQuantile({ design, target, weights, quantile, penalties, maxIter, tol }: QuantileProblem): { w: number[]; nIter: number; converged: boolean } {
    const n = design.length;
    const p = penalties.length;
    const d = design[0].length;
    const total = n + p;
    // terms: the samples, then `0 - w_j`
    const rows = new Float64Array(total * d);
    for (let i = 0; i < n; i++) rows.set(design[i], i * d);
    for (let j = 0; j < p; j++) rows[(n + j) * d + j] = 1;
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
        const w = pointOf(shifted);
        pull.fill(0);
        for (let k = 0; k < total; k++) {
            if (inBasis[k]) continue;
            let value = shifted[k];
            for (let j = 0, at = k * d; j < d; j++, at++) value -= rows[at] * w[j];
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
    const w = pointOf(exactTarget);
    // a coefficient whose own term is in the basis is exactly 0
    basis.forEach(k => { if (k >= n) w[k - n] = 0; });
    return { w, nIter, converged };
}
