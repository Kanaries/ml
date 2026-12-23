import { shuffleIndices } from '../linear/sgdBase';

/**
 * Dual coordinate descent for linear SVMs, after LIBLINEAR: Hsieh et al. 2008
 * for classification, Ho & Lin 2012 for regression. The intercept is the
 * weight of a constant feature, so it is part of the penalty.
 */
export interface DualProblem {
    /** Samples as one block of `n * p` numbers; the constant feature is the last column. */
    data: Float64Array;
    /** Targets: -1 and 1 for classification. */
    y: ArrayLike<number>;
    /** Penalty of each sample. */
    C: Float64Array;
    /** Square the loss. */
    squared: boolean;
    maxIter: number;
    tol: number;
    random: () => number;
}

export interface DualSolution {
    weights: Float64Array;
    nIter: number;
    converged: boolean;
}

/** Copy X into one block, with `interceptScaling` as a last column when an intercept is fitted. */
export function denseBlock(X: number[][], interceptScaling: number | null): Float64Array {
    const p = X[0].length;
    const width = interceptScaling === null ? p : p + 1;
    const data = new Float64Array(X.length * width);
    X.forEach((row, i) => {
        for (let j = 0; j < p; j++) data[i * width + j] = row[j];
        if (interceptScaling !== null) data[i * width + p] = interceptScaling;
    });
    return data;
}

function squaredNorms(data: Float64Array, n: number, p: number): Float64Array {
    return Float64Array.from({ length: n }, (_, i) => {
        let total = 0;
        for (let j = i * p; j < (i + 1) * p; j++) total += data[j] * data[j];
        return total;
    });
}

/** Minimizes `|w|^2 / 2 + sum C_i max(0, 1 - y_i w.x_i)`, or with the squared loss. */
export function solveClassificationDual({ data, y, C, squared, maxIter, tol, random }: DualProblem): DualSolution {
    const n = y.length;
    const p = data.length / n;
    const w = new Float64Array(p);
    const alpha = new Float64Array(n);
    const norms = squaredNorms(data, n, p);
    const diagonal = C.map(c => squared ? 0.5 / c : 0);
    let active = Array.from({ length: n }, (_, i) => i).filter(i => C[i] > 0);
    const all = active.slice();
    // Bounds of the projected gradient in the previous pass; variables beyond
    // them stay at their bound and are left out until the end.
    let upperOld = Infinity;
    let lowerOld = -Infinity;

    for (let nIter = 1; nIter <= maxIter; nIter++) {
        let upper = -Infinity;
        let lower = Infinity;
        shuffleIndices(active, random);
        const kept: number[] = [];
        for (const i of active) {
            const start = i * p;
            let gradient = 0;
            for (let j = 0; j < p; j++) gradient += w[j] * data[start + j];
            gradient = gradient * y[i] - 1 + diagonal[i] * alpha[i];
            const bound = squared ? Infinity : C[i];
            let projected = gradient;
            if (alpha[i] === 0) {
                if (gradient > upperOld) continue;
                projected = Math.min(gradient, 0);
            } else if (alpha[i] === bound) {
                if (gradient < lowerOld) continue;
                projected = Math.max(gradient, 0);
            }
            kept.push(i);
            upper = Math.max(upper, projected);
            lower = Math.min(lower, projected);
            if (Math.abs(projected) <= 1e-12) continue;
            const curvature = norms[i] + diagonal[i];
            // Without curvature (an all-zero sample) the optimum is at the bound.
            const next = curvature > 0 ? Math.min(Math.max(alpha[i] - gradient / curvature, 0), bound) : bound;
            const step = (next - alpha[i]) * y[i];
            alpha[i] = next;
            for (let j = 0; j < p; j++) w[j] += step * data[start + j];
        }
        if (kept.length === 0 || upper - lower <= tol) {
            if (kept.length === all.length) return { weights: w, nIter, converged: true };
            active = all.slice();
            upperOld = Infinity;
            lowerOld = -Infinity;
            continue;
        }
        active = kept;
        upperOld = upper > 0 ? upper : Infinity;
        lowerOld = lower < 0 ? lower : -Infinity;
    }
    return { weights: w, nIter: maxIter, converged: false };
}

/** Minimizes `|w|^2 / 2 + sum C_i max(0, |y_i - w.x_i| - epsilon)`, or with the squared loss. */
export function solveRegressionDual({ data, y, C, squared, maxIter, tol, random, epsilon }: DualProblem & { epsilon: number }): DualSolution {
    const n = y.length;
    const p = data.length / n;
    const w = new Float64Array(p);
    const beta = new Float64Array(n);
    const norms = squaredNorms(data, n, p);
    const diagonal = C.map(c => squared ? 0.5 / c : 0);
    let active = Array.from({ length: n }, (_, i) => i).filter(i => C[i] > 0);
    const all = active.slice();
    let largestOld = Infinity;
    let firstTotal = -1;

    for (let nIter = 1; nIter <= maxIter; nIter++) {
        let largest = 0;
        let total = 0;
        shuffleIndices(active, random);
        const kept: number[] = [];
        for (const i of active) {
            const start = i * p;
            const bound = squared ? Infinity : C[i];
            const curvature = norms[i] + diagonal[i];
            let gradient = -y[i] + diagonal[i] * beta[i];
            for (let j = 0; j < p; j++) gradient += w[j] * data[start + j];
            const above = gradient + epsilon;
            const below = gradient - epsilon;
            let violation = 0;
            if (beta[i] === 0) {
                if (above < 0) violation = -above;
                else if (below > 0) violation = below;
                else if (above > largestOld && below < -largestOld) continue;
            } else if (beta[i] >= bound) {
                if (above > 0) violation = above;
                else if (above < -largestOld) continue;
            } else if (beta[i] <= -bound) {
                if (below < 0) violation = -below;
                else if (below > largestOld) continue;
            } else {
                violation = Math.abs(beta[i] > 0 ? above : below);
            }
            kept.push(i);
            largest = Math.max(largest, violation);
            total += violation;
            let next: number;
            if (curvature === 0) next = above < 0 ? bound : below > 0 ? -bound : 0;
            else if (above < curvature * beta[i]) next = beta[i] - above / curvature;
            else if (below > curvature * beta[i]) next = beta[i] - below / curvature;
            else next = 0;
            next = Math.min(Math.max(next, -bound), bound);
            const step = next - beta[i];
            if (Math.abs(step) < 1e-14) continue;
            beta[i] = next;
            for (let j = 0; j < p; j++) w[j] += step * data[start + j];
        }
        if (firstTotal < 0) firstTotal = total;
        if (total <= tol * firstTotal) {
            if (kept.length === all.length) return { weights: w, nIter, converged: true };
            active = all.slice();
            largestOld = Infinity;
            continue;
        }
        active = kept;
        largestOld = largest;
    }
    return { weights: w, nIter: maxIter, converged: false };
}
