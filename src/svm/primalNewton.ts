export interface SquaredPrimalProblem {
    /** Samples as one block of `n * p` numbers. */
    data: Float64Array;
    /** Penalty of each sample. */
    C: Float64Array;
    /**
     * Signed amount by which a score violates the margin of a sample, 0 when it
     * does not; its derivative with respect to the score is 1 elsewhere.
     */
    violation: (sample: number, score: number) => number;
    maxIter: number;
    tol: number;
}

/**
 * Minimizes `|w|^2 / 2 + sum C_i violation_i(w.x_i)^2`, the primal problem of a
 * linear SVM with a squared loss, by Newton's method. The steps are solved by
 * conjugate gradients scaled with the diagonal of the Hessian, so features on
 * very different scales do not slow it down as they do the dual solver.
 */
export function solveSquaredPrimal({ data, C, violation, maxIter, tol }: SquaredPrimalProblem): { weights: Float64Array; nIter: number; converged: boolean } {
    const n = C.length;
    const p = data.length / n;
    const w = new Float64Array(p);
    const scores = new Float64Array(n);
    const violations = new Float64Array(n);
    const gradient = new Float64Array(p);
    const diagonal = new Float64Array(p);

    /** Scores of a direction, without the samples that do not matter. */
    const multiply = (direction: Float64Array, out: Float64Array, onlyActive: boolean) => {
        for (let i = 0; i < n; i++) {
            let total = 0;
            if (!onlyActive || violations[i] !== 0) for (let j = 0, at = i * p; j < p; j++, at++) total += direction[j] * data[at];
            out[i] = total;
        }
    };
    const loss = (step: number, change: Float64Array, direction: Float64Array): number => {
        let total = 0;
        for (let j = 0; j < p; j++) total += (w[j] + step * direction[j]) ** 2 / 2;
        for (let i = 0; i < n; i++) total += C[i] * violation(i, scores[i] + step * change[i]) ** 2;
        return total;
    };

    const zero = new Float64Array(p);
    let current = loss(0, scores, zero);
    let firstNorm = 0;
    let precise = false;
    for (let nIter = 1; nIter <= maxIter; nIter++) {
        gradient.set(w);
        diagonal.fill(1);
        for (let i = 0; i < n; i++) {
            violations[i] = violation(i, scores[i]);
            if (violations[i] === 0) continue;
            for (let j = 0, at = i * p; j < p; j++, at++) {
                gradient[j] += 2 * C[i] * violations[i] * data[at];
                diagonal[j] += 2 * C[i] * data[at] * data[at];
            }
        }
        const norm = Math.sqrt(gradient.reduce((total, value, j) => total + value * value / diagonal[j], 0));
        if (nIter === 1) firstNorm = norm;
        if (norm === 0) return { weights: w, nIter: nIter - 1, converged: true };

        // conjugate gradients for H direction = -gradient
        const direction = new Float64Array(p);
        const residual = gradient.map(value => -value);
        const scaled = residual.map((value, j) => value / diagonal[j]);
        const search = scaled.slice();
        const image = new Float64Array(p);
        const change = new Float64Array(n);
        let energy = residual.reduce((total, value, j) => total + value * scaled[j], 0);
        const target = energy * (precise ? 1e-10 : Math.min(0.1, norm / firstNorm)) ** 2;
        for (let round = 0; round < 10 * p + 50 && energy > target; round++) {
            multiply(search, change, true);
            image.set(search);
            for (let i = 0; i < n; i++) {
                if (violations[i] === 0) continue;
                const factor = 2 * C[i] * change[i];
                for (let j = 0, at = i * p; j < p; j++, at++) image[j] += factor * data[at];
            }
            const length = energy / search.reduce((total, value, j) => total + value * image[j], 0);
            for (let j = 0; j < p; j++) {
                direction[j] += length * search[j];
                residual[j] -= length * image[j];
                scaled[j] = residual[j] / diagonal[j];
            }
            const next = residual.reduce((total, value, j) => total + value * scaled[j], 0);
            for (let j = 0; j < p; j++) search[j] = scaled[j] + next / energy * search[j];
            energy = next;
        }

        multiply(direction, change, false);
        const slope = gradient.reduce((total, value, j) => total + value * direction[j], 0);
        let step = 1;
        let next = loss(step, change, direction);
        while (!(next <= current + 1e-4 * step * slope) && step > 1e-10) {
            step /= 2;
            next = loss(step, change, direction);
        }
        // rounding hides any further decrease: this is as close as it gets
        if (!(next < current)) return { weights: w, nIter, converged: Number.isFinite(next) };
        for (let j = 0; j < p; j++) w[j] += step * direction[j];
        multiply(w, scores, false);
        current = next;
        // A full step removes about half of -slope from the loss. Comparing that
        // with the loss itself, and not the gradient with the one at the start,
        // keeps a feature with a large offset from hiding the others.
        // A rough step may have corrected only that feature, so check with a precise one.
        const small = step === 1 && -slope <= 0.01 * tol * next;
        if (small && precise) return { weights: w, nIter, converged: true };
        precise ||= small;
    }
    return { weights: w, nIter: maxIter, converged: false };
}
