/** Returns the objective at `x` and writes its gradient to `gradient`. */
export type Objective = (x: Float64Array, gradient: Float64Array) => number;

export interface LBFGSOptions {
    maxIter: number;
    /** Stop when no component of the gradient is larger than this. */
    tol: number;
    /** Number of past steps kept to approximate the Hessian. */
    memory?: number;
}

export interface LBFGSResult {
    x: Float64Array;
    value: number;
    nIter: number;
    converged: boolean;
}

const SUFFICIENT_DECREASE = 1e-4;
const CURVATURE = 0.9;
const MAX_EVALUATIONS = 40;

function dot(a: Float64Array, b: Float64Array): number {
    let total = 0;
    for (let i = 0; i < a.length; i++) total += a[i] * b[i];
    return total;
}

function maxAbs(a: Float64Array): number {
    let largest = 0;
    for (let i = 0; i < a.length; i++) largest = Math.max(largest, Math.abs(a[i]));
    return largest;
}

interface LinePoint {
    step: number;
    value: number;
    slope: number;
}

/** Minimizer of the cubic through both points, or the midpoint when it is unusable. */
function interpolate(a: LinePoint, b: LinePoint): number {
    const middle = (a.step + b.step) / 2;
    if (!Number.isFinite(b.value) || !Number.isFinite(b.slope)) return middle;
    const d1 = a.slope + b.slope - 3 * (a.value - b.value) / (a.step - b.step);
    const d2 = Math.sign(b.step - a.step) * Math.sqrt(d1 * d1 - a.slope * b.slope);
    const step = b.step - (b.step - a.step) * (b.slope + d2 - d1) / (b.slope - a.slope + 2 * d2);
    const low = Math.min(a.step, b.step);
    const width = Math.abs(b.step - a.step);
    return step >= low + 0.1 * width && step <= low + 0.9 * width ? step : middle;
}

/**
 * Step length that meets the strong Wolfe conditions (Nocedal & Wright,
 * algorithms 3.5 and 3.6). Close to the optimum the decrease is smaller than
 * the rounding error of the objective, so there the slope decides (the
 * approximate Wolfe condition of Hager & Zhang).
 */
function lineSearch(evaluate: (step: number) => LinePoint, start: LinePoint, firstStep: number): LinePoint | undefined {
    const noise = 1e-10 * Math.abs(start.value);
    const decreases = (point: LinePoint) =>
        point.value <= start.value + SUFFICIENT_DECREASE * point.step * start.slope ||
        (point.value <= start.value + noise && point.slope <= (2 * SUFFICIENT_DECREASE - 1) * start.slope);
    let low = start;
    let high: LinePoint | undefined;
    let step = firstStep;
    for (let i = 0; i < MAX_EVALUATIONS; i++) {
        const point = evaluate(step);
        if (!Number.isFinite(point.value) || !decreases(point) || point.value > low.value + noise) {
            high = point;
        } else {
            if (Math.abs(point.slope) <= -CURVATURE * start.slope) return point;
            if (high ? point.slope * (high.step - low.step) >= 0 : point.slope >= 0) high = low;
            low = point;
        }
        if (high && Math.abs(high.step - low.step) <= 1e-16 * Math.max(1, low.step)) break;
        step = high ? interpolate(low, high) : 2 * point.step;
    }
    return low.step > 0 ? low : undefined;
}

/** Minimize a smooth function with limited-memory BFGS. */
export function minimizeLBFGS(objective: Objective, x0: ArrayLike<number>, options: LBFGSOptions): LBFGSResult {
    const { maxIter, tol, memory = 10 } = options;
    const n = x0.length;
    let x = Float64Array.from(x0);
    let gradient = new Float64Array(n);
    let value = objective(x, gradient);
    if (!Number.isFinite(value)) throw new Error('the objective is not finite at the starting point');
    let history: { s: Float64Array; y: Float64Array; rho: number }[] = [];
    let nIter = 0;

    while (nIter < maxIter && maxAbs(gradient) > tol) {
        // Two-loop recursion: direction = -H * gradient
        const direction = gradient.map(component => -component);
        const alphas: number[] = [];
        for (let k = history.length - 1; k >= 0; k--) {
            const { s, y, rho } = history[k];
            const alpha = rho * dot(s, direction);
            alphas[k] = alpha;
            for (let i = 0; i < n; i++) direction[i] -= alpha * y[i];
        }
        if (history.length > 0) {
            const { y, rho } = history[history.length - 1];
            const scale = 1 / (rho * dot(y, y));
            for (let i = 0; i < n; i++) direction[i] *= scale;
        }
        history.forEach(({ s, y, rho }, k) => {
            const beta = rho * dot(y, direction);
            for (let i = 0; i < n; i++) direction[i] += (alphas[k] - beta) * s[i];
        });

        const slope = dot(direction, gradient);
        let nextX = x;
        let nextGradient = gradient;
        let evaluated = 0;
        const accepted = slope < 0 ? lineSearch(step => {
            nextX = x.map((component, i) => component + step * direction[i]);
            nextGradient = new Float64Array(n);
            evaluated = step;
            const nextValue = objective(nextX, nextGradient);
            return { step, value: nextValue, slope: dot(nextGradient, direction) };
        }, { step: 0, value, slope }, history.length > 0 ? 1 : Math.min(1, 1 / maxAbs(gradient))) : undefined;
        if (!accepted) {
            // Retry once along the steepest descent before giving up.
            if (history.length === 0) break;
            history = [];
            continue;
        }
        nIter++;
        if (evaluated !== accepted.step) {
            nextX = x.map((component, i) => component + accepted.step * direction[i]);
            nextGradient = new Float64Array(n);
            objective(nextX, nextGradient);
        }
        const s = nextX.map((component, i) => component - x[i]);
        const y = nextGradient.map((component, i) => component - gradient[i]);
        const curvature = dot(s, y);
        if (curvature > Number.EPSILON * dot(y, y)) {
            history.push({ s, y, rho: 1 / curvature });
            if (history.length > memory) history.shift();
        }
        x = nextX;
        gradient = nextGradient;
        value = accepted.value;
    }
    return { x, value, nIter, converged: maxAbs(gradient) <= tol };
}
