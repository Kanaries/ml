import { InvalidParameterError } from '../base/errors';
import { BaseEstimator, RegressorBase } from '../base';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { lstsq } from '../algebra/lstsq';
import { createRandomGenerator } from '../utils/random';
import { warnNotConverged } from '../base/warnings';
import { dot, pseudoInverseSymmetric, solveLinear, validateRegressionData } from '../utils/numerics';
import { constantColumns } from './linearModel';
import { LinearRegression } from './linearRegression';

function median(values: number[]): number { const sorted = values.slice().sort((a, b) => a - b), middle = (sorted.length - 1) / 2; return (sorted[Math.floor(middle)] + sorted[Math.ceil(middle)]) / 2; }
function augmented(X: number[][], fitIntercept: boolean): number[][] { return fitIntercept ? X.map(row => [1, ...row]) : X.map(row => row.slice()); }

export interface HuberRegressorProps { epsilon?: number; maxIter?: number; alpha?: number; tol?: number; fitIntercept?: boolean; }
function huberObjective(parameters: number[], X: number[][], y: number[], epsilon: number, alpha: number, fitIntercept: boolean, sampleWeight?: number[]): { loss: number; gradient: number[] } {
    const p = X[0].length, interceptIndex = fitIntercept ? p : -1, sigmaIndex = fitIntercept ? p + 1 : p;
    const sigma = Math.max(parameters[sigmaIndex], 1e-12), gradient = new Array(parameters.length).fill(0);
    let squaredLoss = 0, outlierLoss = 0, outliers = 0, interceptGradient = 0, totalWeight = 0;
    for (let i = 0; i < X.length; i++) {
        const residual = y[i] - dot(X[i], parameters) - (fitIntercept ? parameters[interceptIndex] : 0), absolute = Math.abs(residual), weight = sampleWeight ? sampleWeight[i] : 1;
        totalWeight += weight;
        if (absolute > epsilon * sigma) {
            const sign = residual < 0 ? -1 : 1; outliers += weight; outlierLoss += weight * (2 * epsilon * absolute - sigma * epsilon ** 2);
            for (let j = 0; j < p; j++) gradient[j] -= weight * 2 * epsilon * sign * X[i][j];
            interceptGradient -= weight * 2 * epsilon * sign;
        } else {
            squaredLoss += weight * residual * residual / sigma;
            for (let j = 0; j < p; j++) gradient[j] -= weight * 2 * residual * X[i][j] / sigma;
            interceptGradient -= weight * 2 * residual / sigma;
        }
    }
    let penalty = 0; for (let j = 0; j < p; j++) { penalty += alpha * parameters[j] ** 2; gradient[j] += 2 * alpha * parameters[j]; }
    if (fitIntercept) gradient[interceptIndex] = interceptGradient;
    gradient[sigmaIndex] = totalWeight - outliers * epsilon ** 2 - squaredLoss / sigma;
    return { loss: totalWeight * sigma + squaredLoss + outlierLoss + penalty, gradient };
}
export class HuberRegressor extends RegressorBase {
    private epsilon: number; private maxIter: number; private alpha: number; private tol: number; private fitIntercept: boolean; private coefState: number[] = []; private interceptState = 0; private scaleState = 1; private outliersState: boolean[] = []; private nIterState = 0;
    constructor(props: ParamsInput<HuberRegressorProps> = {}) { super(); props = resolveProps(HuberRegressor, new.target, props); const { epsilon = 1.35, maxIter = 100, alpha = .0001, tol = 1e-5, fitIntercept = true } = props; if (!Number.isFinite(epsilon) || epsilon < 1 || !Number.isInteger(maxIter) || maxIter < 1 || !Number.isFinite(alpha) || alpha < 0 || !Number.isFinite(tol) || tol <= 0) throw new InvalidParameterError('invalid HuberRegressor parameters'); this.epsilon = epsilon; this.maxIter = maxIter; this.alpha = alpha; this.tol = tol; this.fitIntercept = fitIntercept; }
    public getParams(): Params { return { epsilon: this.epsilon, maxIter: this.maxIter, alpha: this.alpha, tol: this.tol, fitIntercept: this.fitIntercept }; }
    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const p = validateRegressionData(X, y), size = p + (this.fitIntercept ? 2 : 1), sigmaIndex = size - 1, interceptIndex = this.fitIntercept ? p : -1;
        let parameters = new Array(size).fill(0); parameters[sigmaIndex] = 1;
        let inverseHessian: number[][] = Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => i === j ? 1 : 0));
        let current = huberObjective(parameters, X, y, this.epsilon, this.alpha, this.fitIntercept, sampleWeight);
        let converged = false;
        for (this.nIterState = 0; this.nIterState < this.maxIter; this.nIterState++) {
            converged = Math.max(...current.gradient.map(Math.abs)) <= this.tol;
            if (converged) break;
            let direction = inverseHessian.map(row => -dot(row, current.gradient));
            let directionalDerivative = dot(direction, current.gradient);
            if (!(directionalDerivative < 0) || !direction.every(Number.isFinite)) { direction = current.gradient.map(value => -value); directionalDerivative = -dot(current.gradient, current.gradient); inverseHessian = inverseHessian.map((row, i) => row.map((_, j) => i === j ? 1 : 0)); }
            let step = 1, nextParameters = parameters.slice(), next = current;
            while (step >= 1e-12) {
                nextParameters = parameters.map((value, i) => value + step * direction[i]); nextParameters[sigmaIndex] = Math.max(nextParameters[sigmaIndex], 1e-12);
                next = huberObjective(nextParameters, X, y, this.epsilon, this.alpha, this.fitIntercept, sampleWeight);
                if (Number.isFinite(next.loss) && next.loss <= current.loss + 1e-4 * step * directionalDerivative) break;
                step *= .5;
            }
            // no smaller loss within rounding: as good as converged
            if (step < 1e-12) { converged = true; break; }
            const s = nextParameters.map((value, i) => value - parameters[i]), deltaGradient = next.gradient.map((value, i) => value - current.gradient[i]), curvature = dot(s, deltaGradient);
            if (curvature > 1e-12) {
                const rho = 1 / curvature, identityMinusSY = Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => (i === j ? 1 : 0) - rho * s[i] * deltaGradient[j])), identityMinusYS = Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => (i === j ? 1 : 0) - rho * deltaGradient[i] * s[j]));
                inverseHessian = identityMinusSY.map(row => identityMinusYS[0].map((_, j) => row.reduce((sum, value, k) => sum + value * inverseHessian[k][j], 0)));
                inverseHessian = inverseHessian.map(row => identityMinusYS[0].map((_, j) => row.reduce((sum, value, k) => sum + value * identityMinusYS[k][j], 0)));
                inverseHessian = inverseHessian.map((row, i) => row.map((value, j) => value + rho * s[i] * s[j]));
            }
            // the gradient is a sum of n rounded terms, which may never get below tol
            const settled = current.loss - next.loss <= 1e-12 * Math.abs(next.loss);
            parameters = nextParameters; current = next;
            if (settled) { converged = true; break; }
        }
        // the scale of an exact fit goes to 0 without end; that is no failure
        const largestTarget = y.reduce((largest, value) => Math.max(largest, Math.abs(value)), 0);
        if (!converged && parameters[sigmaIndex] > 1e-9 * largestTarget) warnNotConverged(this, this.maxIter, 'increase maxIter or tol, or scale the features.');
        this.interceptState = this.fitIntercept ? parameters[interceptIndex] : 0; this.coefState = parameters.slice(0, p); this.scaleState = parameters[sigmaIndex]; this.outliersState = y.map((value, i) => Math.abs(value - this.predict([X[i]])[0]) > this.epsilon * this.scaleState);
    }
    public predict(X: number[][]): number[] { if (this.coefState.length === 0) throw new Error('HuberRegressor is not fitted'); return X.map(row => this.interceptState + dot(row, this.coefState)); }
    public get coef(): number[] { return this.coefState.slice(); } public get intercept(): number { return this.interceptState; } public get scale(): number { return this.scaleState; } public get outliers(): boolean[] { return this.outliersState.slice(); } public get nIter(): number { return this.nIterState; }
}
registerEstimator('HuberRegressor', HuberRegressor);

interface RegressorLike extends BaseEstimator { fit(X: number[][], y: number[], sampleWeight?: number[]): void; predict(X: number[][]): number[]; }
export interface RANSACRegressorProps { estimator?: RegressorLike; minSamples?: number; residualThreshold?: number | null; maxTrials?: number; stopProbability?: number; randomState?: number; }
export class RANSACRegressor extends RegressorBase {
    private estimator: RegressorLike; private minSamples?: number; private residualThreshold: number | null; private maxTrials: number; private stopProbability: number; private randomState?: number; private estimatorState?: RegressorLike; private inlierMaskState: boolean[] = []; private nTrialsState = 0;
    constructor(props: ParamsInput<RANSACRegressorProps> = {}) { super(); props = resolveProps(RANSACRegressor, new.target, props); const { estimator = new LinearRegression(), minSamples, residualThreshold = null, maxTrials = 100, stopProbability = .99, randomState } = props; if (!(estimator instanceof BaseEstimator) || minSamples !== undefined && (!Number.isInteger(minSamples) || minSamples < 1) || residualThreshold !== null && (!Number.isFinite(residualThreshold) || residualThreshold < 0) || !Number.isInteger(maxTrials) || maxTrials < 1 || !Number.isFinite(stopProbability) || stopProbability < 0 || stopProbability > 1) throw new InvalidParameterError('invalid RANSACRegressor parameters'); this.estimator = estimator; this.minSamples = minSamples; this.residualThreshold = residualThreshold; this.maxTrials = maxTrials; this.stopProbability = stopProbability; this.randomState = randomState; }
    public getParams(): Params { return { estimator: this.estimator, minSamples: this.minSamples, residualThreshold: this.residualThreshold, maxTrials: this.maxTrials, stopProbability: this.stopProbability, randomState: this.randomState }; }
    public fit(X: number[][], y: number[], sampleWeight?: number[]): void { const p = validateRegressionData(X, y), minimum = this.minSamples ?? p + 1; if (minimum > X.length) throw new Error('minSamples exceeds number of samples'); const threshold = this.residualThreshold ?? median(y.map(value => Math.abs(value - median(y)))), random = createRandomGenerator(this.randomState); let bestMask: boolean[] = [], bestCount = 0, bestError = Infinity, dynamicTrials = this.maxTrials, lastError: unknown;
        for (this.nTrialsState = 1; this.nTrialsState <= Math.min(this.maxTrials, dynamicTrials); this.nTrialsState++) { const pool = X.map((_, i) => i); for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; } const sample = pool.slice(0, minimum), candidate = this.estimator.clone() as RegressorLike; try { candidate.fit(sample.map(i => X[i]), sample.map(i => y[i]), sampleWeight && sample.map(i => sampleWeight[i])); } catch (error) { lastError = error; continue; } lastError = undefined; const residuals = candidate.predict(X).map((value, i) => Math.abs(y[i] - value)), mask = residuals.map(value => value <= threshold), count = mask.filter(Boolean).length, error = residuals.reduce((sum, value, i) => sum + (mask[i] ? value * value : 0), 0); if (count > bestCount || count === bestCount && error < bestError) { bestMask = mask; bestCount = count; bestError = error; const ratio = count / X.length; if (ratio > 0 && ratio < 1) dynamicTrials = Math.ceil(Math.log(1 - this.stopProbability) / Math.log(1 - ratio ** minimum)); else if (ratio === 1) dynamicTrials = 1; } }
        this.nTrialsState = Math.min(this.nTrialsState, this.maxTrials); if (bestCount < minimum) throw lastError ?? new Error('RANSAC could not find a valid consensus set'); this.estimatorState = this.estimator.clone() as RegressorLike; this.estimatorState.fit(X.filter((_, i) => bestMask[i]), y.filter((_, i) => bestMask[i]), sampleWeight?.filter((_, i) => bestMask[i])); this.inlierMaskState = bestMask; }
    public predict(X: number[][]): number[] { if (!this.estimatorState) throw new Error('RANSACRegressor is not fitted'); return this.estimatorState.predict(X); }
    public get estimatorFitted(): RegressorLike { if (!this.estimatorState) throw new Error('RANSACRegressor is not fitted'); return this.estimatorState; } public get inlierMask(): boolean[] { return this.inlierMaskState.slice(); } public get nTrials(): number { return this.nTrialsState; }
}
registerEstimator('RANSACRegressor', RANSACRegressor);

export interface TheilSenRegressorProps { fitIntercept?: boolean; maxSubpopulation?: number; nSubsamples?: number | null; maxIter?: number; tol?: number; randomState?: number; }
function combinations(n: number, k: number, limit: number, random: () => number): number[][] { const total: number[][] = []; const visit = (start: number, current: number[]) => { if (total.length > limit) return; if (current.length === k) { total.push(current.slice()); return; } for (let i = start; i <= n - (k - current.length); i++) visit(i + 1, [...current, i]); }; visit(0, []); if (total.length <= limit) return total; const sampled: number[][] = [], seen = new Set<string>(); while (sampled.length < limit) { const pool = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; } const row = pool.slice(0, k).sort((a, b) => a - b), key = row.join(','); if (!seen.has(key)) { seen.add(key); sampled.push(row); } } return sampled; }
export class TheilSenRegressor extends RegressorBase {
    private fitIntercept: boolean; private maxSubpopulation: number; private nSubsamples: number | null; private maxIter: number; private tol: number; private randomState?: number; private coefState: number[] = []; private interceptState = 0; private nIterState = 0;
    constructor(props: ParamsInput<TheilSenRegressorProps> = {}) { super(); props = resolveProps(TheilSenRegressor, new.target, props); const { fitIntercept = true, maxSubpopulation = 1e4, nSubsamples = null, maxIter = 300, tol = 1e-3, randomState } = props; if (!Number.isFinite(maxSubpopulation) || maxSubpopulation < 1 || nSubsamples !== null && (!Number.isInteger(nSubsamples) || nSubsamples < 1) || !Number.isInteger(maxIter) || maxIter < 1 || !Number.isFinite(tol) || tol <= 0) throw new InvalidParameterError('invalid TheilSenRegressor parameters'); this.fitIntercept = fitIntercept; this.maxSubpopulation = Math.floor(maxSubpopulation); this.nSubsamples = nSubsamples; this.maxIter = maxIter; this.tol = tol; this.randomState = randomState; }
    public getParams(): Params { return { fitIntercept: this.fitIntercept, maxSubpopulation: this.maxSubpopulation, nSubsamples: this.nSubsamples, maxIter: this.maxIter, tol: this.tol, randomState: this.randomState }; }
    public fit(X: number[][], y: number[]): void { const p = validateRegressionData(X, y), k = this.nSubsamples ?? Math.min(X.length, p + (this.fitIntercept ? 1 : 0)); if (k > X.length || k < p + (this.fitIntercept ? 1 : 0)) throw new Error('nSubsamples must permit an identifiable linear model'); const subsets = combinations(X.length, k, this.maxSubpopulation, createRandomGenerator(this.randomState)), estimates: number[][] = []; for (const subset of subsets) { const result = lstsq(augmented(subset.map(i => X[i]), this.fitIntercept), subset.map(i => y[i])); if (result !== false && result.every(Number.isFinite)) estimates.push(result); } if (estimates.length === 0) throw new Error('TheilSen could not fit any subsample'); let center = Array.from({ length: estimates[0].length }, (_, j) => estimates.reduce((sum, row) => sum + row[j], 0) / estimates.length); for (this.nIterState = 1; this.nIterState <= this.maxIter; this.nIterState++) { const distances = estimates.map(row => Math.sqrt(row.reduce((sum, value, j) => sum + (value - center[j]) ** 2, 0))); const coincident = distances.findIndex(value => value < 1e-12); if (coincident >= 0) { center = estimates[coincident].slice(); break; } const next = center.map((_, j) => estimates.reduce((sum, row, i) => sum + row[j] / distances[i], 0) / estimates.reduce((sum, _, i) => sum + 1 / distances[i], 0)); if (Math.sqrt(next.reduce((sum, value, j) => sum + (value - center[j]) ** 2, 0)) < this.tol) { center = next; break; } center = next; } if (this.nIterState > this.maxIter) warnNotConverged(this, this.maxIter, 'increase maxIter or tol.'); this.nIterState = Math.min(this.nIterState, this.maxIter); this.interceptState = this.fitIntercept ? center[0] : 0; this.coefState = center.slice(this.fitIntercept ? 1 : 0); }
    public predict(X: number[][]): number[] { if (this.coefState.length === 0) throw new Error('TheilSenRegressor is not fitted'); return X.map(row => this.interceptState + dot(row, this.coefState)); } public get coef(): number[] { return this.coefState.slice(); } public get intercept(): number { return this.interceptState; } public get nIter(): number { return this.nIterState; }
}
registerEstimator('TheilSenRegressor', TheilSenRegressor);

export interface QuantileRegressorProps { quantile?: number; alpha?: number; fitIntercept?: boolean; maxIter?: number; tol?: number; }
/**
 * The solution of a quantile regression is a vertex: as many samples as
 * nonzero coefficients are fitted exactly. Guess from an approximate solution
 * which ones, compute the vertex, and return it if it is optimal, that is if
 * multipliers of the samples between `quantile - 1` and `quantile` exist that
 * balance the penalty.
 */
function quantileVertex(
    design: number[][], target: number[], share: number[], threshold: number[], quantile: number, approximate: number[],
): number[] | null {
    const n = design.length;
    const d = design[0].length;
    const isPenalized = (j: number) => j < threshold.length;
    const active = approximate.flatMap((value, j) => (value !== 0 || !isPenalized(j) ? [j] : []));
    if (active.length > n) return null;
    const distance = design.map((row, i) => (share[i] > 0 ? Math.abs(target[i] - dot(row, approximate)) : Infinity));
    const exact = distance.map((_, i) => i).sort((a, b) => distance[a] - distance[b]).slice(0, active.length);
    const system = exact.map(i => active.map(j => design[i][j]));
    const w = new Array<number>(d).fill(0);
    try {
        solveLinear(system, exact.map(i => target[i])).forEach((value, k) => { w[active[k]] = value; });
        const pull = new Array<number>(d).fill(0);
        const isExact = new Set(exact);
        for (let i = 0; i < n; i++) {
            if (isExact.has(i)) continue;
            const slope = share[i] * (target[i] > dot(design[i], w) ? quantile : quantile - 1);
            for (let j = 0; j < d; j++) pull[j] += slope * design[i][j];
        }
        const wanted = active.map(j => (isPenalized(j) ? n * threshold[j] * Math.sign(w[j]) : 0) - pull[j]);
        const multipliers = solveLinear(active.map((_, k) => system.map(row => row[k])), wanted);
        exact.forEach((i, k) => { for (let j = 0; j < d; j++) pull[j] += multipliers[k] * design[i][j]; });
        const slack = 1e-9 * n;
        const optimal = exact.every((i, k) => multipliers[k] <= share[i] * quantile + slack && multipliers[k] >= share[i] * (quantile - 1) - slack)
            && threshold.every((limit, j) => Math.abs(pull[j]) <= n * limit + slack);
        return optimal ? w : null;
    } catch {
        return null; // these samples do not determine the coefficients
    }
}

/**
 * Linear regression for a quantile. Minimizes
 * `sum share_i pinball(y_i - x_i.w - b) + alpha |w|_1` by ADMM, on centered and
 * scaled data, so that neither the units of X nor those of y matter, until the
 * exact solution can be read off.
 */
export class QuantileRegressor extends RegressorBase {
    private quantile: number; private alpha: number; private fitIntercept: boolean; private maxIter: number; private tol: number; private interceptState = 0; private nIterState = 0; private coefState: number[] = [];
    constructor(props: ParamsInput<QuantileRegressorProps> = {}) { super(); props = resolveProps(QuantileRegressor, new.target, props); const { quantile = .5, alpha = 1, fitIntercept = true, maxIter = 5000, tol = 1e-7 } = props; if (!Number.isFinite(quantile) || quantile <= 0 || quantile >= 1 || !Number.isFinite(alpha) || alpha < 0 || !Number.isInteger(maxIter) || maxIter < 1 || !Number.isFinite(tol) || tol <= 0) throw new InvalidParameterError('invalid QuantileRegressor parameters'); this.quantile = quantile; this.alpha = alpha; this.fitIntercept = fitIntercept; this.maxIter = maxIter; this.tol = tol; }
    public getParams(): Params { return { quantile: this.quantile, alpha: this.alpha, fitIntercept: this.fitIntercept, maxIter: this.maxIter, tol: this.tol }; }
    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const p = validateRegressionData(X, y);
        const n = X.length;
        const totalWeight = sampleWeight ? sampleWeight.reduce((sum, weight) => sum + weight, 0) : n;
        // per sample, relative to an average sample
        const share = y.map((_, i) => (sampleWeight ? sampleWeight[i] : 1) * n / totalWeight);
        const center = (values: number[]) => this.fitIntercept ? values.reduce((sum, value, i) => sum + share[i] * value, 0) / n : 0;
        const spread = (values: number[], middle: number) => Math.sqrt(values.reduce((sum, value, i) => sum + share[i] * (value - middle) ** 2, 0) / n);
        const columns = Array.from({ length: p }, (_, j) => X.map(row => row[j]));
        const xCenter = columns.map(center);
        const constant = this.fitIntercept ? constantColumns(X, sampleWeight) : null;
        const xSpread = columns.map((column, j) => constant?.[j] ? 0 : spread(column, xCenter[j]));
        const yCenter = center(y);
        const ySpread = spread(y, yCenter) || 1;
        // the intercept, when there is one, is the last coefficient
        const d = p + (this.fitIntercept ? 1 : 0);
        const design = X.map(row => {
            const scaled = row.map((value, j) => xSpread[j] === 0 ? 0 : (value - xCenter[j]) / xSpread[j]);
            return this.fitIntercept ? [...scaled, 1] : scaled;
        });
        const target = y.map(value => (value - yCenter) / ySpread);
        const threshold = xSpread.map(size => size === 0 ? 0 : this.alpha / size);

        // Splitting: residual = target - design w, and copy = w weighted by n.
        const gram = Array.from({ length: d }, (_, a) => Array.from({ length: d }, (_, b) =>
            design.reduce((sum, row) => sum + row[a] * row[b], 0) + (a === b ? n : 0)));
        const inverse = pseudoInverseSymmetric(gram);
        let residual = target.slice();
        let copy = new Array<number>(d).fill(0);
        let residualDual = new Array<number>(n).fill(0);
        let copyDual = new Array<number>(d).fill(0);
        let penalty = 1;
        let converged = false;
        // in standard deviations of y
        let primalError = Infinity;
        let dualError = Infinity;
        for (this.nIterState = 1; this.nIterState <= this.maxIter; this.nIterState++) {
            const right = copy.map((value, j) => n * (value - copyDual[j]));
            for (let i = 0; i < n; i++) {
                const rest = target[i] - residual[i] - residualDual[i];
                for (let j = 0; j < d; j++) right[j] += design[i][j] * rest;
            }
            const w = inverse.map(row => dot(row, right));
            const fitted = design.map(row => dot(row, w));
            let primal = 0;
            let dual = 0;
            for (let i = 0; i < n; i++) {
                const value = target[i] - fitted[i] - residualDual[i];
                const above = share[i] * this.quantile / penalty;
                const below = share[i] * (1 - this.quantile) / penalty;
                const next = value > above ? value - above : value < -below ? value + below : 0;
                dual += (next - residual[i]) ** 2 / n;
                residual[i] = next;
                const gap = fitted[i] + next - target[i];
                residualDual[i] += gap;
                primal += gap * gap / n;
            }
            for (let j = 0; j < d; j++) {
                const value = w[j] + copyDual[j];
                const limit = j < p ? threshold[j] / penalty : 0;
                const next = Math.sign(value) * Math.max(Math.abs(value) - limit, 0);
                dual += (next - copy[j]) ** 2;
                copy[j] = next;
                const gap = w[j] - next;
                copyDual[j] += gap;
                primal += gap * gap;
            }
            primal = Math.sqrt(primal);
            dual = penalty * Math.sqrt(dual);
            primalError = primal;
            dualError = dual;
            converged = primal < this.tol && dual < this.tol;
            if (converged) break;
            const vertex = this.nIterState % 20 === 0 ? quantileVertex(design, target, share, threshold, this.quantile, copy) : null;
            if (vertex) {
                copy = vertex;
                converged = true;
                break;
            }
            // keep both parts of the error at a similar size
            if (this.nIterState % 20 === 0 && this.nIterState < this.maxIter / 2 && (primal > 5 * dual || dual > 5 * primal)) {
                const factor = primal > dual ? 2 : 0.5;
                penalty *= factor;
                residualDual = residualDual.map(value => value / factor);
                copyDual = copyDual.map(value => value / factor);
            }
        }
        this.nIterState = Math.min(this.nIterState, this.maxIter);
        // With several solutions there may be no vertex to find, and the last digits take long.
        if (!converged && !(primalError < 1e-4 && dualError < 1e-4)) warnNotConverged(this, this.maxIter, 'increase maxIter or tol.');
        this.coefState = xSpread.map((size, j) => size === 0 ? 0 : copy[j] * ySpread / size);
        this.interceptState = this.fitIntercept
            ? yCenter + ySpread * copy[p] - this.coefState.reduce((sum, value, j) => sum + value * xCenter[j], 0)
            : 0;
    }
    public predict(X: number[][]): number[] { if (this.coefState.length === 0) throw new Error('QuantileRegressor is not fitted'); return X.map(row => this.interceptState + dot(row, this.coefState)); } public get coef(): number[] { return this.coefState.slice(); } public get intercept(): number { return this.interceptState; } public get nIter(): number { return this.nIterState; }
}
registerEstimator('QuantileRegressor', QuantileRegressor);
