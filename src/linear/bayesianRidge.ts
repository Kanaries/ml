import { warnNotConverged } from '../base/warnings';
import { InvalidParameterError } from '../base/errors';
import { RegressorBase } from '../base';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { leastSquaresQR, reduceQR, solveUpperTriangular } from '../algebra/lstsq';
import { dot, identity, transpose, validateRegressionData } from '../utils/numerics';

function posterior(X: number[][], y: number[], alpha: number, lambda: number[]) {
    const noiseScale = Math.sqrt(alpha);
    const prior = identity(lambda.length);
    prior.forEach((row, i) => row[i] = Math.sqrt(lambda[i]));
    // Factor the stacked design [sqrt(alpha) X; sqrt(lambda) I]. Forming
    // its Gram matrix can erase the prior on nearly dependent columns.
    const qr = leastSquaresQR([
        ...X.map(row => row.map(value => noiseScale * value)),
        ...prior,
    ], [...y.map(value => noiseScale * value), ...new Array(lambda.length).fill(0)]);
    if (qr === false) throw new Error('Bayesian posterior precision is numerically singular');

    const coef = solveUpperTriangular(qr.R, qr.qtb);
    const inverseFactor = transpose(identity(lambda.length).map(column => solveUpperTriangular(qr.R, column)));
    const sigma = inverseFactor.map(row => inverseFactor.map(other => dot(row, other)));
    const gamma = lambda.map((precision, i) => Math.max(0, Math.min(1, 1 - precision * sigma[i][i])));
    return { coef, sigma, gamma };
}

function mean(values: number[], weights?: number[]): number {
    const origin = values[0];
    const total = weights ? weights.reduce((sum, weight) => sum + weight, 0) : values.length;
    return origin + values.reduce((sum, value, i) => sum + (value - origin) * (weights ? weights[i] : 1) / total, 0);
}

interface BayesianProps { maxIter?: number; tol?: number; alpha1?: number; alpha2?: number; lambda1?: number; lambda2?: number; fitIntercept?: boolean; }

export class BayesianRidge extends RegressorBase {
    private maxIter: number; private tol: number; private alpha1: number; private alpha2: number; private lambda1: number; private lambda2: number; private fitIntercept: boolean;
    private coefState: number[] = []; private interceptState = 0; private alphaState = 1; private lambdaState = 1; private sigmaState: number[][] = []; private nIterState = 0; private xOffsetState: number[] = [];
    constructor(props: ParamsInput<BayesianProps> = {}) { super(); props = resolveProps(BayesianRidge, new.target, props); const { maxIter = 300, tol = 1e-3, alpha1 = 1e-6, alpha2 = 1e-6, lambda1 = 1e-6, lambda2 = 1e-6, fitIntercept = true } = props; if (!Number.isInteger(maxIter) || maxIter < 1 || !Number.isFinite(tol) || tol <= 0 || [alpha1, alpha2, lambda1, lambda2].some(value => !Number.isFinite(value) || value < 0)) throw new InvalidParameterError('invalid BayesianRidge parameters'); this.maxIter = maxIter; this.tol = tol; this.alpha1 = alpha1; this.alpha2 = alpha2; this.lambda1 = lambda1; this.lambda2 = lambda2; this.fitIntercept = fitIntercept; }
    public getParams(): Params { return { maxIter: this.maxIter, tol: this.tol, alpha1: this.alpha1, alpha2: this.alpha2, lambda1: this.lambda1, lambda2: this.lambda2, fitIntercept: this.fitIntercept }; }
    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const p = validateRegressionData(X, y);
        // A sample with weight w counts as w samples.
        const n = sampleWeight ? sampleWeight.reduce((a, b) => a + b, 0) : X.length;
        const xOffset = this.fitIntercept ? transpose(X).map(column => mean(column, sampleWeight)) : new Array(p).fill(0);
        const yMean = this.fitIntercept ? mean(y, sampleWeight) : 0;
        const root = y.map((_, i) => sampleWeight ? Math.sqrt(sampleWeight[i]) : 1);
        const centered = X.map((row, i) => row.map((value, j) => root[i] * (value - xOffset[j])));
        const target = y.map((value, i) => root[i] * (value - yMean));
        // The posterior only depends on the triangular factor of a tall design.
        // Reduce it once so that each iteration factors 2p rows instead of n + p.
        const { R: design, qtb: projected } = X.length > p ? reduceQR(centered, target) : { R: centered, qtb: target };
        let alpha = 1 / (dot(target, target) / n + Number.EPSILON);
        let lambda = 1;
        let previous: number[] | undefined;
        let iteration = 1;
        for (; iteration <= this.maxIter; iteration++) {
            const { coef, gamma } = posterior(design, projected, alpha, new Array(p).fill(lambda));
            const residual = target.map((value, i) => value - dot(centered[i], coef));
            const degreesOfFreedom = gamma.reduce((sum, value) => sum + value, 0);
            lambda = (degreesOfFreedom + 2 * this.lambda1) / (dot(coef, coef) + 2 * this.lambda2);
            alpha = (n - degreesOfFreedom + 2 * this.alpha1) / (dot(residual, residual) + 2 * this.alpha2);
            if (previous && coef.reduce((sum, value, i) => sum + Math.abs(value - previous![i]), 0) < this.tol) break;
            previous = coef;
        }
        const { coef, sigma } = posterior(design, projected, alpha, new Array(p).fill(lambda));
        if (iteration > this.maxIter) warnNotConverged(this, this.maxIter, 'increase maxIter or tol.');
        this.nIterState = Math.min(iteration, this.maxIter);
        this.alphaState = alpha;
        this.lambdaState = lambda;
        this.sigmaState = sigma;
        this.coefState = coef;
        this.xOffsetState = xOffset;
        this.interceptState = yMean - dot(xOffset, coef);
    }
    public predict(X: number[][]): number[] { if (this.coefState.length === 0) throw new Error('BayesianRidge is not fitted'); return X.map(row => this.interceptState + dot(row, this.coefState)); }
    public predictStd(X: number[][]): number[] { return X.map(row => { const centered = row.map((value, j) => value - this.xOffsetState[j]); return Math.sqrt(dot(centered, this.sigmaState.map(matrixRow => dot(matrixRow, centered))) + 1 / this.alphaState); }); }
    public get coef(): number[] { return this.coefState.slice(); } public get intercept(): number { return this.interceptState; } public get alpha(): number { return this.alphaState; } public get lambda(): number { return this.lambdaState; } public get sigma(): number[][] { return this.sigmaState.map(row => row.slice()); } public get nIter(): number { return this.nIterState; }
}
registerEstimator('BayesianRidge', BayesianRidge);

export interface ARDRegressionProps extends BayesianProps { thresholdLambda?: number; }
export class ARDRegression extends RegressorBase {
    private maxIter: number; private tol: number; private alpha1: number; private alpha2: number; private lambda1: number; private lambda2: number; private thresholdLambda: number; private fitIntercept: boolean;
    private coefState: number[] = []; private interceptState = 0; private alphaState = 1; private lambdaState: number[] = []; private sigmaState: number[][] = []; private nIterState = 0; private xOffsetState: number[] = [];
    constructor(props: ParamsInput<ARDRegressionProps> = {}) { super(); props = resolveProps(ARDRegression, new.target, props); const { maxIter = 300, tol = 1e-3, alpha1 = 1e-6, alpha2 = 1e-6, lambda1 = 1e-6, lambda2 = 1e-6, thresholdLambda = 1e4, fitIntercept = true } = props; if (!Number.isInteger(maxIter) || maxIter < 1 || !Number.isFinite(tol) || tol <= 0 || !Number.isFinite(thresholdLambda) || thresholdLambda <= 0) throw new InvalidParameterError('invalid ARDRegression parameters'); this.maxIter = maxIter; this.tol = tol; this.alpha1 = alpha1; this.alpha2 = alpha2; this.lambda1 = lambda1; this.lambda2 = lambda2; this.thresholdLambda = thresholdLambda; this.fitIntercept = fitIntercept; }
    public getParams(): Params { return { maxIter: this.maxIter, tol: this.tol, alpha1: this.alpha1, alpha2: this.alpha2, lambda1: this.lambda1, lambda2: this.lambda2, thresholdLambda: this.thresholdLambda, fitIntercept: this.fitIntercept }; }
    public fit(X: number[][], y: number[]): void {
        const p = validateRegressionData(X, y), n = X.length;
        const xOffset = this.fitIntercept ? transpose(X).map(column => mean(column)) : new Array(p).fill(0);
        const yMean = this.fitIntercept ? mean(y) : 0;
        const centered = X.map(row => row.map((value, j) => value - xOffset[j]));
        const target = y.map(value => value - yMean);
        let alpha = 1 / (dot(target, target) / n + Number.EPSILON);
        const lambda = new Array(p).fill(1);
        const coef = new Array(p).fill(0);
        let active = Array.from({ length: p }, (_, i) => i);
        let previous: number[] | undefined;
        let sigma: number[][] = [];
        let iteration = 1;
        for (; iteration <= this.maxIter; iteration++) {
            const activeDesign = centered.map(row => active.map(feature => row[feature]));
            const fit = posterior(activeDesign, target, alpha, active.map(feature => lambda[feature]));
            sigma = fit.sigma;
            active.forEach((feature, i) => {
                coef[feature] = fit.coef[i];
                lambda[feature] = (fit.gamma[i] + 2 * this.lambda1) / (coef[feature] ** 2 + 2 * this.lambda2);
            });
            const residual = target.map((value, i) => value - dot(centered[i], coef));
            const degreesOfFreedom = fit.gamma.reduce((sum, value) => sum + value, 0);
            alpha = (n - degreesOfFreedom + 2 * this.alpha1) / (dot(residual, residual) + 2 * this.alpha2);
            active.forEach(feature => { if (lambda[feature] >= this.thresholdLambda) coef[feature] = 0; });
            active = active.filter(feature => lambda[feature] < this.thresholdLambda);
            if (active.length === 0 || (previous && coef.reduce((sum, value, i) => sum + Math.abs(value - previous![i]), 0) < this.tol)) break;
            previous = coef.slice();
        }
        if (iteration > this.maxIter) warnNotConverged(this, this.maxIter, 'increase maxIter or tol.');
        this.nIterState = Math.min(iteration, this.maxIter);
        this.coefState = coef;
        this.alphaState = alpha;
        this.lambdaState = lambda;
        this.sigmaState = sigma;
        this.xOffsetState = xOffset;
        this.interceptState = yMean - dot(xOffset, coef);
    }
    public predict(X: number[][]): number[] { if (this.coefState.length === 0) throw new Error('ARDRegression is not fitted'); return X.map(row => this.interceptState + dot(row, this.coefState)); }
    public get coef(): number[] { return this.coefState.slice(); } public get intercept(): number { return this.interceptState; } public get alpha(): number { return this.alphaState; } public get lambda(): number[] { return this.lambdaState.slice(); } public get sigma(): number[][] { return this.sigmaState.map(row => row.slice()); } public get nIter(): number { return this.nIterState; }
}
registerEstimator('ARDRegression', ARDRegression);
