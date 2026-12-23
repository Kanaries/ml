import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { warnNotConverged } from '../base/warnings';
import { minimizeLBFGS } from '../utils/lbfgs';
import { LinearClassifierBase } from './linearModel';

export interface LogisticRegressionProps {
    /** Inverse strength of the L2 penalty; `null` removes the penalty. */
    C?: number | null;
    /** Stop when no component of the gradient of the mean loss is larger than this. */
    tol?: number;
    maxIter?: number;
    fitIntercept?: boolean;
}

/**
 * Logistic regression, multinomial for more than two classes, fitted with
 * L-BFGS. Minimizes `sum(log loss) + |w|^2 / (2C)`, the objective of
 * scikit-learn; the intercept is not penalized.
 */
export class LogisticRegression extends LinearClassifierBase {
    private C: number | null;
    private tol: number;
    private maxIter: number;
    private fitIntercept: boolean;
    private nIterState = 0;

    constructor(props: ParamsInput<LogisticRegressionProps> = {}) {
        super();
        props = resolveProps(LogisticRegression, new.target, props);
        const { C = 1, tol = 1e-4, maxIter = 100, fitIntercept = true } = props;
        if (C !== null && (!Number.isFinite(C) || C <= 0)) {
            throw new InvalidParameterError('C must be null or a finite number > 0');
        }
        if (!Number.isFinite(tol) || tol <= 0) {
            throw new InvalidParameterError('tol must be a finite number > 0');
        }
        if (!Number.isInteger(maxIter) || maxIter < 1) {
            throw new InvalidParameterError('maxIter must be a positive integer');
        }
        this.C = C;
        this.tol = tol;
        this.maxIter = maxIter;
        this.fitIntercept = fitIntercept;
    }

    public getParams(): Params {
        return { C: this.C, tol: this.tol, maxIter: this.maxIter, fitIntercept: this.fitIntercept };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const { classes, positives } = this.startFit(y);
        const n = X.length;
        const p = X[0].length;
        const nScores = positives.length;
        const size = p + 1; // weights of one score, then its intercept

        let totalWeight = 0;
        for (let i = 0; i < n; i++) totalWeight += sampleWeight ? sampleWeight[i] : 1;
        const share = Float64Array.from(X, (_, i) => (sampleWeight ? sampleWeight[i] : 1) / totalWeight);
        const penalty = this.C === null ? 0 : 1 / (this.C * totalWeight);

        // Solve in shifted and scaled coordinates. The optimum is the same,
        // because the penalty is written in the original ones, but features on
        // different scales no longer slow the solver down.
        const offset = new Float64Array(p);
        if (this.fitIntercept) for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) offset[j] += share[i] * X[i][j];
        const scale = new Float64Array(p);
        for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) scale[j] += share[i] * (X[i][j] - offset[j]) ** 2;
        for (let j = 0; j < p; j++) {
            // a constant column only repeats the intercept; what is left of it is rounding
            const constant = scale[j] <= (n * Number.EPSILON * offset[j]) ** 2;
            scale[j] = constant && this.fitIntercept ? 0 : 1 / (Math.sqrt(scale[j] / 4 + penalty) || 1);
        }
        const Z = new Float64Array(n * p);
        for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) Z[i * p + j] = (X[i][j] - offset[j]) * scale[j];

        const target = y.map(label => positives.indexOf(label));
        const scores = new Float64Array(nScores);
        const objective = (parameters: Float64Array, gradient: Float64Array): number => {
            gradient.fill(0);
            let loss = 0;
            for (let i = 0; i < n; i++) {
                for (let k = 0; k < nScores; k++) {
                    let score = parameters[k * size + p];
                    for (let j = 0; j < p; j++) score += parameters[k * size + j] * Z[i * p + j];
                    scores[k] = score;
                }
                const reference = nScores === 1 ? Math.max(scores[0], 0) : scores.reduce((a, b) => Math.max(a, b));
                // Two classes: the other class has a constant score of 0.
                let total = nScores === 1 ? Math.exp(-reference) : 0;
                for (let k = 0; k < nScores; k++) total += Math.exp(scores[k] - reference);
                loss += share[i] * (reference + Math.log(total) - (target[i] < 0 ? 0 : scores[target[i]]));
                for (let k = 0; k < nScores; k++) {
                    const slope = share[i] * (Math.exp(scores[k] - reference) / total - (k === target[i] ? 1 : 0));
                    for (let j = 0; j < p; j++) gradient[k * size + j] += slope * Z[i * p + j];
                    if (this.fitIntercept) gradient[k * size + p] += slope;
                }
            }
            for (let k = 0; k < nScores; k++) {
                for (let j = 0; j < p; j++) {
                    const strength = penalty * scale[j] * scale[j];
                    const weight = parameters[k * size + j];
                    loss += 0.5 * strength * weight * weight;
                    gradient[k * size + j] += strength * weight;
                }
            }
            return loss;
        };

        const { x, nIter, converged } = minimizeLBFGS(objective, new Float64Array(nScores * size), { maxIter: this.maxIter, tol: this.tol });
        if (!converged) warnNotConverged(this, this.maxIter, 'increase maxIter or tol, or use a smaller C.');
        this.classes = classes;
        this.nIterState = nIter;
        this.weights = positives.map((_, k) => Array.from(scale, (factor, j) => x[k * size + j] * factor));
        this.biases = this.weights.map((weights, k) => weights.reduce((total, weight, j) => total - weight * offset[j], x[k * size + p]));
    }

    public predictProba(X: number[][]): number[][] {
        const scores = this.decisionFunction(X);
        return scores.map(score => {
            if (!Array.isArray(score)) return [1 / (1 + Math.exp(score)), 1 / (1 + Math.exp(-score))];
            const largest = Math.max(...score);
            const exponentials = score.map(value => Math.exp(value - largest));
            const total = exponentials.reduce((sum, value) => sum + value, 0);
            return exponentials.map(value => value / total);
        });
    }

    /** L-BFGS iterations in the last fit. */
    public get nIter(): number {
        return this.nIterState;
    }
}
registerEstimator('LogisticRegression', LogisticRegression, {
    removed: { learningRate: 'the L-BFGS solver chooses its own step size.' },
});
