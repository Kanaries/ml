import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { warnNotConverged } from '../base/warnings';
import { centeredIntercept, centerProblem, coordinateDescent, LinearRegressorBase, ridgeLeastSquares } from './linearModel';

export interface ElasticNetProps {
    alpha?: number;
    /** 0 is a pure L2 penalty, 1 a pure L1 penalty. */
    l1Ratio?: number;
    fitIntercept?: boolean;
    maxIter?: number;
    /** Stop when no coefficient changes by this much in one pass. */
    tol?: number;
}

/**
 * Minimizes `|y - Xw|^2 / (2n) + alpha l1Ratio |w|_1 + alpha (1 - l1Ratio) / 2 |w|^2`,
 * the objective of scikit-learn's ElasticNet. The base class of LassoRegression.
 */
export abstract class ElasticNetBase extends LinearRegressorBase {
    protected alpha: number;
    protected fitIntercept: boolean;
    protected maxIter: number;
    protected tol: number;
    private nIterState = 0;

    constructor({ alpha = 1, fitIntercept = true, maxIter = 1000, tol = 1e-6 }: Omit<ElasticNetProps, 'l1Ratio'>) {
        super();
        if (!Number.isFinite(alpha) || alpha < 0) {
            throw new InvalidParameterError('alpha must be a finite number >= 0');
        }
        if (!Number.isInteger(maxIter) || maxIter <= 0) {
            throw new InvalidParameterError('maxIter must be an integer > 0');
        }
        if (!Number.isFinite(tol) || tol <= 0) {
            throw new InvalidParameterError('tol must be a finite number > 0');
        }
        this.alpha = alpha;
        this.fitIntercept = fitIntercept;
        this.maxIter = maxIter;
        this.tol = tol;
    }

    protected fitElasticNet(l1Ratio: number, X: number[][], y: number[], sampleWeight?: number[]): void {
        const problem = centerProblem(X, y, this.fitIntercept, sampleWeight);
        const l1 = this.alpha * l1Ratio;
        const l2 = this.alpha * (1 - l1Ratio);
        if (l1 === 0) {
            this.coefState = ridgeLeastSquares(problem, l2 * problem.totalWeight);
            this.nIterState = 1;
        } else {
            const { coef, nIter, converged } = coordinateDescent(problem, l1, l2, this.maxIter, this.tol);
            if (!converged) warnNotConverged(this, this.maxIter, 'increase maxIter or tol, or scale the features.');
            this.coefState = coef;
            this.nIterState = nIter;
        }
        this.intercept = centeredIntercept(problem, this.coefState);
    }

    /** Passes over the features in the last fit. */
    public get nIter(): number {
        return this.nIterState;
    }
}

export class ElasticNet extends ElasticNetBase {
    private l1Ratio: number;

    constructor(props: ParamsInput<ElasticNetProps> = {}) {
        props = resolveProps(ElasticNet, new.target, props);
        super(props);
        const { l1Ratio = 0.5 } = props;
        if (!Number.isFinite(l1Ratio) || l1Ratio < 0 || l1Ratio > 1) {
            throw new InvalidParameterError('l1Ratio must be a finite number between 0 and 1');
        }
        this.l1Ratio = l1Ratio;
    }

    public getParams(): Params {
        return {
            alpha: this.alpha,
            l1Ratio: this.l1Ratio,
            fitIntercept: this.fitIntercept,
            maxIter: this.maxIter,
            tol: this.tol,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        this.fitElasticNet(this.l1Ratio, X, y, sampleWeight);
    }
}
registerEstimator('ElasticNet', ElasticNet);
