import { InvalidParameterError } from '../base/errors';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { warnNotConverged } from '../base/warnings';
import { LinearRegressorBase } from '../linear/linearModel';
import { createRandomGenerator } from '../utils/random';
import { denseBlock, solveRegressionDual } from './dualCoordinateDescent';
import { LINEAR_SVM_ADVICE, validateLinearSVMParams } from './linearSVC';

export interface LinearSVRProps {
    /** Errors up to this size cost nothing. */
    epsilon?: number;
    /** Inverse strength of the L2 penalty. */
    C?: number;
    /** `epsilonInsensitive` (default) or `squaredEpsilonInsensitive`. */
    loss?: 'epsilonInsensitive' | 'squaredEpsilonInsensitive';
    fitIntercept?: boolean;
    /**
     * Value of the constant feature whose weight is the intercept. The
     * intercept is part of the penalty; a larger value makes that part smaller.
     */
    interceptScaling?: number;
    maxIter?: number;
    tol?: number;
    randomState?: number;
}

/**
 * Linear support vector regression. Solved by dual coordinate descent, the
 * algorithm of LIBLINEAR, for the same objective as scikit-learn's LinearSVR.
 */
export class LinearSVR extends LinearRegressorBase {
    private epsilon: number;
    private C: number;
    private loss: 'epsilonInsensitive' | 'squaredEpsilonInsensitive';
    private fitIntercept: boolean;
    private interceptScaling: number;
    private maxIter: number;
    private tol: number;
    private randomState?: number;
    private nIterState = 0;

    constructor(props: ParamsInput<LinearSVRProps> = {}) {
        super();
        props = resolveProps(LinearSVR, new.target, props);
        const {
            epsilon = 0, C = 1, loss = 'epsilonInsensitive', fitIntercept = true, interceptScaling = 1,
            maxIter = 1000, tol = 1e-4, randomState,
        } = props;
        validateLinearSVMParams({ C, interceptScaling, maxIter, tol });
        if (!Number.isFinite(epsilon) || epsilon < 0) throw new InvalidParameterError('epsilon must be a finite number >= 0');
        if (loss !== 'epsilonInsensitive' && loss !== 'squaredEpsilonInsensitive') {
            throw new InvalidParameterError(`loss must be 'epsilonInsensitive' or 'squaredEpsilonInsensitive', got ${String(loss)}`);
        }
        this.epsilon = epsilon;
        this.C = C;
        this.loss = loss;
        this.fitIntercept = fitIntercept;
        this.interceptScaling = interceptScaling;
        this.maxIter = maxIter;
        this.tol = tol;
        this.randomState = randomState;
    }

    public getParams(): Params {
        return {
            epsilon: this.epsilon,
            C: this.C,
            loss: this.loss,
            fitIntercept: this.fitIntercept,
            interceptScaling: this.interceptScaling,
            maxIter: this.maxIter,
            tol: this.tol,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        const p = X[0].length;
        const { weights, nIter, converged } = solveRegressionDual({
            data: denseBlock(X, this.fitIntercept ? this.interceptScaling : null),
            y,
            C: Float64Array.from(y, (_, i) => this.C * (sampleWeight ? sampleWeight[i] : 1)),
            epsilon: this.epsilon,
            squared: this.loss === 'squaredEpsilonInsensitive',
            maxIter: this.maxIter,
            tol: this.tol,
            random: createRandomGenerator(this.randomState),
        });
        if (!converged) warnNotConverged(this, this.maxIter, LINEAR_SVM_ADVICE);
        this.nIterState = nIter;
        this.coefState = Array.from(weights.subarray(0, p));
        this.intercept = this.fitIntercept ? weights[p] * this.interceptScaling : 0;
    }

    /** Passes over the data in the last fit. */
    public get nIter(): number {
        return this.nIterState;
    }
}
registerEstimator('LinearSVR', LinearSVR, {
    removed: { learningRate: 'it had no effect.' },
});
