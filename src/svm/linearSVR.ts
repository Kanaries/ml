import { InvalidParameterError } from '../base/errors';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { SOLVER_ADVICE, warnNotConverged } from '../base/warnings';
import { LinearRegressorBase } from '../linear/linearModel';
import { createRandomGenerator } from '../utils/random';
import { denseBlock, solveRegressionDual } from './dualCoordinateDescent';
import { solveSquaredPrimal } from './primalNewton';
import { validateLinearSVMParams } from './linearSVC';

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
 * Linear support vector regression, for the objective of scikit-learn's
 * LinearSVR and with the choice of solver of LinearSVC.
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
        const data = denseBlock(X, this.fitIntercept ? this.interceptScaling : null);
        const C = Float64Array.from(y, (_, i) => this.C * (sampleWeight ? sampleWeight[i] : 1));
        const squared = this.loss === 'squaredEpsilonInsensitive';
        const { epsilon, maxIter, tol } = this;
        const violation = (i: number, score: number) => {
            const error = score - y[i];
            return Math.abs(error) <= epsilon ? 0 : error - Math.sign(error) * epsilon;
        };
        const { weights, nIter, converged } = squared && X.length >= p
            ? solveSquaredPrimal({ data, C, violation, maxIter, tol })
            : solveRegressionDual({ data, y, C, epsilon, squared, maxIter, tol, random: createRandomGenerator(this.randomState) });
        if (!converged) warnNotConverged(this, this.maxIter, SOLVER_ADVICE);
        this.nIterState = nIter;
        this.coefState = Array.from(weights.subarray(0, p));
        this.intercept = this.fitIntercept ? weights[p] * this.interceptScaling : 0;
    }

    /** Iterations of the solver in the last fit. */
    public get nIter(): number {
        return this.nIterState;
    }
}
registerEstimator('LinearSVR', LinearSVR, {
    removed: { learningRate: 'it had no effect.' },
});
