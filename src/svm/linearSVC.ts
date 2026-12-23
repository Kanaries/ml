import { InvalidParameterError } from '../base/errors';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { SOLVER_ADVICE, warnNotConverged } from '../base/warnings';
import { LinearClassifierBase } from '../linear/linearModel';
import { createRandomGenerator } from '../utils/random';
import { denseBlock, solveClassificationDual } from './dualCoordinateDescent';
import { solveSquaredPrimal } from './primalNewton';

export interface LinearSVCProps {
    /** Inverse strength of the L2 penalty. */
    C?: number;
    /** `squaredHinge` (default) or `hinge`. */
    loss?: 'squaredHinge' | 'hinge';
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

/** The checks shared by LinearSVC and LinearSVR. */
export function validateLinearSVMParams({ C, interceptScaling, maxIter, tol }: { C: number; interceptScaling: number; maxIter: number; tol: number }): void {
    if (!Number.isFinite(C) || C <= 0) throw new InvalidParameterError('C must be a finite number > 0');
    if (!Number.isFinite(interceptScaling) || interceptScaling <= 0) throw new InvalidParameterError('interceptScaling must be a finite number > 0');
    if (!Number.isInteger(maxIter) || maxIter < 1) throw new InvalidParameterError('maxIter must be a positive integer');
    if (!Number.isFinite(tol) || tol <= 0) throw new InvalidParameterError('tol must be a finite number > 0');
}

/**
 * Linear support vector classifier, one-vs-rest for more than two classes.
 * The objective is that of scikit-learn's LinearSVC. As there, the squared loss
 * is minimized directly when there are at least as many samples as features;
 * otherwise the dual problem is solved by coordinate descent, as in LIBLINEAR.
 */
export class LinearSVC extends LinearClassifierBase {
    private C: number;
    private loss: 'squaredHinge' | 'hinge';
    private fitIntercept: boolean;
    private interceptScaling: number;
    private maxIter: number;
    private tol: number;
    private randomState?: number;
    private nIterState = 0;

    constructor(props: ParamsInput<LinearSVCProps> = {}) {
        super();
        props = resolveProps(LinearSVC, new.target, props);
        const { C = 1, loss = 'squaredHinge', fitIntercept = true, interceptScaling = 1, maxIter = 1000, tol = 1e-4, randomState } = props;
        validateLinearSVMParams({ C, interceptScaling, maxIter, tol });
        if (loss !== 'squaredHinge' && loss !== 'hinge') {
            throw new InvalidParameterError(`loss must be 'squaredHinge' or 'hinge', got ${String(loss)}`);
        }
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
        const { classes, positives } = this.startFit(y);
        const p = X[0].length;
        const data = denseBlock(X, this.fitIntercept ? this.interceptScaling : null);
        const C = Float64Array.from(y, (_, i) => this.C * (sampleWeight ? sampleWeight[i] : 1));
        const random = createRandomGenerator(this.randomState);
        const squared = this.loss === 'squaredHinge';
        const { maxIter, tol } = this;
        const solutions = positives.map(positive => {
            const signs = y.map(label => (label === positive ? 1 : -1));
            // (1 - sign * score)^2 = (score - sign)^2
            const violation = (i: number, score: number) => (signs[i] * score < 1 ? score - signs[i] : 0);
            return squared && X.length >= p
                ? solveSquaredPrimal({ data, C, violation, maxIter, tol })
                : solveClassificationDual({ data, C, random, y: signs, squared, maxIter, tol });
        });
        if (solutions.some(solution => !solution.converged)) warnNotConverged(this, this.maxIter, SOLVER_ADVICE);
        this.classes = classes;
        this.nIterState = Math.max(...solutions.map(solution => solution.nIter));
        this.weights = solutions.map(({ weights }) => Array.from(weights.subarray(0, p)));
        this.biases = solutions.map(({ weights }) => this.fitIntercept ? weights[p] * this.interceptScaling : 0);
    }

    /** Iterations of the solver in the last fit. */
    public get nIter(): number {
        return this.nIterState;
    }
}
registerEstimator('LinearSVC', LinearSVC, {
    removed: { learningRate: 'it had no effect.' },
});
