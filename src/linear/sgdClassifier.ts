import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { warnNotConverged } from '../base/warnings';
import { createRandomGenerator } from '../utils/random';
import {
    ClassificationLossName,
    SGDLearningRate,
    SGDPenalty,
    getClassificationLoss,
    plainSGD,
    validatePenalty,
    validateSchedule,
} from './sgdBase';
import { LinearClassifierBase } from './linearModel';

export interface SGDClassifierProps {
    loss?: ClassificationLossName;
    penalty?: SGDPenalty;
    alpha?: number;
    l1Ratio?: number;
    fitIntercept?: boolean;
    maxIter?: number;
    tol?: number | null;
    shuffle?: boolean;
    randomState?: number;
    learningRate?: SGDLearningRate;
    eta0?: number;
    powerT?: number;
    nIterNoChange?: number;
}

/**
 * Linear classifier trained with plain (non-averaged) stochastic gradient
 * descent, mirroring scikit-learn's `SGDClassifier`.
 *
 * Binary problems fit a single weight vector; multiclass problems are handled
 * one-vs-rest (one binary SGD per class, prediction by argmax of the decision
 * values). `predictProba` is available only for `loss='logLoss'` and
 * `loss='modifiedHuber'` (the sklearn rule); other losses throw.
 */
export class SGDClassifier extends LinearClassifierBase {
    protected loss: ClassificationLossName;
    protected penalty: SGDPenalty;
    protected alpha: number;
    protected l1Ratio: number;
    protected fitIntercept: boolean;
    protected maxIter: number;
    protected tol: number | null;
    protected shuffle: boolean;
    protected randomState?: number;
    protected learningRate: SGDLearningRate;
    protected eta0: number;
    protected powerT: number;
    protected nIterNoChange: number;

    /** Epochs run by the slowest-converging binary problem. */
    protected nIter: number;

    constructor(props: ParamsInput<SGDClassifierProps> = {}) {
        super();
        props = resolveProps(SGDClassifier, new.target, props);
        this.loss = props.loss ?? 'hinge';
        if (this.loss !== 'logLoss' && this.loss !== 'modifiedHuber') {
            // sklearn's available_if semantics: for margin losses the
            // predictProba CAPABILITY is absent (typeof === 'undefined'), so
            // meta-estimators (calibration, OvR, stacking, soft voting) fall
            // back to decisionFunction instead of calling a throwing method.
            // Non-enumerable -> invisible to serialization and setParams.
            Object.defineProperty(this, 'predictProba', {
                value: undefined,
                enumerable: false,
                writable: true,
                configurable: true,
            });
        }
        this.penalty = validatePenalty(props.penalty === undefined ? 'l2' : props.penalty);
        this.alpha = props.alpha ?? 1e-4;
        this.l1Ratio = props.l1Ratio ?? 0.15;
        this.fitIntercept = props.fitIntercept ?? true;
        this.maxIter = props.maxIter ?? 1000;
        this.tol = props.tol === undefined ? 1e-3 : props.tol;
        this.shuffle = props.shuffle ?? true;
        this.randomState = props.randomState;
        this.learningRate = props.learningRate ?? 'optimal';
        this.eta0 = props.eta0 ?? 0;
        this.powerT = props.powerT ?? 0.5;
        this.nIterNoChange = props.nIterNoChange ?? 5;
        this.nIter = 0;
    }

    public getParams(): Params {
        return {
            loss: this.loss,
            penalty: this.penalty,
            alpha: this.alpha,
            l1Ratio: this.l1Ratio,
            fitIntercept: this.fitIntercept,
            maxIter: this.maxIter,
            tol: this.tol,
            shuffle: this.shuffle,
            randomState: this.randomState,
            learningRate: this.learningRate,
            eta0: this.eta0,
            powerT: this.powerT,
            nIterNoChange: this.nIterNoChange,
        };
    }

    public fit(trainX: number[][], trainY: number[], sampleWeight?: number[]): void {
        getClassificationLoss(this.loss); // validate the loss name up front
        validateSchedule(this.learningRate, this.eta0, this.alpha);
        const { classes, positives } = this.startFit(trainY);
        const rand = createRandomGenerator(this.randomState);
        this.classes = classes;
        this.weights = [];
        this.biases = [];
        this.nIter = 0;
        for (const positive of positives) {
            const yBin = trainY.map(v => (v === positive ? 1 : -1));
            const { weights, intercept, nIter } = plainSGD({
                X: trainX,
                y: yBin,
                loss: getClassificationLoss(this.loss),
                penalty: this.penalty,
                alpha: this.alpha,
                l1Ratio: this.l1Ratio,
                fitIntercept: this.fitIntercept,
                maxIter: this.maxIter,
                tol: this.tol,
                shuffle: this.shuffle,
                rand,
                learningRate: this.learningRate,
                eta0: this.eta0,
                powerT: this.powerT,
                nIterNoChange: this.nIterNoChange,
                sampleWeight,
            });
            this.weights.push(weights);
            this.biases.push(intercept);
            this.nIter = Math.max(this.nIter, nIter);
        }
        if (this.tol !== null && this.nIter === this.maxIter) {
            warnNotConverged(this, this.maxIter, 'increase maxIter or tol, or scale the features.');
        }
    }

    /**
     * Class-membership probabilities, columns ordered by sorted `classes`.
     * Only supported for `loss='logLoss'` (sigmoid of the decision value,
     * one-vs-rest normalized for multiclass) and `loss='modifiedHuber'`
     * ((clip(d, -1, 1) + 1) / 2, normalized; uniform when every class gives
     * zero) — the same rule scikit-learn applies.
     */
    public predictProba(testX: number[][]): number[][] {
        if (this.loss !== 'logLoss' && this.loss !== 'modifiedHuber') {
            throw new Error('predictProba is only supported for loss=\'logLoss\' or loss=\'modifiedHuber\' ' +
                `(got loss='${this.loss}')`);
        }
        const toProb = this.loss === 'logLoss'
            ? (s: number) => 1 / (1 + Math.exp(-s))
            : (s: number) => (Math.min(1, Math.max(-1, s)) + 1) / 2;
        const nClasses = this.classes.length;
        return this.decisionFunction(testX).map(score => {
            if (!Array.isArray(score)) return [1 - toProb(score), toProb(score)];
            const probs = score.map(toProb);
            const sum = probs.reduce((total, p) => total + p, 0);
            // every one-vs-rest vote can be zero with modifiedHuber
            return sum === 0 ? new Array<number>(nClasses).fill(1 / nClasses) : probs.map(p => p / sum);
        });
    }

    /** Fitted weights, one row per class (a single row for binary problems). */
    public getCoef(): number[][] {
        return this.weights.map(row => row.slice());
    }

    public getIntercept(): number[] {
        return this.biases.slice();
    }

    /** Epochs run by the slowest-converging one-vs-rest problem. */
    public getNIter(): number {
        return this.nIter;
    }
}
registerEstimator('SGDClassifier', SGDClassifier);
