import { InvalidInputError, InvalidParameterError } from '../base/errors';
import { RegressorBase } from '../base';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { averageImportances, DecisionTreeRegressor } from '../tree';
import { createRandomGenerator } from '../utils';
import { mean } from '../utils/stat';

export interface GradientBoostingRegressorProps {
    nEstimators?: number;
    learningRate?: number;
    /** Largest depth of a tree, 3 by default; `null` for no limit. */
    maxDepth?: number | null;
    minSamplesSplit?: number;
    subsample?: number;
    maxFeatures?: number | 'sqrt' | 'log2';
    randomState?: number;
}

/**
 * Gradient boosting with squared-error loss, following sklearn's
 * GradientBoostingRegressor: F_0 = mean(y), then each round fits a
 * regression tree to the residuals y - F and updates
 * F += learning_rate * tree(x). subsample < 1 draws rows without
 * replacement per round (stochastic gradient boosting); trees are still
 * used to update F over all samples.
 */
export class GradientBoostingRegressor extends RegressorBase {
    private nEstimators: number;
    private learningRate: number;
    private maxDepth: number;
    private minSamplesSplit: number;
    private subsample: number;
    private maxFeatures?: number | 'sqrt' | 'log2';
    private randomState?: number;
    private estimators: DecisionTreeRegressor[];
    private initPrediction: number;
    private fitted: boolean;

    constructor(props: ParamsInput<GradientBoostingRegressorProps> = {}) {
        super();
        props = resolveProps(GradientBoostingRegressor, new.target, props);
        this.nEstimators = props.nEstimators ?? 100;
        this.learningRate = props.learningRate ?? 0.1;
        this.maxDepth = props.maxDepth === undefined ? 3 : props.maxDepth ?? Infinity;
        this.minSamplesSplit = props.minSamplesSplit ?? 2;
        this.subsample = props.subsample ?? 1.0;
        this.maxFeatures = props.maxFeatures;
        this.randomState = props.randomState;
        this.estimators = [];
        this.initPrediction = 0;
        this.fitted = false;
        if (!Number.isInteger(this.nEstimators) || this.nEstimators < 1) {
            throw new InvalidParameterError('nEstimators must be a positive integer');
        }
        if (!Number.isFinite(this.learningRate) || this.learningRate <= 0) {
            throw new InvalidParameterError('learningRate must be a positive finite number');
        }
        if (!(this.subsample > 0 && this.subsample <= 1)) {
            throw new InvalidParameterError('subsample must be in (0, 1]');
        }
        if (!(Number.isInteger(this.maxDepth) || this.maxDepth === Infinity) || this.maxDepth < 1) {
            throw new InvalidParameterError('maxDepth must be null or an integer >= 1');
        }
        if (!Number.isInteger(this.minSamplesSplit) || this.minSamplesSplit < 2) {
            throw new InvalidParameterError('minSamplesSplit must be an integer >= 2');
        }
    }

    public getParams(): Params {
        return {
            nEstimators: this.nEstimators,
            learningRate: this.learningRate,
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            subsample: this.subsample,
            maxFeatures: this.maxFeatures,
            randomState: this.randomState,
        };
    }

    public fit(trainX: number[][], trainY: number[]): void {
        if (trainX.length === 0 || trainY.length === 0) {
            throw new InvalidInputError('X and y must be non-empty');
        }
        if (trainX.length !== trainY.length) {
            throw new InvalidInputError('X and y must have the same length');
        }
        const n = trainX.length;
        const random = createRandomGenerator(this.randomState);
        this.initPrediction = mean(trainY);
        this.estimators = [];
        const F = new Array(n).fill(this.initPrediction);
        const subsampleSize = Math.max(1, Math.floor(this.subsample * n));

        for (let m = 0; m < this.nEstimators; m++) {
            const residuals = trainY.map((y, i) => y - F[i]);
            const tree = new DecisionTreeRegressor({
                maxDepth: this.maxDepth,
                minSamplesSplit: this.minSamplesSplit,
                maxFeatures: this.maxFeatures,
                randomState: Math.floor(random() * 1_000_000_000),
            });
            if (subsampleSize < n) {
                // sample rows without replacement (partial Fisher-Yates)
                const indices = Array.from({ length: n }, (_, i) => i);
                for (let i = 0; i < subsampleSize; i++) {
                    const j = i + Math.floor(random() * (n - i));
                    [indices[i], indices[j]] = [indices[j], indices[i]];
                }
                const rows = indices.slice(0, subsampleSize);
                tree.fit(rows.map(i => trainX[i]), rows.map(i => residuals[i]));
            } else {
                tree.fit(trainX, residuals);
            }
            const update = tree.predict(trainX);
            for (let i = 0; i < n; i++) {
                F[i] += this.learningRate * update[i];
            }
            this.estimators.push(tree);
        }
        this.fitted = true;
    }

    public predict(testX: number[][]): number[] {
        if (!this.fitted) {
            throw new Error('model is not fitted');
        }
        const result = new Array(testX.length).fill(this.initPrediction);
        for (const tree of this.estimators) {
            const pred = tree.predict(testX);
            for (let i = 0; i < result.length; i++) {
                result[i] += this.learningRate * pred[i];
            }
        }
        return result;
    }
    public get featureImportances(): number[] {
        if (!this.fitted) throw new Error('model is not fitted');
        return averageImportances(this.estimators.map(tree => tree.getRawFeatureImportances()));
    }
}
registerEstimator('GradientBoostingRegressor', GradientBoostingRegressor);
