import { InvalidInputError } from '../base/errors';
import { RegressorBase } from '../base';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { validateEnsembleSize, validateLearningRate } from './utils';
import { DecisionTreeRegressor } from '../tree/decisionTreeRegressor';
import { weightedImportances } from '../tree/featureImportances';
import { createRandomGenerator } from '../utils';

function weightedSampleIndices(weights: number[], size: number, random: () => number): number[] {
    const cumulative: number[] = [];
    let sum = 0;
    for (const w of weights) {
        sum += w;
        cumulative.push(sum);
    }
    const result: number[] = [];
    for (let i = 0; i < size; i++) {
        const r = random() * sum;
        // first position whose cumulative weight reaches r
        let low = 0;
        let high = cumulative.length - 1;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (r > cumulative[middle]) low = middle + 1;
            else high = middle;
        }
        result.push(low);
    }
    return result;
}

export interface AdaBoostRegressorProps {
    estimator?: DecisionTreeRegressor;
    nEstimators?: number;
    learningRate?: number;
    randomState?: number;
}

/**
 * AdaBoost.R2 (Drucker, 1997), matching sklearn's AdaBoostRegressor with
 * linear loss: weighted resampling per round, weighted-median prediction.
 */
export class AdaBoostRegressor extends RegressorBase {
    private estimator: DecisionTreeRegressor;
    private nEstimators: number;
    private learningRate: number;
    private randomState?: number;
    private estimators: DecisionTreeRegressor[] = [];
    private estimatorWeights: number[] = [];

    constructor(props: ParamsInput<AdaBoostRegressorProps> = {}) {
        super();
        props = resolveProps(AdaBoostRegressor, new.target, props);
        const estimator = props.estimator ?? new DecisionTreeRegressor({ maxDepth: 3 });
        const nEstimators = props.nEstimators ?? 50;
        const learningRate = props.learningRate ?? 1.0;
        this.estimator = estimator;
        validateEnsembleSize(nEstimators);
        validateLearningRate(learningRate);
        this.nEstimators = nEstimators;
        this.learningRate = learningRate;
        this.randomState = props.randomState;
    }

    public getParams(): Params {
        // the nested estimator instance is returned as-is (clone() and the
        // serialization codec handle BaseEstimator values natively)
        return {
            estimator: this.estimator,
            nEstimators: this.nEstimators,
            learningRate: this.learningRate,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[]): void {
        if (X.length === 0) return;
        if (X.length !== y.length) {
            throw new InvalidInputError('X and y must have the same length');
        }

        const random = createRandomGenerator(this.randomState);
        const nSamples = X.length;
        let sampleWeights = new Array(nSamples).fill(1 / nSamples);
        this.estimators = [];
        this.estimatorWeights = [];

        for (let m = 0; m < this.nEstimators; m++) {
            const indices = weightedSampleIndices(sampleWeights, nSamples, random);
            const sampleX = indices.map(i => X[i]);
            const sampleY = indices.map(i => y[i]);
            const est = this.estimator.clone().setParams({ randomState: Math.floor(random() * 1_000_000_000) });
            est.fit(sampleX, sampleY);
            const pred = est.predict(X);
            const errors = pred.map((p, i) => Math.abs(p - y[i]));
            const maxErr = errors.reduce((largest, error) => Math.max(largest, error), 0);
            if (maxErr === 0) {
                // perfect fit: keep the estimator and stop boosting
                this.estimators.push(est);
                this.estimatorWeights.push(1);
                break;
            }
            const r = errors.map(e => e / maxErr);
            let weightedErr = 0;
            for (let i = 0; i < nSamples; i++) {
                weightedErr += sampleWeights[i] * r[i];
            }
            if (weightedErr >= 0.5) {
                // never leave the ensemble empty (sklearn keeps the first estimator)
                if (this.estimators.length === 0) {
                    this.estimators.push(est);
                    this.estimatorWeights.push(1);
                }
                break;
            }
            const beta = weightedErr / (1 - weightedErr);
            for (let i = 0; i < nSamples; i++) {
                sampleWeights[i] *= Math.pow(beta, (1 - r[i]) * this.learningRate);
            }
            const sumW = sampleWeights.reduce((a, b) => a + b, 0);
            if (sumW === 0) {
                break;
            }
            sampleWeights = sampleWeights.map(w => w / sumW);
            const estWeight = this.learningRate * Math.log(1 / beta);
            this.estimators.push(est);
            this.estimatorWeights.push(estWeight);
        }
    }

    public predict(X: number[][]): number[] {
        if (this.estimators.length === 0) return new Array(X.length).fill(0);
        const allPreds = this.estimators.map(est => est.predict(X));
        const totalWeight = this.estimatorWeights.reduce((a, b) => a + b, 0);
        return X.map((_, i) => {
            // weighted median of the estimators' predictions
            const pairs = this.estimators
                .map((_, m) => ({ pred: allPreds[m][i], weight: this.estimatorWeights[m] }))
                .sort((a, b) => a.pred - b.pred);
            let cum = 0;
            for (const pair of pairs) {
                cum += pair.weight;
                if (cum >= totalWeight / 2) {
                    return pair.pred;
                }
            }
            return pairs[pairs.length - 1].pred;
        });
    }
    public get featureImportances(): number[] {
        if (this.estimators.length === 0) throw new Error('model is not fitted');
        return weightedImportances(
            this.estimators.map(tree => tree.featureImportances),
            this.estimatorWeights,
        );
    }
}
registerEstimator('AdaBoostRegressor', AdaBoostRegressor);
