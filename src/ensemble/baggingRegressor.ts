import { InvalidParameterError } from '../base/errors';
import { BaseEstimator, RegressorBase } from '../base';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { DecisionTreeRegressor } from '../tree';
import { createRandomGenerator } from '../utils';
import { resolveSubsetSize, SubsetSizeOption } from '../utils/paramResolvers';
import { drawRows } from './bagging';

interface RegressorLike extends BaseEstimator {
    fit(X: number[][], y: number[]): void;
    predict(X: number[][]): number[];
}

export interface BaggingRegressorProps {
    estimator?: RegressorLike;
    nEstimators?: number;
    maxSamples?: SubsetSizeOption;
    bootstrap?: boolean;
    randomState?: number;
}

export class BaggingRegressor extends RegressorBase {
    private estimator?: RegressorLike;
    private nEstimators: number;
    private maxSamples?: SubsetSizeOption;
    private bootstrap: boolean;
    private randomState?: number;
    private estimators: RegressorLike[];

    constructor(props: ParamsInput<BaggingRegressorProps> = {}) {
        super();
        props = resolveProps(BaggingRegressor, new.target, props);
        const { estimator, nEstimators = 10, maxSamples, bootstrap = true, randomState } = props;
        this.estimator = estimator;
        this.nEstimators = nEstimators;
        this.maxSamples = maxSamples;
        this.bootstrap = bootstrap;
        this.randomState = randomState;
        this.estimators = [];
    }

    public getParams(): Params {
        return {
            estimator: this.estimator,
            nEstimators: this.nEstimators,
            maxSamples: this.maxSamples,
            bootstrap: this.bootstrap,
            randomState: this.randomState,
        };
    }

    public fit(X: number[][], y: number[], sampleWeight?: number[]): void {
        if (!Number.isInteger(this.nEstimators) || this.nEstimators < 1) throw new InvalidParameterError('nEstimators must be a positive integer');
        const count = resolveSubsetSize(this.maxSamples, X.length, 'maxSamples');
        const random = createRandomGenerator(this.randomState);
        this.estimators = [];
        for (let n = 0; n < this.nEstimators; n++) {
            const seed = Math.floor(random() * 1e9);
            const estimator = this.estimator
                ? this.estimator.clone() as RegressorLike
                : new DecisionTreeRegressor({ randomState: seed });
            if (this.estimator && 'randomState' in estimator.getParams()) estimator.setParams({ randomState: seed });
            const selected = drawRows(X.length, count, this.bootstrap, sampleWeight, random);
            estimator.fit(selected.map(i => X[i]), selected.map(i => y[i]));
            this.estimators.push(estimator);
        }
    }

    public predict(X: number[][]): number[] {
        if (this.estimators.length === 0) throw new Error('model is not fitted');
        const rows = this.estimators.map(estimator => estimator.predict(X));
        return X.map((_, i) => rows.reduce((sum, row) => sum + row[i], 0) / rows.length);
    }
}
registerEstimator('BaggingRegressor', BaggingRegressor);
