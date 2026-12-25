import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { DecisionTreeRegressor } from '../tree';
import { BaseForestRegressor, type ForestRegressorProps } from './baseForest';

export type RandomForestRegressorProps = ForestRegressorProps;

/** Bagged decision trees that examine a random subset of features at every split. */
export class RandomForestRegressor extends BaseForestRegressor {
    constructor(props: ParamsInput<RandomForestRegressorProps> = {}) {
        super(resolveProps(RandomForestRegressor, new.target, props));
    }

    protected createTree(props: ConstructorParameters<typeof DecisionTreeRegressor>[0]): DecisionTreeRegressor {
        return new DecisionTreeRegressor(props);
    }
}
registerEstimator('RandomForestRegressor', RandomForestRegressor);
