import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { BaseTreeRegressor, type TreeRegressorProps } from './baseTreeRegressor';

export type DecisionTreeRegressorProps = TreeRegressorProps;

/** CART regression tree minimizing the squared error. */
export class DecisionTreeRegressor extends BaseTreeRegressor {
    public constructor(props: ParamsInput<DecisionTreeRegressorProps> = {}) {
        super(resolveProps(DecisionTreeRegressor, new.target, props));
    }

    protected get splitter(): 'best' {
        return 'best';
    }
}
registerEstimator('DecisionTreeRegressor', DecisionTreeRegressor);
