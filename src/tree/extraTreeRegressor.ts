import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { BaseTreeRegressor, type TreeRegressorProps } from './baseTreeRegressor';

export type ExtraTreeRegressorProps = TreeRegressorProps;

/** Extremely randomized regression tree: draws one random threshold per examined feature. */
export class ExtraTreeRegressor extends BaseTreeRegressor {
    public constructor(props: ParamsInput<ExtraTreeRegressorProps> = {}) {
        super(resolveProps(ExtraTreeRegressor, new.target, props));
    }

    protected get splitter(): 'random' {
        return 'random';
    }
}
registerEstimator('ExtraTreeRegressor', ExtraTreeRegressor, {
    removed: { splitter: 'the splits of this tree are always random.' },
});
