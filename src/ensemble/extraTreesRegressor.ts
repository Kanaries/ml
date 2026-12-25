import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { ExtraTreeRegressor } from '../tree';
import { BaseForestRegressor, type ForestRegressorProps } from './baseForest';
import { definedProps } from './utils';

export type ExtraTreesRegressorProps = ForestRegressorProps;

/** Forest of extremely randomized trees; by default each tree sees every row. */
export class ExtraTreesRegressor extends BaseForestRegressor {
    constructor(props: ParamsInput<ExtraTreesRegressorProps> = {}) {
        super({ bootstrap: false, ...definedProps(resolveProps(ExtraTreesRegressor, new.target, props)) });
    }

    protected createTree(props: ConstructorParameters<typeof ExtraTreeRegressor>[0]): ExtraTreeRegressor {
        return new ExtraTreeRegressor(props);
    }
}
registerEstimator('ExtraTreesRegressor', ExtraTreesRegressor, { removed: { splitter: 'the splits are always random.' } });
