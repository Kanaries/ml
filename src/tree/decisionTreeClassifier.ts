import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { BaseTreeClassifier, type TreeClassifierProps } from './baseTreeClassifier';

export type { IDTree } from './treeBuilder';
export type DecisionTreeProps = TreeClassifierProps;

/** CART classification tree: every split is the best threshold of the examined features. */
export class DecisionTreeClassifier extends BaseTreeClassifier {
    public constructor(props: ParamsInput<DecisionTreeProps> = {}) {
        super(resolveProps(DecisionTreeClassifier, new.target, props));
    }

    protected get splitter(): 'best' {
        return 'best';
    }
}
registerEstimator('DecisionTreeClassifier', DecisionTreeClassifier);
