import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { DecisionTreeClassifier } from '../tree';
import { BaseForestClassifier, type ForestClassifierProps } from './baseForest';

export type RandomForestClassifierProps = ForestClassifierProps;

/** Bagged decision trees that examine a random subset of features at every split. */
export class RandomForestClassifier extends BaseForestClassifier {
    constructor(props: ParamsInput<RandomForestClassifierProps> = {}) {
        super(resolveProps(RandomForestClassifier, new.target, props));
    }

    protected createTree(props: ConstructorParameters<typeof DecisionTreeClassifier>[0]): DecisionTreeClassifier {
        return new DecisionTreeClassifier(props);
    }
}
registerEstimator('RandomForestClassifier', RandomForestClassifier);
