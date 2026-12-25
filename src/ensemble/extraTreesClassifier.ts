import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { ExtraTreeClassifier } from '../tree';
import { BaseForestClassifier, type ForestClassifierProps } from './baseForest';
import { definedProps } from './utils';

export type ExtraTreesClassifierProps = ForestClassifierProps;

/** Forest of extremely randomized trees; by default each tree sees every row. */
export class ExtraTreesClassifier extends BaseForestClassifier {
    constructor(props: ParamsInput<ExtraTreesClassifierProps> = {}) {
        super({ bootstrap: false, ...definedProps(resolveProps(ExtraTreesClassifier, new.target, props)) });
    }

    protected createTree(props: ConstructorParameters<typeof ExtraTreeClassifier>[0]): ExtraTreeClassifier {
        return new ExtraTreeClassifier(props);
    }
}
registerEstimator('ExtraTreesClassifier', ExtraTreesClassifier);
