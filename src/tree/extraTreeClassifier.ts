import { registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { BaseTreeClassifier, type TreeClassifierProps } from './baseTreeClassifier';

export type ExtraTreeProps = TreeClassifierProps;

/** Extremely randomized tree: draws one random threshold per examined feature. */
export class ExtraTreeClassifier extends BaseTreeClassifier {
    public constructor(props: ParamsInput<ExtraTreeProps> = {}) {
        // like scikit-learn, sqrt(nFeatures) features are examined by default
        const { maxFeatures = 'sqrt', randomState = 0, ...rest } = resolveProps(ExtraTreeClassifier, new.target, props);
        super({ ...rest, maxFeatures, randomState });
    }

    protected get splitter(): 'random' {
        return 'random';
    }
}
registerEstimator('ExtraTreeClassifier', ExtraTreeClassifier);
