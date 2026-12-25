import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { Distance } from '../metrics';
import { InvalidInputError, InvalidParameterError } from '../base/errors';
import { NeighborVoteClassifier } from './neighborVotes';
import { validateNeighborParams, getRadiusHits, type NeighborHit } from './utils';

export interface RadiusNeighborsClassifierProps {
    radius?: number;
    weights?: 'uniform' | 'distance';
    metric?: Distance.IDistanceType;
    p?: number;
    /** Label for samples without neighbors; `null` (default) makes them an error. */
    outlierLabel?: number | null;
}

export class RadiusNeighborsClassifier extends NeighborVoteClassifier {
    private radius: number;
    protected weights: 'uniform' | 'distance';
    private metric: Distance.IDistanceType;
    private p: number;
    private outlierLabel: number | null;

    constructor(props: ParamsInput<RadiusNeighborsClassifierProps> = {}) {
        super();
        props = resolveProps(RadiusNeighborsClassifier, new.target, props);
        const { radius = 1, weights = 'uniform', metric = 'euclidean', p = 2, outlierLabel = null } = props;
        if (!Number.isFinite(radius) || radius < 0) {
            throw new InvalidParameterError('radius must be a finite number >= 0');
        }
        validateNeighborParams(weights, metric);
        this.radius = radius;
        this.weights = weights;
        this.metric = metric;
        this.p = p;
        this.outlierLabel = outlierLabel;
    }

    public getParams(): Params {
        return {
            radius: this.radius,
            weights: this.weights,
            metric: this.metric,
            p: this.p,
            outlierLabel: this.outlierLabel,
        };
    }

    protected voters(sample: number[]): NeighborHit[] {
        return getRadiusHits(this.trainX, sample, this.radius, this.metric, this.p);
    }

    protected labelWithoutVoters(): number {
        if (this.outlierLabel === null) {
            throw new InvalidInputError('No neighbors found within the configured radius; use a larger radius or set outlierLabel');
        }
        return this.outlierLabel;
    }

    /** All 0 when outlierLabel is not one of the classes, as in scikit-learn. */
    protected sharesWithoutVoters(classes: number[]): number[] {
        const outlier = this.labelWithoutVoters();
        return classes.map(label => (label === outlier ? 1 : 0));
    }
}
registerEstimator('RadiusNeighborsClassifier', RadiusNeighborsClassifier);
