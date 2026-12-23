import { InvalidParameterError } from '../base/errors';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { Distance } from '../metrics';
import { NeighborVoteClassifier } from './neighborVotes';
import { validateNeighborParams, getNeighborHits, IWeightType, type NeighborHit } from './utils';

export interface KNearestNeighborsProps {
    nNeighbors?: number;
    weights?: IWeightType;
    metric?: Distance.IDistanceType;
    p?: number;
}

/** Parameter names of 1.x that differ by more than casing. */
interface KNearestNeighborsPropsAliases {
    /** @deprecated Use `nNeighbors`. */
    kNeighbors?: KNearestNeighborsProps['nNeighbors'];
    /** @deprecated Use `weights`. */
    weightType?: KNearestNeighborsProps['weights'];
    /** @deprecated Use `metric`. */
    distanceType?: KNearestNeighborsProps['metric'];
    /** @deprecated Use `p`. */
    pNorm?: KNearestNeighborsProps['p'];
}

export class KNearestNeighbors extends NeighborVoteClassifier {
    private metric: Distance.IDistanceType;
    private nNeighbors: number;
    protected weights: IWeightType;
    private p: number;
    public constructor(props?: ParamsInput<KNearestNeighborsProps> & KNearestNeighborsPropsAliases);
    /** @deprecated positional form; prefer the props-object constructor */
    public constructor(nNeighbors?: number, weights?: IWeightType, metric?: Distance.IDistanceType, p?: number);
    public constructor(
        arg0: KNearestNeighborsProps | number = {},
        weightsArg: IWeightType = 'uniform',
        metricArg: Distance.IDistanceType = 'euclidean',
        pArg: number = 2
    ) {
        super();
        const props: KNearestNeighborsProps = typeof arg0 === 'number'
            ? { nNeighbors: arg0, weights: weightsArg, metric: metricArg, p: pArg }
            : resolveProps(KNearestNeighbors, new.target, arg0);
        const {
            nNeighbors = 5,
            weights = 'uniform',
            metric = 'euclidean',
            p = 2,
        } = props;
        if (!Number.isInteger(nNeighbors) || nNeighbors <= 0) {
            throw new InvalidParameterError('nNeighbors must be an integer > 0');
        }
        validateNeighborParams(weights, metric);
        this.metric = metric;
        this.nNeighbors = nNeighbors;
        this.weights = weights;
        this.p = p;
    }
    public getParams(): Params {
        return {
            nNeighbors: this.nNeighbors,
            weights: this.weights,
            metric: this.metric,
            p: this.p,
        };
    }
    protected voters(sample: number[]): NeighborHit[] {
        return getNeighborHits(this.trainX, sample, this.metric, this.p).slice(0, this.nNeighbors);
    }

    protected labelWithoutVoters(): number {
        throw new Error('there is always a nearest neighbor');
    }

    protected sharesWithoutVoters(): number[] {
        throw new Error('there is always a nearest neighbor');
    }
}
registerEstimator('KNearestNeighbors', KNearestNeighbors, { aliases: { kNeighbors: 'nNeighbors', weightType: 'weights', distanceType: 'metric', pNorm: 'p' } });

/** @deprecated Use KNearestNeighbors instead. */
export const KNearstNeighbors = KNearestNeighbors;
/** @deprecated Use KNearestNeighbors instead. */
export type KNearstNeighbors = KNearestNeighbors;
