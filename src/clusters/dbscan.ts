import { ClusterBase } from '../base/cluster';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { Distance } from '../metrics';

const UNVISITED = -2;

export interface DBScanProps {
    /** neighborhood radius */
    eps?: number;
    /** minimum neighborhood size (including the point itself) for a core point */
    minSamples?: number;
    /** distance metric name */
    metric?: Distance.IDistanceType;
}

/** Parameter names of 1.x that differ by more than casing. */
interface DBScanPropsAliases {
    /** @deprecated Use `metric`. */
    distanceType?: DBScanProps['metric'];
}

export class DBScan extends ClusterBase {
    private eps: number;
    private minSamples: number;
    private metric: Distance.IDistanceType;
    constructor(props?: ParamsInput<DBScanProps> & DBScanPropsAliases);
    /** @deprecated positional form; prefer the props-object constructor */
    constructor(eps?: number, minSamples?: number, metric?: Distance.IDistanceType);
    constructor(arg0: DBScanProps | number = {}, minSamplesArg: number = 5, metricArg: Distance.IDistanceType = 'euclidean') {
        super();
        const props: DBScanProps = typeof arg0 === 'number'
            ? { eps: arg0, minSamples: minSamplesArg, metric: metricArg }
            : resolveProps(DBScan, new.target, arg0);
        const { eps = 0.5, minSamples = 5, metric = 'euclidean' } = props;
        this.eps = eps;
        this.minSamples = minSamples;
        this.metric = metric;
        Distance.useDistance(metric); // validate the metric name eagerly
    }

    public getParams(): Params {
        return {
            eps: this.eps,
            minSamples: this.minSamples,
            metric: this.metric,
        };
    }

    /** resolved lazily from the metric name so instances stay JSON-serializable */
    private get distance(): Distance.IDistance {
        return Distance.useDistance(this.metric);
    }

    public fit(samplesX: number[][]): void {
        const labels = new Array<number>(samplesX.length).fill(UNVISITED);
        let clusterId = 0;
        for (let i = 0; i < samplesX.length; i++) {
            if (labels[i] !== UNVISITED) continue;
            const neighbors = this.regionQuery(samplesX, i);
            if (neighbors.length < this.minSamples) {
                labels[i] = -1;
                continue;
            }
            labels[i] = clusterId;
            const queue: number[] = [];
            this.enqueueNeighbors(neighbors, queue, labels, clusterId);
            for (let head = 0; head < queue.length; head++) {
                const next = this.regionQuery(samplesX, queue[head]);
                if (next.length >= this.minSamples) {
                    this.enqueueNeighbors(next, queue, labels, clusterId);
                }
            }
            clusterId++;
        }
        this.labelsState = labels;
    }

    private enqueueNeighbors(neighbors: number[], queue: number[], labels: number[], clusterId: number): void {
        for (const index of neighbors) {
            if (labels[index] >= 0) continue;
            // A noise point has already been queried. It can join as a border point.
            if (labels[index] === UNVISITED) queue.push(index);
            labels[index] = clusterId;
        }
    }

    private regionQuery(samplesX: number[][], index: number): number[] {
        const neighbors: number[] = [];
        const distance = this.distance;
        for (let i = 0; i < samplesX.length; i++) {
            if (distance(samplesX[index], samplesX[i]) <= this.eps) {
                neighbors.push(i);
            }
        }
        return neighbors;
    }
}
registerEstimator('DBScan', DBScan, { aliases: { distanceType: 'metric' } });
