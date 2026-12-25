import { ClusterBase } from '../base/cluster';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { Distance } from '../metrics';

export interface MeanShiftProps {
    /** kernel bandwidth (neighborhood radius used when shifting points) */
    bandwidth?: number;
    /** maximum number of shifting iterations */
    maxIter?: number;
    /** distance metric name */
    metric?: Distance.IDistanceType;
}

/** Parameter names of 1.x that differ by more than casing. */
interface MeanShiftPropsAliases {
    /** @deprecated Use `metric`. */
    distanceType?: MeanShiftProps['metric'];
}

export class MeanShift extends ClusterBase {
    private bandwidth: number;
    private centersState: number[][] = [];
    private maxIter: number;
    private metric: Distance.IDistanceType;
    constructor(props?: ParamsInput<MeanShiftProps> & MeanShiftPropsAliases);
    /** @deprecated positional form; prefer the props-object constructor */
    constructor(bandwidth?: number, maxIter?: number, metric?: Distance.IDistanceType);
    constructor(arg0: MeanShiftProps | number = {}, maxIterArg: number = 300, metricArg: Distance.IDistanceType = 'euclidean') {
        super();
        const props: MeanShiftProps = typeof arg0 === 'number'
            ? { bandwidth: arg0, maxIter: maxIterArg, metric: metricArg }
            : resolveProps(MeanShift, new.target, arg0);
        const { bandwidth = 1, maxIter = 300, metric = 'euclidean' } = props;
        this.bandwidth = bandwidth;
        this.maxIter = maxIter;
        this.metric = metric;
        Distance.useDistance(metric); // validate the metric name eagerly
    }

    public getParams(): Params {
        return {
            bandwidth: this.bandwidth,
            maxIter: this.maxIter,
            metric: this.metric,
        };
    }

    /** resolved lazily from the metric name so instances stay JSON-serializable */
    private get distance(): Distance.IDistance {
        return Distance.useDistance(this.metric);
    }

    private shiftPoint(point: number[], samplesX: number[][]): number[] {
        const distance = this.distance;
        const neighbors = samplesX.filter(p => distance(p, point) <= this.bandwidth);
        if (neighbors.length === 0) return point;
        const dim = point.length;
        const mean = new Array(dim).fill(0);
        for (let i = 0; i < neighbors.length; i++) {
            for (let j = 0; j < dim; j++) {
                mean[j] += neighbors[i][j];
            }
        }
        for (let j = 0; j < dim; j++) {
            mean[j] /= neighbors.length;
        }
        return mean;
    }

    public fit(samplesX: number[][]): void {
        let centers = samplesX.map(p => [...p]);
        for (let iter = 0; iter < this.maxIter; iter++) {
            let moved = false;
            for (let i = 0; i < centers.length; i++) {
                const newCenter = this.shiftPoint(centers[i], samplesX);
                for (let j = 0; j < newCenter.length; j++) {
                    if (Math.abs(newCenter[j] - centers[i][j]) > 1e-3) moved = true;
                    centers[i][j] = newCenter[j];
                }
            }
            if (!moved) break;
        }
        const distance = this.distance;
        const uniqueCenters: number[][] = [];
        for (const center of centers) {
            if (!uniqueCenters.some(other => distance(center, other) <= this.bandwidth / 2)) uniqueCenters.push(center);
        }
        // assign each original sample to nearest center
        this.centersState = uniqueCenters;
        this.labelsState = this.predict(samplesX);
    }

    /** Cluster with the closest center. */
    public predict(X: number[][]): number[] {
        const distance = this.distance;
        return X.map(row => {
            let nearest = 0;
            let nearestDis = Infinity;
            this.centersState.forEach((center, k) => {
                const dis = distance(row, center);
                if (dis < nearestDis) {
                    nearestDis = dis;
                    nearest = k;
                }
            });
            return nearest;
        });
    }

    /** One row per cluster. */
    public get clusterCenters(): number[][] {
        return this.centersState.map(row => row.slice());
    }

    /** @deprecated use `clusterCenters` */
    public getCentroids(): number[][] {
        return this.clusterCenters;
    }
}
registerEstimator('MeanShift', MeanShift, { aliases: { distanceType: 'metric' } });
