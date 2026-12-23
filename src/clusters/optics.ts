import { ClusterBase } from '../base/cluster';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { Distance } from '../metrics';

export interface OPTICSOptions {
    minSamples?: number;
    maxEps?: number;
    metric?: Distance.IDistanceType;
    p?: number;
    eps?: number;
}

export class OPTICS extends ClusterBase {
    private minSamples: number;
    /** raw prop value; undefined means "default to eps" (resolved at fit time) */
    private maxEps: number | undefined;
    private metric: Distance.IDistanceType;
    private p: number;
    private eps: number;
    private reachability: number[] = [];
    private coreDistances: number[] = [];
    private ordering: number[] = [];

    constructor(options: ParamsInput<OPTICSOptions> = {}) {
        super();
        options = resolveProps(OPTICS, new.target, options);
        const { minSamples = 5, maxEps, metric = 'euclidean', p = 2, eps = 0.5 } = options;
        this.minSamples = minSamples;
        this.eps = eps;
        this.maxEps = maxEps;
        this.metric = metric;
        this.p = p;
        Distance.useDistance(metric); // validate the metric name eagerly
    }

    public getParams(): Params {
        return {
            minSamples: this.minSamples,
            maxEps: this.maxEps,
            metric: this.metric,
            p: this.p,
            eps: this.eps,
        };
    }

    /** resolved lazily from the metric name so instances stay JSON-serializable */
    private get distance(): Distance.IDistance {
        return Distance.useDistance(this.metric);
    }

    public fit(samplesX: number[][]): void {
        const n = samplesX.length;
        this.reachability = new Array(n).fill(Infinity);
        this.coreDistances = new Array(n).fill(Infinity);
        this.ordering = [];

        const distance = this.distance;
        const distanceMatrix: number[][] = [];
        for (let i = 0; i < n; i++) {
            distanceMatrix[i] = [];
            for (let j = 0; j < n; j++) {
                distanceMatrix[i][j] = distance(samplesX[i], samplesX[j], this.p);
            }
        }

        for (let i = 0; i < n; i++) {
            const sorted = distanceMatrix[i].slice().sort((a, b) => a - b);
            if (this.minSamples <= sorted.length) {
                this.coreDistances[i] = sorted[this.minSamples - 1];
            } else {
                this.coreDistances[i] = Infinity;
            }
        }

        const processed = new Array(n).fill(false);
        for (let i = 0; i < n; i++) {
            if (!processed[i]) {
                this.expandClusterOrder(i, processed, distanceMatrix);
            }
        }

        const labels = new Array(n).fill(-1);
        let clusterId = -1;
        for (const index of this.ordering) {
            if (this.reachability[index] > this.eps) {
                if (this.coreDistances[index] <= this.eps) {
                    clusterId += 1;
                    labels[index] = clusterId;
                } else {
                    labels[index] = -1;
                }
            } else {
                labels[index] = clusterId;
            }
        }
        this.labelsState = labels;
    }

    private expandClusterOrder(point: number, processed: boolean[], distanceMatrix: number[][]): void {
        const neighbors = this.regionQuery(point, distanceMatrix);
        processed[point] = true;
        this.ordering.push(point);
        if (this.coreDistances[point] === Infinity) return;
        const seeds: number[] = [];
        this.update(point, neighbors, seeds, processed, distanceMatrix);
        while (seeds.length) {
            seeds.sort((a, b) => this.reachability[a] - this.reachability[b]);
            const current = seeds.shift()!;
            const currentNeighbors = this.regionQuery(current, distanceMatrix);
            processed[current] = true;
            this.ordering.push(current);
            if (this.coreDistances[current] !== Infinity) {
                this.update(current, currentNeighbors, seeds, processed, distanceMatrix);
            }
        }
    }

    private update(point: number, neighbors: number[], seeds: number[], processed: boolean[], distanceMatrix: number[][]): void {
        for (const nb of neighbors) {
            if (processed[nb]) continue;
            const newReach = Math.max(this.coreDistances[point], distanceMatrix[point][nb]);
            if (this.reachability[nb] === Infinity) {
                this.reachability[nb] = newReach;
                seeds.push(nb);
            } else if (newReach < this.reachability[nb]) {
                this.reachability[nb] = newReach;
            }
        }
    }

    private regionQuery(point: number, distanceMatrix: number[][]): number[] {
        const neighbors: number[] = [];
        for (let i = 0; i < distanceMatrix.length; i++) {
            if (distanceMatrix[point][i] <= (this.maxEps ?? this.eps)) {
                neighbors.push(i);
            }
        }
        return neighbors;
    }
}
registerEstimator('OPTICS', OPTICS);

