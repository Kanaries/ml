import { BaseEstimator, registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { symmetricEigen } from '../algebra/eigen';
import { symmetricEigDecomposition } from '../discriminant_analysis/linalg';

export interface MDSOptions {
    nComponents?: number;
    dissimilarity?: 'euclidean' | 'precomputed';
    randomState?: number;
}

// embedding-only estimator (no out-of-sample transform): extends BaseEstimator
export class MDS extends BaseEstimator {
    private nComponents: number;
    private dissimilarity: 'euclidean' | 'precomputed';
    private randomState?: number;
    private embedding: number[][];

    constructor(options: ParamsInput<MDSOptions> = {}) {
        super();
        options = resolveProps(MDS, new.target, options);
        const { nComponents = 2, dissimilarity = 'euclidean', randomState } = options;
        this.nComponents = nComponents;
        this.dissimilarity = dissimilarity;
        this.randomState = randomState;
        this.embedding = [];
    }

    public getParams(): Params {
        return {
            nComponents: this.nComponents,
            dissimilarity: this.dissimilarity,
            randomState: this.randomState,
        };
    }

    private static pairwiseDist(X: number[][]): number[][] {
        const n = X.length;
        const D: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < i; j++) {
                let s = 0;
                for (let k = 0; k < X[i].length; k++) {
                    const diff = X[i][k] - X[j][k];
                    s += diff * diff;
                }
                let d = Math.sqrt(s);
                if (s === 0 || !Number.isFinite(s)) {
                    d = 0;
                    for (let k = 0; k < X[i].length; k++) d = Math.hypot(d, X[i][k] - X[j][k]);
                }
                D[i][j] = d;
                D[j][i] = d;
            }
        }
        return D;
    }

    public fitTransform(data: number[][]): number[][] {
        const D = this.dissimilarity === 'precomputed' ? data : MDS.pairwiseDist(data);
        const n = D.length;
        if (D.some(row => row.length !== n)) throw new Error('MDS requires a square distance matrix');
        const k = Math.min(this.nComponents, n);
        const result: number[][] = Array.from({ length: n }, () => new Array(k).fill(0));
        let distanceScale = 0;
        for (const row of D) for (const distance of row) distanceScale = Math.max(distanceScale, Math.abs(distance));
        if (!Number.isFinite(distanceScale)) throw new Error('MDS requires finite distances');
        if (distanceScale === 0) {
            this.embedding = result;
            return result;
        }

        const D2: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                D2[i][j] = (D[i][j] / distanceScale) ** 2;
            }
        }
        const rowMean = new Array(n).fill(0);
        const colMean = new Array(n).fill(0);
        let totalMean = 0;
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                rowMean[i] += D2[i][j];
                colMean[j] += D2[i][j];
                totalMean += D2[i][j];
            }
        }
        for (let i = 0; i < n; i++) rowMean[i] /= n;
        for (let j = 0; j < n; j++) colMean[j] /= n;
        totalMean /= n * n;

        const B: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                B[i][j] = -0.5 * (D2[i][j] - rowMean[i] - colMean[j] + totalMean);
            }
        }

        // Euclidean distances give a positive semidefinite Gram matrix.
        // Arbitrary dissimilarities can have a larger negative eigenvalue.
        const { values, vectors } = this.dissimilarity === 'precomputed'
            ? symmetricEigDecomposition(B)
            : symmetricEigen(B, k, { maxIter: 200, seed: this.randomState });

        const tolerance = n * Number.EPSILON * Math.max(0, values[0] ?? 0);
        for (let j = 0; j < k; j++) {
            if (values[j] <= tolerance) continue;
            const scale = Math.sqrt(values[j]);
            for (let i = 0; i < n; i++) {
                result[i][j] = vectors[j][i] * scale * distanceScale;
            }
        }
        this.embedding = result;
        return result;
    }

    public getEmbedding(): number[][] {
        return this.embedding;
    }
}
registerEstimator('MDS', MDS);
