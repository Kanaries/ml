import { PCA } from './pca';
import { dot, matVecMul, norm2, normalizeOrNull, outer } from '../algebra/eigen';
import { registerEstimator, resolveProps, Params } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { symmetricEigDecomposition } from '../discriminant_analysis/linalg';

export interface SparsePCAProps {
    nComponents?: number | null;
    alpha?: number;
    maxIter?: number;
    tol?: number;
}

/** Reduces every entry by alpha towards zero; null when nothing is left. */
function shrink(v: number[], alpha: number): number[] | null {
    return normalizeOrNull(v.map(x => Math.sign(x) * Math.max(Math.abs(x) - alpha, 0)));
}

/**
 * First step of the power iteration on the symmetric matrix A. The leading
 * eigenvector leads to the strongest component. When alpha removes all of it,
 * the column of A with the largest norm is the last resort: no unit vector v
 * gives A v a larger entry, so null means that every start shrinks to zero.
 */
function firstStep(A: number[][], alpha: number): number[] | null {
    const leading = symmetricEigDecomposition(A).vectors[0];
    const fromLeading = shrink(matVecMul(A, leading), alpha);
    if (fromLeading !== null) {
        return fromLeading;
    }
    const largest = A.reduce((best, column) => (norm2(column) > norm2(best) ? column : best));
    const start = normalizeOrNull(largest);
    return start === null ? null : shrink(matVecMul(A, start), alpha);
}

export class SparsePCA extends PCA {
    private alpha: number;
    private maxIter: number;
    private tol: number;

    constructor(props: ParamsInput<SparsePCAProps> = {}) {
        props = resolveProps(SparsePCA, new.target, props);
        const { nComponents = null, alpha = 1, maxIter = 100, tol = 1e-8 } = props;
        super({ nComponents });
        this.alpha = alpha;
        this.maxIter = maxIter;
        this.tol = tol;
    }

    public getParams(): Params {
        return {
            nComponents: this.nComponents,
            alpha: this.alpha,
            maxIter: this.maxIter,
            tol: this.tol,
        };
    }

    public fit(X: number[][]): void {
        if (this.alpha === 0) {
            super.fit(X);
            return;
        }
        const nSamples = X.length;
        const nFeatures = X[0].length;
        this.mean = new Array(nFeatures).fill(0);
        for (let i = 0; i < nSamples; i++) {
            for (let j = 0; j < nFeatures; j++) {
                this.mean[j] += X[i][j];
            }
        }
        for (let j = 0; j < nFeatures; j++) {
            this.mean[j] /= nSamples;
        }
        const Xc = X.map(row => row.map((v, j) => v - this.mean[j]));
        const cov: number[][] = [];
        for (let i = 0; i < nFeatures; i++) {
            cov.push(new Array(nFeatures).fill(0));
        }
        for (let i = 0; i < nSamples; i++) {
            for (let j = 0; j < nFeatures; j++) {
                for (let k = 0; k < nFeatures; k++) {
                    cov[j][k] += Xc[i][j] * Xc[i][k];
                }
            }
        }
        for (let j = 0; j < nFeatures; j++) {
            for (let k = 0; k < nFeatures; k++) {
                cov[j][k] /= (nSamples - 1);
            }
        }
        const k = this.nComponents === null ? nFeatures : Math.min(this.nComponents, nFeatures);
        const A = cov.map(row => row.slice());
        this.components = [];
        this.explainedVariance = [];
        for (let c = 0; c < k; c++) {
            let v = firstStep(A, this.alpha);
            if (v === null) {
                throw new Error('alpha too large: all loadings shrank to zero');
            }
            for (let iter = 1; iter < this.maxIter; iter++) {
                const next = shrink(matVecMul(A, v), this.alpha);
                if (next === null) {
                    break;
                }
                const diff = norm2(next.map((x, i) => x - v![i]));
                v = next;
                if (diff < this.tol) {
                    break;
                }
            }
            const value = dot(v, matVecMul(cov, v));
            // ensure deterministic sign
            let maxIdx = 0;
            for (let i = 1; i < v.length; i++) {
                if (Math.abs(v[i]) > Math.abs(v[maxIdx])) {
                    maxIdx = i;
                }
            }
            if (v[maxIdx] < 0) {
                for (let i = 0; i < v.length; i++) {
                    v[i] = -v[i];
                }
            }
            this.components.push(v.slice());
            this.explainedVariance.push(value);
            const vvT = outer(v, v);
            for (let i = 0; i < nFeatures; i++) {
                for (let j = 0; j < nFeatures; j++) {
                    A[i][j] -= value * vvT[i][j];
                }
            }
        }
    }
}
registerEstimator('SparsePCA', SparsePCA);
