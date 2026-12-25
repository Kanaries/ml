import { InvalidParameterError } from '../base/errors';
import { BaseEstimator } from '../base';
import { Params, registerEstimator, resolveProps } from '../base/estimator';
import type { ParamsInput } from '../base/params';
import { logsumexp } from '../mixture/math';
import { logGamma, validateMatrix } from '../utils/numerics';

export type DensityKernel = 'gaussian' | 'tophat' | 'epanechnikov' | 'exponential' | 'linear' | 'cosine';
export interface KernelDensityProps { bandwidth?: number; kernel?: DensityKernel; atol?: number; rtol?: number; }

const HALF_PI = Math.PI / 2;

function logRadialIntegral(kernel: DensityKernel, dimension: number): number {
    if (kernel === 'gaussian') return dimension / 2 * Math.log(2 * Math.PI);
    const logVolume = dimension / 2 * Math.log(Math.PI) - logGamma(dimension / 2 + 1);
    if (kernel === 'tophat') return logVolume;
    if (kernel === 'epanechnikov') return logVolume + Math.log(2 / (dimension + 2));
    if (kernel === 'linear') return logVolume - Math.log1p(dimension);
    if (kernel === 'exponential') return logVolume + logGamma(dimension + 1);

    // Integrate the series for sin(pi/2 * (1 - r)) against d * r^(d-1).
    // Each successive odd power contributes two more denominator factors.
    let term = HALF_PI / (dimension + 1);
    let integral = term;
    for (let power = 1; Math.abs(term) > Number.EPSILON * integral; power += 2) {
        term *= -(HALF_PI ** 2) / ((dimension + power + 1) * (dimension + power + 2));
        integral += term;
    }
    return logVolume + Math.log(integral);
}

function scaledDifference(value: number, sample: number, bandwidth: number): number {
    const difference = value - sample;
    return Number.isFinite(difference) ? difference / bandwidth : value / bandwidth - sample / bandwidth;
}

export class KernelDensity extends BaseEstimator {
    private bandwidth: number; private kernel: DensityKernel; private atol: number; private rtol: number;
    private trainingState: number[][] = []; private nFeaturesState = 0;
    constructor(props: ParamsInput<KernelDensityProps> = {}) {
        super();
        props = resolveProps(KernelDensity, new.target, props); const { bandwidth = 1, kernel = 'gaussian', atol = 0, rtol = 0 } = props;
        if (!Number.isFinite(bandwidth) || bandwidth <= 0 || !['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'].includes(kernel) || !Number.isFinite(atol) || atol < 0 || !Number.isFinite(rtol) || rtol < 0) throw new InvalidParameterError('invalid KernelDensity parameters');
        this.bandwidth = bandwidth; this.kernel = kernel; this.atol = atol; this.rtol = rtol;
    }
    public getParams(): Params { return { bandwidth: this.bandwidth, kernel: this.kernel, atol: this.atol, rtol: this.rtol }; }
    public fit(X: number[][]): void { this.nFeaturesState = validateMatrix(X); this.trainingState = X.map(row => row.slice()); }
    private logProfile(row: number[], sample: number[]): number {
        if (this.kernel === 'gaussian') {
            let halfSquaredRadius = 0;
            for (let j = 0; j < row.length; j++) {
                const delta = scaledDifference(row[j], sample[j], this.bandwidth);
                halfSquaredRadius += (delta / 2) * delta;
            }
            return -halfSquaredRadius;
        }
        let radius = 0;
        for (let j = 0; j < row.length; j++) {
            radius = Math.hypot(radius, scaledDifference(row[j], sample[j], this.bandwidth));
        }
        if (this.kernel === 'exponential') return -radius;
        if (this.kernel === 'tophat') return radius <= 1 ? 0 : -Infinity;
        if (radius >= 1) return -Infinity;
        if (this.kernel === 'epanechnikov') return Math.log1p(-radius) + Math.log1p(radius);
        if (this.kernel === 'linear') return Math.log1p(-radius);
        return Math.log(Math.sin(HALF_PI * (1 - radius)));
    }
    public scoreSamples(X: number[][]): number[] {
        if (this.trainingState.length === 0) throw new Error('KernelDensity is not fitted');
        if (X.some(row => row.length !== this.nFeaturesState || row.some(value => !Number.isFinite(value)))) throw new Error('input must be finite and match fitted dimensionality');
        const logNormalizer = logRadialIntegral(this.kernel, this.nFeaturesState)
            + this.nFeaturesState * Math.log(this.bandwidth) + Math.log(this.trainingState.length);
        return X.map(row => logsumexp(this.trainingState.map(sample => this.logProfile(row, sample))) - logNormalizer);
    }
    public score(X: number[][]): number { return this.scoreSamples(X).reduce((sum, value) => sum + value, 0); }
}
registerEstimator('KernelDensity', KernelDensity);
