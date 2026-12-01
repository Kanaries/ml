import fs from 'fs';
import path from 'path';
import { KernelDensity } from '../kernelDensity';
import { KernelRidge } from '../kernelRidge';

const waveC = JSON.parse(fs.readFileSync(path.join(__dirname, '../../../test_data/wave_c.json'), 'utf8'));

test('KernelRidge matches sklearn RBF dual solution and predictions', () => {
    const fixture = waveC.kernel_ridge, model = new KernelRidge({ alpha: .5, kernel: 'rbf', gamma: .7 });
    model.fit(fixture.X, fixture.y);
    model.dualCoef.forEach((value, i) => expect(value).toBeCloseTo(fixture.dual_coef[i], 10));
    model.predict(fixture.query).forEach((value, i) => expect(value).toBeCloseTo(fixture.prediction[i], 10));
});

test('KernelRidge falls back to a least-squares solution for singular kernels', () => {
    const model = new KernelRidge({ alpha: 0, kernel: 'linear' }); model.fit([[1], [1]], [1, 1]);
    model.predict([[1], [2]]).forEach((value, i) => expect(value).toBeCloseTo(i + 1, 12));
});

test('KernelDensity matches sklearn normalized radial kernels', () => {
    const fixture = waveC.kernel_density;
    for (const [kernel, bandwidth] of [['gaussian', .6], ['epanechnikov', 1.5]] as const) {
        const model = new KernelDensity({ kernel, bandwidth }); model.fit(fixture.X);
        model.scoreSamples(fixture.query).forEach((value, i) => expect(value).toBeCloseTo(fixture[kernel][i], 7));
    }
    fixture.cosine_dimensions.forEach((dimension: number, i: number) => {
        const model = new KernelDensity({ kernel: 'cosine' }); model.fit([new Array(dimension).fill(0)]);
        expect(model.scoreSamples([new Array(dimension).fill(0)])[0]).toBeCloseTo(fixture.cosine_origin_scores[i], 10);
    });
});

test('KernelDensity sums finite log densities in the Gaussian and exponential tails', () => {
    const gaussian = new KernelDensity();
    gaussian.fit([[0], [2]]);
    const expected = -800 - Math.log(2) - Math.log(2 * Math.PI) / 2 + Math.log1p(Math.exp(-82));
    expect(gaussian.scoreSamples([[42]])[0]).toBeCloseTo(expected, 12);

    const exponential = new KernelDensity({ kernel: 'exponential' });
    exponential.fit([[0]]);
    expect(exponential.scoreSamples([[1000]])[0]).toBeCloseTo(-1000 - Math.log(2), 12);
});

test.each([1e-100, 1e100])('KernelDensity keeps high-dimensional normalization finite at bandwidth %s', bandwidth => {
    const dimension = 1000;
    const origin = new Array(dimension).fill(0);
    const model = new KernelDensity({ bandwidth });
    model.fit([origin]);
    const score = -dimension * (Math.log(bandwidth) + Math.log(2 * Math.PI) / 2);
    expect(model.scoreSamples([origin])[0]).toBeCloseTo(score, 8);
});

test('KernelDensity preserves zero density outside compact supports', () => {
    const model = new KernelDensity({ kernel: 'cosine' });
    model.fit([[0]]);
    expect(model.scoreSamples([[1], [2]])).toEqual([-Infinity, -Infinity]);
});
