import fs from 'fs';
import path from 'path';
import { CCA, PLSRegression } from '../pls';
import { loadModel } from '../../base';

const waveC = JSON.parse(fs.readFileSync(path.join(__dirname, '../../../test_data/wave_c.json'), 'utf8'));
const closeMatrix = (actual: number[][], expected: number[][], digits = 7) => actual.forEach((row, i) => row.forEach((value, j) => expect(value).toBeCloseTo(expected[i][j], digits)));

test('PLSRegression NIPALS weights, scores, and prediction match sklearn', () => {
    const fixture = waveC.cross_decomposition, model = new PLSRegression({ nComponents: 2, tol: 1e-10 }); model.fit(fixture.X, fixture.Y);
    closeMatrix(model.xWeights, fixture.pls.x_weights, 7); closeMatrix(model.xLoadings, fixture.pls.x_loadings, 7);
    const rows = fixture.rows.map((i: number) => fixture.X[i]); closeMatrix(model.transform(rows), fixture.pls.transform, 7); closeMatrix(model.predict(rows) as number[][], fixture.pls.prediction, 7);
    expect(model.score(fixture.X, fixture.Y)).toBeCloseTo(fixture.pls.score, 12);
});

test('CCA mode-B canonical deflation matches sklearn', () => {
    const fixture = waveC.cross_decomposition, model = new CCA({ nComponents: 2, tol: 1e-10, maxIter: 1000 }); model.fit(fixture.X, fixture.Y);
    closeMatrix(model.xWeights, fixture.cca.x_weights, 6); closeMatrix(model.xLoadings, fixture.cca.x_loadings, 6);
    const rows = fixture.rows.map((i: number) => fixture.X[i]); closeMatrix(model.transform(rows), fixture.cca.transform, 6); closeMatrix(model.predict(rows) as number[][], fixture.cca.prediction, 6);
    expect(model.score(fixture.X, fixture.Y)).toBeCloseTo(fixture.cca.score, 12);
});

const estimators = [{ name: 'PLSRegression', Estimator: PLSRegression }, { name: 'CCA', Estimator: CCA }];

test.each(estimators)('$name can predict after fitting zero components', ({ Estimator }) => {
    const model = new Estimator({ nComponents: 1 });
    expect(() => model.predict([[4]])).toThrow('not fitted');
    model.fit([[0], [1], [2], [3]], [0.1, 0.1, 0.1, 0.1]);
    expect(model.transform([[4], [5]])).toEqual([[], []]);
    expect(model.predict([[4], [5]])).toEqual([0.1, 0.1]);
    expect((loadModel(JSON.stringify(model)) as PLSRegression).predict([[4]])).toEqual([0.1]);

    // The first target varies but is orthogonal to the centered feature.
    model.fit([[-1], [1], [-1], [1]], [[0, 5], [0, 5], [2, 5], [2, 5]]);
    expect(model.nIter).toEqual([]);
    expect(model.predict([[4]])).toEqual([[1, 5]]);

    // An orthogonal first target should not hide a later correlated target.
    model.fit([[-1], [1], [-1], [1]], [[0, 4], [0, 6], [2, 4], [2, 6]]);
    expect(model.nIter).toHaveLength(1);
    const [prediction] = model.predict([[2]]) as number[][];
    expect(prediction[0]).toBeCloseTo(1, 12);
    expect(prediction[1]).toBeCloseTo(7, 12);
});

test.each(estimators)('$name stops when deflation exhausts the rank', ({ Estimator }) => {
    const X = [[0, 0], [1, 1], [2, 2], [3, 3]];
    const model = new Estimator({ nComponents: 2 });
    model.fit(X, [[0, 1], [1, 3], [2, 5], [3, 7]]);
    expect(model.nIter).toHaveLength(1);
    const [prediction] = model.predict([[4, 4]]) as number[][];
    expect(prediction[0]).toBeCloseTo(4, 12);
    expect(prediction[1]).toBeCloseTo(9, 12);
});
