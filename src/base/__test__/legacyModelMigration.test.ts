import { LinearRegression } from '../../linear/linearRegression';
import '../../linear/logisticRegression';
import type { LogisticRegression } from '../../linear/logisticRegression';
import { RidgeRegression } from '../../linear/ridgeRegression';
import { loadModel, type SerializedModel } from '../estimator';

function renameStateKey(model: SerializedModel, currentKey: string, legacyKey: string): SerializedModel {
    const payload = JSON.parse(JSON.stringify(model)) as SerializedModel;
    payload.formatVersion = 1;
    const state = payload.state as Record<string, unknown>;
    state[legacyKey] = state[currentKey];
    delete state[currentKey];
    return payload;
}

describe('format-v1 fitted-state migrations', () => {
    it('revives LogisticRegression models serialized with the legacy weights field', () => {
        const revived = loadModel({
            format: '@kanaries/ml-model',
            formatVersion: 1,
            estimator: 'LogisticRegression',
            params: { learningRate: 0.2, maxIter: 200 },
            state: { weights: [2, -1], bias: 0.5, classes: [3, 7], learningRate: 0.2, maxIter: 200, fitted: true },
        }) as LogisticRegression;
        expect(revived.coef).toEqual([2, -1]);
        expect(revived.intercept).toBe(0.5);
        expect(revived.predict([[1, 0], [0, 1]])).toEqual([7, 3]);
        expect(revived.predictProba([[1, 0]])[0][1]).toBeCloseTo(1 / (1 + Math.exp(-2.5)), 14);
        // 1.x had no penalty unless C was given
        expect(revived.getParams()).toEqual({ C: null, tol: 1e-4, maxIter: 200, fitIntercept: true });
        const X = [[-2], [-1], [1], [2]];
        revived.setParams({ C: 1 }).fit(X, [0, 0, 1, 1]);
        expect(revived.predict(X)).toEqual([0, 0, 1, 1]);
    });

    it.each([
        ['RidgeRegression', () => new RidgeRegression({ alpha: 1 })],
        ['LinearRegression', () => new LinearRegression()],
    ] as const)('revives %s models serialized with the legacy coef field', (_name, create) => {
        const model = create();
        const X = [[0], [1], [2], [3]];
        const y = [1, 3, 5, 7];
        model.fit(X, y);
        const legacy = renameStateKey(model.toJSON(), 'coefState', 'coef');
        const revived = loadModel(legacy) as RidgeRegression | LinearRegression;
        expect(revived.predict(X)).toEqual(model.predict(X));
        expect(revived.coef).toEqual(model.coef);
    });
});
