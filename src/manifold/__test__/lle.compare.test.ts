import { LocallyLinearEmbedding } from '../lle';
import fs from 'fs';
import path from 'path';

const data = JSON.parse(fs.readFileSync(path.join(__dirname, '../../../test_data/lle.json'), 'utf8'));

test('compare with sklearn', () => {
    const lle = new LocallyLinearEmbedding(5, 2);
    lle.fit(data.X);
    const pred = lle.transform(data.X_test);
    for (let i = 0; i < pred.length; i++) {
        for (let j = 0; j < pred[i].length; j++) {
            expect(Math.abs(pred[i][j])).toBeCloseTo(Math.abs(data.expected[i][j]), 6);
        }
    }
});

describe('a bent strip, where the eigenvalues of M are far below reg', () => {
    const { X, X_test, embedding, expected } = data.strip;
    const fit = (randomState?: number) => {
        const lle = new LocallyLinearEmbedding({ nNeighbors: 12, nComponents: 2, randomState });
        return { lle, Y: lle.fitTransform(X) };
    };

    test('embedding and transform equal sklearn with eigen_solver="dense"', () => {
        const { lle, Y } = fit();
        const T = lle.transform(X_test);
        for (const [actual, wanted] of [[Y, embedding], [T, expected]]) {
            expect(actual).toHaveLength(wanted.length);
            actual.forEach((row: number[], i: number) => row.forEach((v, j) => expect(v).toBeCloseTo(wanted[i][j], 6)));
        }
    });

    test('the result does not depend on randomState', () => {
        const { Y } = fit();
        for (const seed of [0, 1, 2]) expect(fit(seed).Y).toEqual(Y);
    });
});
