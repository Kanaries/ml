import { SparsePCA } from '../sparsePCA';
import fs from 'fs';
import path from 'path';

const data = JSON.parse(fs.readFileSync(path.join(__dirname, '../../../test_data/sparse_pca.json'), 'utf8'));

test('compare with sklearn', () => {
    const spca = new SparsePCA({ nComponents: 5, alpha: 0 });
    spca.fit(data.X);
    const pred = spca.transform(data.X_test);
    for (let i = 0; i < pred.length; i++) {
        for (let j = 0; j < pred[i].length; j++) {
            expect(pred[i][j]).toBeCloseTo(data.expected[i][j], 1);
        }
    }
});

test.each(Object.keys(data.sparse))('the sparse component of "%s" has the direction of sklearn', name => {
    const { X, component } = data.sparse[name];
    const spca = new SparsePCA({ nComponents: 1, alpha: 0.1 });
    spca.fit(X);
    const [ours] = spca.getComponents();
    const sign = Math.sign(ours.reduce((sum, v, j) => sum + v * component[j], 0));
    ours.forEach((v, j) => {
        expect(v * sign).toBeCloseTo(component[j], 1);
        expect(v === 0).toBe(component[j] === 0);
    });
});
