import { DecisionTreeClassifier } from '../decisionTreeClassifier';
import { DecisionTreeRegressor } from '../decisionTreeRegressor';
import { ExtraTreeClassifier } from '../extraTreeClassifier';
import { ExtraTreeRegressor } from '../extraTreeRegressor';
import type { IDTree } from '../treeBuilder';
import { resolveSubsetSize } from '../../utils/paramResolvers';

const X5 = Array.from({ length: 30 }, (_, i) => [i, i % 7, (i * 3) % 11, (i * 5) % 13, (i * 7) % 17]);
const Y5 = X5.map(row => (row[0] > 14 ? 1 : 0));

function treeDepth(t: IDTree | null): number {
    if (!t || t.splitIndex === -1) return 0;
    return 1 + Math.max(treeDepth(t.leftChild), treeDepth(t.rightChild));
}

describe('unified max_features semantics (JS cannot tell 1 from 1.0)', () => {
    test('resolves to a feature count like sklearn', () => {
        expect(resolveSubsetSize(1, 5, 'maxFeatures')).toBe(1);
        expect(resolveSubsetSize(0.5, 5, 'maxFeatures')).toBe(2);
        expect(resolveSubsetSize('sqrt', 5, 'maxFeatures')).toBe(2);
        expect(resolveSubsetSize(undefined, 5, 'maxFeatures')).toBe(5);
    });

    test.each([
        ['DecisionTreeClassifier', (randomState: number) => new DecisionTreeClassifier({ maxFeatures: 1, randomState })],
        ['DecisionTreeRegressor', (randomState: number) => new DecisionTreeRegressor({ maxFeatures: 1, randomState })],
    ] as const)('%s: integer 1 draws one candidate feature per split', (_name, create) => {
        const roots = new Set<number>();
        for (let seed = 0; seed < 20; seed++) {
            const model = create(seed);
            model.fit(X5, Y5);
            roots.add((('dtree' in model ? model.dtree : (model as any).regTree) as IDTree).splitIndex);
        }
        // Column 0 separates the classes perfectly, so a full search would always pick it.
        expect(roots.size).toBeGreaterThan(1);
    });

    test('ExtraTreeClassifier: fractional max_features must not degenerate to a constant model', () => {
        const X = Array.from({ length: 40 }, (_, i) => [i, (i * 13) % 40]);
        const Y = X.map(row => (row[0] > 19 ? 1 : 0));
        const m = new ExtraTreeClassifier({ max_features: 0.5, randomState: 7 });
        m.fit(X, Y);
        const acc = m.predict(X).filter((p, i) => p === Y[i]).length / Y.length;
        expect(acc).toBeGreaterThan(0.9);
    });

    test('ExtraTreeClassifier: max_depth=1 builds a tree with at most one split level', () => {
        const m = new ExtraTreeClassifier({ max_depth: 1, randomState: 7 });
        m.fit(X5, Y5);
        expect(treeDepth((m as any).dtree)).toBeLessThanOrEqual(1);
    });

    test('ExtraTreeRegressor: randomState makes fits reproducible', () => {
        const X = Array.from({ length: 50 }, (_, i) => [Math.sin(i) * 10, Math.cos(i * 1.7) * 10]);
        const Y = X.map(r => r[0] * 2 + r[1]);
        const a = new ExtraTreeRegressor({ randomState: 5, max_features: 1 });
        const b = new ExtraTreeRegressor({ randomState: 5, max_features: 1 });
        a.fit(X, Y);
        b.fit(X, Y);
        expect(a.predict(X)).toEqual(b.predict(X));
    });
});
