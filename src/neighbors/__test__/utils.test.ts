import { resolveDistanceWeights } from '../utils';

test('resolveDistanceWeights inverts non-zero distances', () => {
    expect(resolveDistanceWeights([12, 3, 5, 8])).toEqual([1 / 12, 1 / 3, 1 / 5, 1 / 8]);
});

test('resolveDistanceWeights gives all weight to zero-distance samples', () => {
    expect(resolveDistanceWeights([0, 2, 0, 8])).toEqual([1, 0, 1, 0]);
});
