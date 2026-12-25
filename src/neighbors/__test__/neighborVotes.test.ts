import { KNearestNeighbors } from '../knn';
import { RadiusNeighborsClassifier } from '../radiusNeighborsClassifier';

const X = [[0], [1], [2], [10], [11], [12]];
const y = [7, 7, 3, 3, 3, 7];

test('probabilities are shares of the votes, in the order of the sorted labels', () => {
    const model = new KNearestNeighbors({ nNeighbors: 3 });
    model.fit(X, y);
    expect(model.getClasses()).toEqual([3, 7]);
    expect(model.predictProba([[0.9], [11.1]])).toEqual([[1 / 3, 2 / 3], [2 / 3, 1 / 3]]);
    expect(model.predict([[0.9], [11.1]])).toEqual([7, 3]);
});

test('a tie goes to the smaller label', () => {
    const model = new KNearestNeighbors({ nNeighbors: 2 });
    model.fit([[0], [1]], [9, 4]);
    expect(model.predict([[0.2]])).toEqual([4]);
    expect(model.predictProba([[0.2]])).toEqual([[0.5, 0.5]]);
});

test('distance weights: a training sample at distance 0 decides alone', () => {
    const model = new KNearestNeighbors({ nNeighbors: 3, weights: 'distance' });
    model.fit(X, y);
    expect(model.predictProba([[2]])).toEqual([[1, 0]]);
});

test('radius votes without neighbors use outlierLabel or throw', () => {
    const strict = new RadiusNeighborsClassifier({ radius: 1.5 });
    strict.fit(X, y);
    expect(() => strict.predict([[100]])).toThrow(/No neighbors/);
    expect(() => strict.predictProba([[100]])).toThrow(/outlierLabel/);
    const known = new RadiusNeighborsClassifier({ radius: 1.5, outlierLabel: 3 });
    known.fit(X, y);
    expect(known.predictProba([[100], [0]])).toEqual([[1, 0], [0, 1]]);
    const other = new RadiusNeighborsClassifier({ radius: 1.5, outlierLabel: -1 });
    other.fit(X, y);
    expect(other.predict([[100]])).toEqual([-1]);
    expect(other.predictProba([[100]])).toEqual([[0, 0]]);
});
