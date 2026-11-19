import { identity, inverseMatrix, solveLinear, transpose } from '../numerics';

test('inverseMatrix applies each row pivot to every right-hand side', () => {
    const A = [[0, 1, 4], [0, 6, 5], [2, 3, 1]];
    const columns = identity(A.length).map(rhs => solveLinear(A, rhs));
    expect(inverseMatrix(A)).toEqual(transpose(columns));
});

test('inverseMatrix preserves empty, rectangular, and singular input behavior', () => {
    expect(inverseMatrix([])).toEqual([]);
    expect(() => inverseMatrix([[1, 2]])).toThrow('requires a square matrix');
    expect(() => inverseMatrix([[1, 2], [2, 4]])).toThrow('matrix is singular');
});
