import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

// Run after `yarn build`. Exercise the actual publishable package in an isolated
// consumer so package exports and omitted tarball files cannot hide behind src/.
const root = fileURLToPath(new URL('..', import.meta.url));
const require = createRequire(import.meta.url);
const temporary = await mkdtemp(path.join(tmpdir(), 'kanaries-matrix-package-'));
const consumerPackage = path.join(temporary, 'node_modules', '@kanaries', 'ml');

try {
    const packed = JSON.parse(execFileSync('npm', [
        'pack', '--ignore-scripts', '--json', '--pack-destination', temporary,
    ], { cwd: root, encoding: 'utf8' }))[0];
    const files = new Set(packed.files.map(({ path: file }) => file));
    for (const file of ['build/index.js', 'build/index.mjs', 'build/index.d.ts',
        'build/matrix/index.js', 'build/matrix/index.mjs', 'build/matrix/index.d.ts']) {
        assert(files.has(file), `The package is missing ${file}`);
    }
    assert(![...files].some((file) => file.includes('/__test__/')), 'Tests must not be published');
    await mkdir(consumerPackage, { recursive: true });
    execFileSync('tar', ['-xzf', path.join(temporary, packed.filename), '--strip-components=1', '-C', consumerPackage]);

    // Both package styles must preserve the legacy namespace and expose the same
    // new API. These files resolve exports from the extracted package, not src/.
    const runtimeChecks = `
const A = [[1, 2], [3, 4]];
assert.deepEqual(matrix.matmul(A, matrix.eye(2)), A);
assert.deepEqual(root.Matrix.transpose(A), [[1, 3], [2, 4]]);
assert.deepEqual(root.Algebra.transpose(A), [[1, 3], [2, 4]]);
assert.equal(root.Algebra.det(A), -2);
assert.deepEqual(root.Algebra.Inverse.elementary([[1, 0], [0, 2]]), [[1, 0], [0, 0.5]]);
assert.equal(root.Algebra.Inverse.elementary([[1, 2], [2, 4]]), false);
assert.equal(typeof root.Clusters.KMeans, 'function');
assert.deepEqual(Object.keys(root.Matrix).sort(), Object.keys(matrix).sort());
assert.throws(() => matrix.matmul([[1, 2]], [[1]]), matrix.MatrixShapeError);
assert.throws(() => matrix.sqrt([[-1]]), matrix.MatrixValueError);
const coefficients = [[3, 1], [1, 2]];
assert.ok(matrix.allClose([matrix.solve(coefficients, [9, 8])], [[2, 3]]));
assert.ok(matrix.allClose(matrix.solve(coefficients, [[9], [8]]), [[2], [3]]));
assert.ok(matrix.allClose(matrix.matmul(coefficients, matrix.inv(coefficients)), matrix.eye(2)));
const factors = matrix.lu(A);
assert.ok(matrix.allClose(matrix.selectRows(A, factors.permutation), matrix.matmul(factors.L, factors.U)));
const orthogonal = matrix.qr(A);
assert.ok(matrix.allClose(matrix.matmul(orthogonal.Q, orthogonal.R), A));
const lower = matrix.cholesky(coefficients);
assert.ok(matrix.allClose(matrix.matmul(lower, matrix.transpose(lower)), coefficients));
const spectrum = matrix.svd(A);
assert.ok(matrix.allClose(matrix.matmul(matrix.matmul(spectrum.U, matrix.diag(spectrum.S)), spectrum.Vt), A));
const eigen = matrix.eigh(coefficients);
assert.ok(matrix.allClose(matrix.matmul(coefficients, eigen.vectors), matrix.matmul(eigen.vectors, matrix.diag(eigen.values))));
const wide = [[1, 0, 1], [0, 1, 1]];
const fit = matrix.lstsq(wide, [1, 1]);
assert.ok(matrix.allClose([fit.solution], [[1 / 3, 1 / 3, 2 / 3]]));
assert.deepEqual(fit.residuals, []);
assert.equal(fit.rank, 2);
assert.ok(matrix.allClose(matrix.matmul(wide, matrix.pinv(wide)), matrix.eye(2)));
assert.ok(Math.abs(matrix.det(coefficients) - 5) < 1e-12);
assert.ok(Math.abs(matrix.slogdet(coefficients).logAbsDet - Math.log(5)) < 1e-12);
assert.equal(matrix.matrixRank([[1, 2], [2, 4]]), 1);
assert.equal(matrix.cond([[1, 0], [0, 0]]), Infinity);
assert.throws(() => matrix.solve([[1, 2], [2, 4]], [1, 2]), matrix.MatrixSingularError);
assert.ok(new matrix.MatrixSingularError('singular') instanceof matrix.MatrixValueError);
assert.ok(new matrix.MatrixConvergenceError('did not converge') instanceof matrix.MatrixValueError);
`;
    for (const [extension, imports] of [
        ['mjs', "import assert from 'node:assert/strict';\nimport * as matrix from '@kanaries/ml/matrix';\nimport * as root from '@kanaries/ml';"],
        ['cjs', "const assert = require('node:assert/strict');\nconst matrix = require('@kanaries/ml/matrix');\nconst root = require('@kanaries/ml');"],
    ]) {
        const file = path.join(temporary, `consumer.${extension}`);
        await writeFile(file, imports + runtimeChecks);
        execFileSync(process.execPath, [file], { cwd: temporary, stdio: 'pipe' });
    }

    const browser = await build({
        stdin: {
            contents: "import * as matrix from '@kanaries/ml/matrix'; globalThis.matrix = matrix;",
            resolveDir: temporary,
            sourcefile: 'browser-consumer.js',
        },
        bundle: true,
        platform: 'browser',
        format: 'esm',
        write: false,
        metafile: true,
    });
    assert(Object.values(browser.metafile.outputs).every(({ imports }) => imports.length === 0),
        'Matrix browser entry must bundle without externals or Node shims');
    // Trace source dependencies too. Only matrix code and the shared random
    // generator leaf are allowed; model registration must never enter this graph.
    const source = await build({
        entryPoints: [path.join(root, 'src/matrix/index.ts')],
        bundle: true,
        platform: 'browser',
        format: 'esm',
        write: false,
        metafile: true,
    });
    for (const input of Object.keys(source.metafile.inputs)) {
        if (path.resolve(input) === path.join(root, 'src/utils/random.ts')) continue;
        const relative = path.relative(path.join(root, 'src/matrix'), path.resolve(input));
        assert(!relative.startsWith('..') && !path.isAbsolute(relative), `Unexpected matrix dependency: ${input}`);
    }
    assert(Object.values(source.metafile.outputs).every(({ imports }) => imports.length === 0));

    const typeConsumer = `
import { matmul, mean, transpose, add, MatrixShapeError } from '@kanaries/ml/matrix';
import { lu, qr, cholesky, svd, eigh, solve, lstsq, inv, pinv, det, slogdet,
    matrixRank, cond, MatrixValueError, MatrixSingularError, MatrixConvergenceError } from '@kanaries/ml/matrix';
import type { LUResult, QRResult, QROptions, CholeskyOptions, SVDOptions,
    SVDResult, EighOptions, EighResult, SolveOptions, LeastSquaresOptions,
    LeastSquaresResult, SlogdetResult } from '@kanaries/ml/matrix';
import { Matrix, Algebra } from '@kanaries/ml';
const input = [[1, 2], [3, 4]] as const;
const product: number[][] = matmul(input, transpose(input));
const scalar: number = mean(input);
const columns: number[] = mean(input, 0);
const rows: number[] = mean(input, 1);
const copy: number[][] = Matrix.clone(input);
const error: RangeError = new MatrixShapeError('invalid shape');
const rhs = [1, 2] as const;
const rhsColumns = [[1, 0], [2, 1]] as const;
const solveOptions: SolveOptions = { rcond: 0 };
const fitOptions: LeastSquaresOptions = { rcond: 1e-12, maxSweeps: 100 };
const vectorSolution: number[] = solve(input, rhs);
const matrixSolution: number[][] = solve(input, rhsColumns, solveOptions);
const vectorFit: number[] = lstsq(input, rhs, { rcond: 1e-12 }).solution;
const matrixFit: number[][] = lstsq(input, rhsColumns, { maxSweeps: 100 }).solution;
const typedFit: LeastSquaresResult<number[]> = lstsq(input, rhs, fitOptions);
const typedMatrixFit: LeastSquaresResult<number[][]> = lstsq(input, rhsColumns, fitOptions);
const residuals: number[] = lstsq(input, rhs).residuals;
const inverse: number[][] = inv(input, { rcond: 0 });
const pseudoInverse: number[][] = pinv(input, { rcond: 1e-12, tol: 1e-14, maxSweeps: 100 });
const rank: number = matrixRank(input);
const condition: number = cond(input, { tol: 1e-14 });
const determinant: number = det(input);
const logDeterminant: number = slogdet(input).logAbsDet;
const signedLogDeterminant: SlogdetResult = slogdet(input);
const luResult: LUResult = lu(input);
const qrOptions: QROptions = { mode: 'complete' };
const qrResult: QRResult = qr(input, qrOptions);
const choleskyOptions: CholeskyOptions = { symmetryTolerance: 1e-12 };
const lower: number[][] = cholesky([[2, 0], [0, 3]] as const, choleskyOptions);
const svdOptions: SVDOptions = { tol: 1e-14, maxSweeps: 100 };
const svdResult: SVDResult = svd(input, svdOptions);
const eighOptions: EighOptions = { ...svdOptions, symmetryTolerance: 1e-12 };
const eigen: EighResult = eigh([[2, 0], [0, 3]] as const, eighOptions);
const singularError: MatrixValueError = new MatrixSingularError('singular');
const convergenceError: RangeError = new MatrixConvergenceError('did not converge');
const rootSolution: number[] = Matrix.solve(input, rhs);
Algebra.transpose([[1, 2]]);
// @ts-expect-error Matrices must contain numbers.
matmul([['x']], input);
// @ts-expect-error Vectors are not implicitly broadcast across a matrix.
add(input, [1, 2]);
// @ts-expect-error Only axes 0 and 1 are supported.
mean(input, 2);
// @ts-expect-error Axis reductions return vectors, not scalars.
const badResult: number = mean(input, 0);
// @ts-expect-error A matrix right-hand side produces a matrix solution.
const badSolution: number[] = solve(input, rhsColumns);
// @ts-expect-error A vector right-hand side produces a vector solution.
const badFit: number[][] = lstsq(input, rhs).solution;
// @ts-expect-error Only reduced and complete QR modes are supported.
qr(input, { mode: 'raw' });
`;
    for (const extension of ['mts', 'cts']) {
        await writeFile(path.join(temporary, `types.${extension}`), typeConsumer);
    }
    const tsc = require.resolve('typescript/bin/tsc');
    // The surrounding repository currently permits loose TypeScript. Keep this
    // new module strict, in addition to checking its emitted consumer types.
    execFileSync(process.execPath, [tsc,
        '--noEmit', '--strict', '--skipLibCheck', '--target', 'ES2020',
        '--module', 'ESNext', '--moduleResolution', 'Bundler',
        path.join(root, 'src/matrix/index.ts'),
    ], { cwd: temporary, stdio: 'pipe' });
    for (const [module, resolution] of [['NodeNext', 'NodeNext'], ['ESNext', 'Bundler']]) {
        execFileSync(process.execPath, [tsc,
            '--noEmit', '--strict', '--skipLibCheck', '--target', 'ES2020',
            '--module', module, '--moduleResolution', resolution,
            path.join(temporary, 'types.mts'), path.join(temporary, 'types.cts'),
        ], { cwd: temporary, stdio: 'pipe' });
    }
    console.log(`Matrix package checks passed: ESM, CJS, browser, isolated dependency graph, strict source, and TypeScript consumers (${browser.outputFiles[0].contents.length} browser bytes before minification).`);
} catch (error) {
    if (error.stdout) process.stderr.write(error.stdout);
    if (error.stderr) process.stderr.write(error.stderr);
    throw error;
} finally {
    await rm(temporary, { recursive: true, force: true });
}
