export type Snippet = {
  label: string;
  code: string;
  /** What to try or how to read the output. */
  note: string;
};

const TIMES = 'Times vary with your device and between runs; the neighbors do not.';
const DIMENSIONS = `With more features the tree can skip less of the data, so it loses its lead over a plain scan. ${TIMES}`;

/** Removes the indentation of a template literal and its first and last line breaks. */
function code(text: string): string {
  const lines = text.replace(/^\n/, '').trimEnd().split('\n');
  const indent = Math.min(...lines.filter(line => line.trim()).map(line => line.search(/\S/)));
  return `${lines.map(line => line.slice(indent)).join('\n')}\n`;
}

const algebra: Snippet[] = [
  {
    label: 'Solve a linear system',
    note: 'Change a coefficient or the right-hand side b, then run the cell again.',
    code: code(`
      import { Algebra } from '@kanaries/ml';

      //  2x + y -  z =   8
      // -3x - y + 2z = -11
      // -2x + y + 2z =  -3
      const A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]];
      const b = [8, -11, -3];

      console.log('Determinant:', Algebra.det(A));
      const inverse = Algebra.Inverse.elementary(A);
      if (!inverse) throw new Error('A is singular: there is no single solution.');
      console.log('Inverse:', inverse);

      const solution = inverse
        .map(row => row.reduce((sum, value, i) => sum + value * b[i], 0));
      console.log('[x, y, z] =', solution);

      // The same system after elimination: solve it from the last row up.
      const augmented = Algebra.augmentMatrix(A, b.map(value => [value]));
      console.log('Row echelon form of [A | b]:', Algebra.gaussianElimination(augmented));
    `),
  },
  {
    label: 'Detect a singular matrix',
    note: 'Change one entry of the singular matrix and it gets an inverse.',
    code: code(`
      import { Algebra } from '@kanaries/ml';

      const matrices = {
        regular: [[1, 2], [3, 4]],
        singular: [[1, 2], [2, 4]], // the second row is twice the first
      };

      for (const [name, matrix] of Object.entries(matrices)) {
        const inverse = Algebra.Inverse.elementary(matrix);
        console.log(name + ', determinant', Algebra.det(matrix));
        // Check for false before you use the result.
        if (inverse === false) console.warn('No inverse exists.');
        else console.log(inverse);
      }
    `),
  },
  {
    label: 'Expand a determinant',
    note: 'Swap two rows of A and the sign of the determinant changes.',
    code: code(`
      import { Algebra } from '@kanaries/ml';

      const A = [[2, 0, 1], [1, 3, 2], [1, 1, 4]];

      // Each entry of row 0 times the determinant of its minor, with alternating signs.
      const terms = A[0].map((value, column) => {
        const minor = Algebra.cofactorMatrix(A, 0, column);
        console.log('Without row 0 and column ' + column + ':', minor);
        return (-1) ** column * value * Algebra.det(minor);
      });

      console.log('Terms:', terms);
      console.log('Sum of the terms:', terms.reduce((sum, term) => sum + term, 0));
      console.log('Algebra.det(A):', Algebra.det(A));
      console.log('Same for the transpose:', Algebra.det(Algebra.transpose(A)));
    `),
  },
];

const matrix: Snippet[] = [
  {
    label: 'Fit a line by least squares',
    note: 'Add an observation to design and y, and the line follows.',
    code: code(`
      import { Algebra } from '@kanaries/ml';

      // Matrix product, which release 1.2.0 does not export.
      const multiply = (A, B) => A.map(row => Algebra.transpose(B)
        .map(column => row.reduce((sum, value, i) => sum + value * column[i], 0)));

      const design = [[1, 0], [1, 1], [1, 2]]; // a column of ones, then x
      const y = [[1], [2], [2]];

      // Normal equations: (XtX) w = Xty
      const Xt = Algebra.transpose(design);
      const XtX = multiply(Xt, design);
      const weights = multiply(Algebra.Inverse.elementary(XtX), multiply(Xt, y));
      console.log('XtX:', XtX);
      console.log('Intercept and slope:', weights.flat()); // 7/6 and 1/2

      const fitted = multiply(design, weights);
      const squaredError = y.reduce((sum, [value], i) => sum + (value - fitted[i][0]) ** 2, 0);
      console.log('Sum of squared errors:', squaredError); // 1/6
    `),
  },
  {
    label: 'Column means and covariance',
    note: 'Make one column a multiple of the other, and the determinant falls to about zero.',
    code: code(`
      import { Algebra, KMath } from '@kanaries/ml';

      const X = [[1, 2], [3, 4], [5, 7], [7, 8]]; // rows are observations
      const columns = Algebra.transpose(X);

      console.log('Means:', columns.map(KMath.expected));
      console.log('Sample variances:', columns.map(KMath.varSample));

      // KMath.covariance divides by n. Sample covariance divides by n - 1.
      const n = X.length;
      const covariance = columns
        .map(a => columns.map(b => KMath.covariance(a, b) * n / (n - 1)));
      console.log('Sample covariance:', covariance);
      console.log('Determinant:', Algebra.det(covariance));
    `),
  },
];

const kmath: Snippet[] = [
  {
    label: 'Sample or population',
    note: 'Add values to the list: the ratio of the two variances comes closer to 1.',
    code: code(`
      import { KMath } from '@kanaries/ml';

      const values = [4, 8, 15, 16, 23, 42];

      console.log('Sum:', KMath.sum(values));
      console.log('Mean:', KMath.expected(values));

      // Population: divide by n. Sample: divide by n - 1.
      console.log('Population variance:', KMath.varPopulation(values));
      console.log('Sample variance:', KMath.varSample(values));
      console.log('Population SD:', KMath.SDPopulation(values));
      console.log('Sample SD:', KMath.SDSample(values));

      const ratio = KMath.varSample(values) / KMath.varPopulation(values);
      console.log('Sample / population variance:', ratio, '= n / (n - 1)');
    `),
  },
  {
    label: 'Find outliers with z-scores',
    note: 'Add a second 180 to the list. Neither is reported then, because together they widen the SD.',
    code: code(`
      import { KMath } from '@kanaries/ml';

      const latencies = [98, 102, 97, 105, 99, 101, 100, 103, 96, 180]; // ms
      const LIMIT = 2.5;

      const mean = KMath.expected(latencies);
      const sd = KMath.SDSample(latencies);
      console.log('Mean', mean, 'and SD', sd);

      for (const value of latencies) {
        const z = (value - mean) / sd;
        if (Math.abs(z) > LIMIT) console.warn(value, 'ms is an outlier, z =', z);
      }

      // The outlier also raises the mean and the SD that judge it.
      const rest = latencies.filter(value => value !== 180);
      console.log('Without 180: mean', KMath.expected(rest), 'and SD', KMath.SDSample(rest));
    `),
  },
  {
    label: 'Covariance and correlation',
    note: 'Change a weight to break the pattern, and compare the two measures.',
    code: code(`
      import { KMath } from '@kanaries/ml';

      const height = [1.52, 1.61, 1.68, 1.75, 1.83]; // m
      const weight = [50, 58, 66, 71, 82]; // kg

      // KMath.covariance divides by n, so pair it with the population SD.
      const correlation = (a, b) =>
        KMath.covariance(a, b) / (KMath.SDPopulation(a) * KMath.SDPopulation(b));

      const centimeters = height.map(value => value * 100);
      console.log('Covariance in m:', KMath.covariance(height, weight));
      console.log('Covariance in cm:', KMath.covariance(centimeters, weight));
      // Covariance depends on the unit. Correlation does not.
      console.log('Correlation in m:', correlation(height, weight));
      console.log('Correlation in cm:', correlation(centimeters, weight));
    `),
  },
];

const csrMatrix: Snippet[] = [
  {
    label: 'Look inside the format',
    note: 'Move or add a nonzero value and see which of the three arrays change.',
    code: code(`
      import { CSRMatrix } from '@kanaries/ml';

      const csr = CSRMatrix.fromDense([
        [0, 2, 0, 0],
        [3, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 5],
      ]);

      console.log('shape', csr.shape, 'with', csr.nnz, 'values stored');
      console.log({ data: csr.data, indices: csr.indices, indptr: csr.indptr });

      // Row r uses positions indptr[r] up to indptr[r + 1].
      for (let r = 0; r < csr.nRows; r++) {
        csr.forEachNonZeroInRow(r, (column, value) => {
          console.log('row', r, 'column', column, 'value', value);
        });
      }
      console.log('get(1, 2) =', csr.get(1, 2), 'and get(2, 2) =', csr.get(2, 2));
      console.log('Rows 3 and 0:', csr.selectRows([3, 0]).toDense());
    `),
  },
  {
    label: 'Compare with dense storage',
    note: 'Try other densities. Above about one half, the sparse format needs more numbers than the dense one.',
    code: code(`
      import { CSRMatrix, utils } from '@kanaries/ml';

      const rows = 200, columns = 500;
      const random = utils.createRandomGenerator(1);

      for (const density of [0.01, 0.1, 0.6]) {
        const dense = Array.from({ length: rows }, () =>
          Array.from({ length: columns }, () => (random() < density ? 1 + random() : 0)));
        const csr = CSRMatrix.fromDense(dense);

        // A value and a column index per entry, and one pointer per row.
        const stored = 2 * csr.nnz + rows + 1;
        const share = Math.round(stored / (rows * columns) * 1000) / 10;
        console.log(csr.nnz, 'nonzeros:', stored, 'numbers,', share + '% of dense');
      }
    `),
  },
  {
    label: 'Word counts of documents',
    note: 'Add a document. New words add columns, and the zeros are not stored.',
    code: code(`
      import { CSRMatrix, FeatureExtraction } from '@kanaries/ml';

      const documents = [
        'the tree splits the data',
        'the forest averages many trees',
        'neighbors vote',
      ];
      const vectorizer = new FeatureExtraction.CountVectorizer();
      const counts = vectorizer.fitTransform(documents);
      const words = vectorizer.getFeatureNamesOut();

      console.log('Sparse:', counts instanceof CSRMatrix, 'shape:', counts.shape);
      console.log('Nonzeros:', counts.nnz);
      documents.forEach((text, row) => {
        const found = {};
        counts.forEachNonZeroInRow(row, (column, count) => { found[words[column]] = count; });
        console.log(text, found);
      });
    `),
  },
];

const serialization: Snippet[] = [
  {
    label: 'Save and load a pipeline',
    note: 'The scaler is saved with the classifier, so the loaded model takes raw features.',
    code: code(`
      import { Datasets, Linear, loadModel, makePipeline, utils } from '@kanaries/ml';

      const { X, y } = Datasets.makeMoons({ nSamples: 200, noise: 0.2, randomState: 1 });
      const model = makePipeline(
        new utils.Preprocessing.StandardScaler(),
        new Linear.LogisticRegression(),
      );
      model.fit(X, y);

      const json = JSON.stringify(model); // calls model.toJSON()
      console.log('JSON size:', json.length, 'characters');

      const loaded = loadModel(json);
      const before = model.predictProba(X);
      const after = loaded.predictProba(X);
      const equal = before.every((row, i) => row.every((value, j) => value === after[i][j]));
      console.log('All', X.length, 'predictions equal:', equal);
      console.log('Training accuracy before and after:', model.score(X, y), loaded.score(X, y));
      console.log('First probabilities:', after.slice(0, 3));
    `),
  },
  {
    label: 'Compare model sizes',
    note: 'Change nEstimators: the file of the forest grows with the number of trees.',
    code: code(`
      import { Datasets, Ensemble, Linear, loadModel, Tree } from '@kanaries/ml';

      const { X, y } = Datasets.makeMoons({ nSamples: 400, noise: 0.25, randomState: 1 });
      const models = {
        LogisticRegression: new Linear.LogisticRegression(),
        DecisionTree: new Tree.DecisionTreeClassifier({ randomState: 1 }),
        RandomForest: new Ensemble.RandomForestClassifier({ nEstimators: 50, randomState: 1 }),
      };

      for (const [name, model] of Object.entries(models)) {
        model.fit(X, y);
        const json = JSON.stringify(model);
        const loaded = loadModel(json);
        const equal = String(loaded.predict(X)) === String(model.predict(X));
        console.log(name + ':', json.length / 1000, 'KB, equal predictions:', equal);
      }
    `),
  },
  {
    label: 'Read the saved file',
    note: 'The file holds the parameters and the learned state as plain JSON.',
    code: code(`
      import { Datasets, loadModel, utils } from '@kanaries/ml';

      const centers = [[0, 10], [5, 40]];
      const { X } = Datasets.makeBlobs({ nSamples: 50, centers, randomState: 1 });
      const scaler = new utils.Preprocessing.StandardScaler();
      scaler.fit(X);
      const saved = scaler.toJSON();
      console.log(saved);

      // loadModel also takes the object, and refuses what it does not know.
      console.log('Scaled row:', loadModel(saved).transform([[5, 40]]));
      try {
        loadModel({ ...saved, estimator: 'MyScaler' });
      } catch (error) {
        console.warn(error.message);
      }
    `),
  },
];

// A scan written out here, so that the tree has a fast competitor to beat.
const scan = `
      // Brute force: measure all distances and keep the k smallest.
      const scan = query => data.reduce((best, point, i) => {
        const distance = Metrics.Distance.euclidean(point, query);
        if (best.length === k && distance >= best[k - 1].distance) return best;
        return [...best, { distance, i }].sort((a, b) => a.distance - b.distance).slice(0, k);
      }, []).map(hit => hit.i);`;

const compareWithBruteForce = (tree: 'KDTree' | 'BallTree') => code(`
      import { Metrics, Neighbors, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(1);
      const points = count => Array.from({ length: count }, () => [random(), random()]);
      const data = points(20000), queries = points(300), k = 5;
      const tree = new Neighbors.${tree}(data);
      ${scan}

      const start = performance.now();
      const { indices } = tree.query(queries, k);
      const middle = performance.now();
      const exact = queries.map(scan);
      const end = performance.now();
      const same = exact.filter((row, i) => String(row) === String(indices[i])).length;
      console.log('Same', k, 'neighbors for', same, 'of', queries.length, 'queries');
      console.log('Tree', middle - start, 'ms, brute force', end - middle, 'ms');
    `);

const compareDimensions = (tree: 'KDTree' | 'BallTree') => code(`
      import { Metrics, Neighbors, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(1);
      let data, k = 5;
      ${scan}

      for (const features of [2, 5, 10, 20]) {
        data = Array.from({ length: 4000 }, () => Array.from({ length: features }, random));
        const queries = data.slice(0, 200);
        const tree = new Neighbors.${tree}(data);
        const start = performance.now();
        const { indices } = tree.query(queries, k);
        const middle = performance.now();
        const equal = String(indices) === String(queries.map(scan));
        const scanMs = performance.now() - middle;
        console.log(features, 'features', { equal, treeMs: middle - start, scanMs });
      }
    `);

const kdTree: Snippet[] = [
  { label: 'Compare with brute force', note: `Change the number of points or k. ${TIMES}`, code: compareWithBruteForce('KDTree') },
  { label: 'Add more features', note: DIMENSIONS, code: compareDimensions('KDTree') },
  {
    label: 'Search within a radius',
    note: 'Move the query to a corner such as [0, 0], where fewer points are in reach.',
    code: code(`
      import { Metrics, Neighbors, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(2);
      const data = Array.from({ length: 5000 }, () => [random(), random()]);
      const query = [0.5, 0.5];
      const tree = new Neighbors.KDTree(data);

      for (const radius of [0.01, 0.05, 0.1]) {
        const [found] = tree.queryRadius([query], radius);
        // Count again without the tree.
        const exact = data.filter(point => Metrics.Distance.euclidean(point, query) <= radius);
        console.log('Radius', radius, 'finds', found.length, 'points, a scan', exact.length);
      }

      const { indices, distances } = tree.queryRadius([query], 0.02, true);
      console.log('Sorted by distance:', { indices: indices[0], distances: distances[0] });
    `),
  },
];

const ballTree: Snippet[] = [
  { label: 'Compare with brute force', note: `Change the number of points or k. ${TIMES}`, code: compareWithBruteForce('BallTree') },
  { label: 'Add more features', note: DIMENSIONS, code: compareDimensions('BallTree') },
  {
    label: 'Change the distance',
    note: 'The two metrics can rank neighbors differently. The tree follows the metric it was built with.',
    code: code(`
      import { Neighbors, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(3);
      const data = Array.from({ length: 2000 }, () => [random(), random(), random()]);
      const queries = data.slice(0, 200).map(point => point.map(value => value + 0.01));

      for (const metric of ['euclidean', 'manhattan']) {
        const tree = new Neighbors.BallTree(data, 20, metric);
        const brute = new Neighbors.NearestNeighbors({ algorithm: 'brute', metric });
        brute.fit(data);

        const { indices, distances } = tree.query(queries, 3);
        const equal = String(indices) === String(brute.kneighbors(queries, 3).indices);
        console.log(metric, 'equals brute force:', equal);
        console.log('First query:', { indices: indices[0], distances: distances[0] });
      }
    `),
  },
];

const nearestNeighbors: Snippet[] = [
  {
    label: 'Find similar items',
    note: 'Search the drinks without the scaler and compare the neighbors.',
    code: code(`
      import { Neighbors, utils } from '@kanaries/ml';

      const names = ['espresso', 'latte', 'cappuccino', 'green tea', 'black tea', 'cocoa'];
      // Caffeine in mg, energy in kcal, sugar in g.
      const drinks = [
        [63, 1, 0], [63, 190, 17], [63, 120, 10], [28, 2, 0], [47, 2, 0], [5, 190, 24],
      ];

      // Scale first: otherwise the feature with the largest numbers decides.
      const scaler = new utils.Preprocessing.StandardScaler();
      const search = new Neighbors.NearestNeighbors({ nNeighbors: 2 });
      search.fit(scaler.fitTransform(drinks));

      // Without a query, each row finds its neighbors among the other rows.
      const { distances, indices } = search.kneighbors();
      names.forEach((name, i) => {
        const found = indices[i].map(j => names[j]);
        console.log(name + ':', found, 'at', distances[i]);
      });
    `),
  },
  {
    label: 'Compare the algorithms',
    note: 'All algorithms are exact, so only the time differs. Try more features. Times vary with your device.',
    code: code(`
      import { Datasets, Neighbors } from '@kanaries/ml';

      const { X } = Datasets.makeBlobs({ nSamples: 1000, nFeatures: 3, randomState: 1 });
      let expected;

      for (const algorithm of ['brute', 'kdTree', 'ballTree', 'auto']) {
        const search = new Neighbors.NearestNeighbors({ algorithm, nNeighbors: 5 });
        search.fit(X);
        const start = performance.now();
        const { indices } = search.kneighbors();
        const ms = performance.now() - start;
        expected ??= String(indices);
        const same = String(indices) === expected;
        console.log(algorithm + ':', ms, 'ms, same neighbors as brute:', same);
      }
    `),
  },
  {
    label: 'Neighbors within a radius',
    note: 'Change the radius or the query positions.',
    code: code(`
      import { Neighbors } from '@kanaries/ml';

      const stations = [[0], [2], [3], [7], [7.5], [15]]; // km along a line
      const search = new Neighbors.NearestNeighbors({ radius: 1.5, algorithm: 'kdTree' });
      search.fit(stations);

      // k neighbors always returns k rows. A radius returns as many as there are, even none.
      const query = [[2.4], [7.2], [11]];
      console.log('2 nearest:', search.kneighbors(query, 2));
      console.log('Within 1.5 km:', search.radiusNeighbors(query));
      console.log('Within 5 km, indices only:', search.radiusNeighbors(query, 5, false));
    `),
  },
];

const bernoulliRBM: Snippet[] = [
  {
    label: 'Learn two patterns',
    note: 'Lower nIter to 1 and the hidden units no longer tell the patterns apart.',
    code: code(`
      import { NeuralNetwork, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(1);
      const patterns = [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]];
      // 200 rows: one of the patterns, with about 5% of the bits flipped.
      const X = Array.from({ length: 200 }, (_, i) =>
        patterns[i % 2].map(bit => (random() < 0.05 ? 1 - bit : bit)));

      const rbm = new NeuralNetwork.BernoulliRBM({
        nComponents: 2, learningRate: 0.1, batchSize: 10, nIter: 100, randomState: 1,
      });
      rbm.fit(X);

      const damaged = [[1, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0]];
      console.log('Hidden unit probabilities of the clean patterns:', rbm.transform(patterns));
      console.log('With one bit flipped:', rbm.transform(damaged));
    `),
  },
  {
    label: 'Repair a damaged pattern',
    note: 'Damage more bits and see when the reconstruction switches to the other pattern.',
    code: code(`
      import { NeuralNetwork } from '@kanaries/ml';

      const patterns = [[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]];
      const X = Array.from({ length: 200 }, (_, i) => patterns[i % 2]);
      const rbm = new NeuralNetwork.BernoulliRBM({ nComponents: 2, nIter: 100, randomState: 1 });
      rbm.fit(X);

      // gibbs() samples hidden units, then visible bits. Average many samples.
      function reconstruct(row, samples = 500) {
        const drawn = rbm.gibbs(Array.from({ length: samples }, () => row));
        const mean = bit => drawn.reduce((sum, sample) => sum + sample[bit], 0) / samples;
        return row.map((_, bit) => mean(bit));
      }

      for (const damaged of [[1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1]]) {
        console.log(damaged, 'becomes', reconstruct(damaged));
      }
    `),
  },
];

const classifierChain: Snippet[] = [
  {
    label: 'Chain or independent models',
    note: 'Change the thresholds in label so that label 1 no longer depends on label 0, and the gap closes.',
    code: code(`
      import { Linear, MultiOutput, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(1);
      const sample = count =>
        Array.from({ length: count }, () => [random() * 4 - 2, random() * 4 - 2]);
      // Label 1 has another threshold when label 0 is set.
      const label = ([a, b]) => (a > 0 ? [1, Number(b > -1)] : [0, Number(b > 1)]);

      const X = sample(400), testX = sample(400);
      const estimator = new Linear.LogisticRegression();
      const models = {
        independent: new MultiOutput.MultiOutputClassifier({ estimator }),
        chain: new MultiOutput.ClassifierChain({ estimator, order: [0, 1] }),
      };
      for (const [name, model] of Object.entries(models)) {
        model.fit(X, X.map(label));
        console.log(name + ', both labels right:', model.score(testX, testX.map(label)));
      }
    `),
  },
  {
    label: 'Change the order',
    note: 'Label 0 comes first in the better order, because label 1 depends on it.',
    code: code(`
      import { Linear, MultiOutput, utils } from '@kanaries/ml';

      const random = utils.createRandomGenerator(1);
      const sample = count =>
        Array.from({ length: count }, () => [random() * 4 - 2, random() * 4 - 2]);
      const label = ([a, b]) => (a > 0 ? [1, Number(b > -1)] : [0, Number(b > 1)]);
      const X = sample(400), testX = sample(400), testY = testX.map(label);
      const estimator = new Linear.LogisticRegression();

      // Label 1 depends on label 0, so label 0 should come first.
      for (const order of [[0, 1], [1, 0]]) {
        const chain = new MultiOutput.ClassifierChain({ estimator, order });
        chain.fit(X, X.map(label));
        const predicted = chain.predict(testX);
        const share = k => predicted.filter((row, i) => row[k] === testY[i][k]).length / 400;
        console.log('Order', order, 'label 0 right:', share(0), 'label 1 right:', share(1));
        console.log('Both right:', chain.score(testX, testY));
      }
    `),
  },
];

const pages: Record<string, Snippet[]> = {
  'algebra-cell': algebra,
  'matrix-cell': matrix,
  'kmath-cell': kmath,
  'csr-matrix': csrMatrix,
  'model-serialization': serialization,
  'kd-tree': kdTree,
  'ball-tree': ballTree,
  'nearest-neighbors': nearestNeighbors,
  'bernoulli-rbm': bernoulliRBM,
  'classifier-chain': classifierChain,
};

export function getSnippets(id: string): Snippet[] {
  return pages[id];
}
