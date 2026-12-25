import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import matter from 'gray-matter';
import remarkGfm from 'remark-gfm';
import remarkMdx from 'remark-mdx';
import remarkParse from 'remark-parse';
import remarkStringify from 'remark-stringify';
import ts from 'typescript';
import { unified } from 'unified';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DOCS_ROOT = path.resolve(SCRIPT_DIR, '..');
const REPO_ROOT = path.resolve(DOCS_ROOT, '..');
const DEFAULT_CONTENT_ROOT = path.join(DOCS_ROOT, 'content', 'docs');
const DEFAULT_PUBLIC_ROOT = path.join(DOCS_ROOT, 'public');
const DEMO_FAMILIES_ROOT = path.join(DOCS_ROOT, 'components', 'demo', 'families');
const DEFAULT_SITE_URL = 'https://ml.kanaries.net';

const ESSENTIAL_GUIDE_ORDER = [
  '/docs/sklearn-equivalents',
  '/docs/guides/javascript-ml-libraries-comparison',
  '/docs/guides/edge-and-web-workers-ml',
  '/docs/guides/migrating-sklearn-pipeline-to-typescript',
  '/docs/guides/isolation-forest',
  '/docs/guides/outlier-methods',
  '/docs/guides/find-outliers-csv',
  '/docs/guides/choose-polynomial-degree',
  '/docs/guides/outliers-regression',
  '/docs/guides/customer-segmentation-csv',
  '/docs/guides/rfm-vs-kmeans',
];

const INTERACTIVE_TOOLS = [
  {
    name: 'Outlier Calculator',
    path: '/tools/outlier-calculator',
    description: 'Detect CSV or number-list outliers with IQR (1.5x Tukey fences), Z-score, Modified Z-score, Grubbs test (alpha=0.05), and multivariate Isolation Forest.',
  },
  {
    name: 'Quadratic Regression Calculator',
    path: '/tools/quadratic-regression-calculator',
    description: 'Fit y = ax^2 + bx + c to CSV data, recover standard coefficients and vertex (h, k), check R^2 and holdout RMSE, and export JS/Python code.',
  },
  {
    name: 'Linear & Ridge Regression Calculator',
    path: '/tools/linear-regression-calculator',
    description: 'Fit single or multi-feature OLS and L2 Ridge regression on CSV data with R^2, Adjusted R^2, RMSE, coefficients, and residuals.',
  },
  {
    name: 'Logistic Regression Calculator',
    path: '/tools/logistic-regression-calculator',
    description: 'Fit binary logistic regression on CSV data with odds ratios, sigmoid/decision boundary charts, and instant predictions.',
  },
  {
    name: 'Polynomial Regression Calculator',
    path: '/tools/polynomial-regression-calculator',
    description: 'Compare degree 1-6 polynomial curves on CSV data with fixed 80/20 holdout RMSE and residual plots.',
  },
  {
    name: 'Confusion Matrix & F1 Calculator',
    path: '/tools/confusion-matrix-calculator',
    description: 'Compute accuracy, precision, recall, specificity, F1 (macro/micro/weighted), MCC, and Cohen kappa for 2-class or multiclass predictions.',
  },
  {
    name: 'ROC-AUC & PR Curve Calculator',
    path: '/tools/roc-auc-calculator',
    description: 'Plot ROC and Precision-Recall curves from CSV scores, tune thresholds, find Youden J and Best F1, and compute Brier score.',
  },
  {
    name: 'Customer Segmentation & RFM Tool',
    path: '/tools/customer-segmentation',
    description: 'Segment numeric customer CSVs or raw transaction logs (RFM) using K-Means directly in the browser.',
  },
];

const INTERACTIVE_PLAYGROUNDS = [
  {
    name: 'Neural network playground',
    path: '/playground/neural-network',
    description: 'Train a small network on 2D points, change its layers and neurons, and watch the boundary, the loss curve and the weights respond.',
  },
  {
    name: 'Gradient boosting and XGBoost visualization',
    path: '/playground/gradient-boosting',
    description: 'Add one tree at a time, see the residuals it is fitted to, and find the round where the holdout error is lowest.',
  },
  {
    name: 'SVM visualization',
    path: '/playground/svm',
    description: 'Change the kernel, C and gamma, and see the margin and the support vectors that alone decide the boundary.',
  },
  {
    name: 'DBSCAN visualization',
    path: '/playground/dbscan',
    description: 'Replay DBSCAN one neighborhood at a time, choose eps from a k-distance plot, and compare the clusters with K-Means and HDBSCAN.',
  },
  {
    name: 'Isolation Forest visualization',
    path: '/playground/isolation-forest',
    description: 'Step through the random cuts that isolate an outlier or a typical point, and see how trees and contamination change the scores.',
  },
  {
    name: 'Manifold learning visualization',
    path: '/playground/manifold-learning',
    description: 'Unroll a swiss roll with Isomap, LLE, t-SNE, MDS and spectral embedding, and measure which neighborhoods survive.',
  },
  {
    name: 'Classifier Decision Boundaries',
    path: '/playground/classifier-boundaries',
    description: 'Fit more than twenty classifiers to the same labeled points and compare their decision regions and holdout accuracy.',
  },
  {
    name: 'PCA Visualization Playground',
    path: '/playground/pca',
    description: 'Inspect explained variance, principal axes, and interactive 2D projections on multivariate data.',
  },
  {
    name: 'KNN Visualization Playground',
    path: '/playground/knn',
    description: 'Draw labeled points and inspect live k-Nearest Neighbors decision boundaries, metrics, and weighted voting.',
  },
  {
    name: 'Gradient Descent Visualization',
    path: '/playground/gradient-descent',
    description: 'Compare SGD, Momentum, and Adam optimization trajectories on convex and non-convex surfaces.',
  },
  {
    name: 'K-Means Clustering Playground',
    path: '/playground/kmeans',
    description: 'Step through centroid initialization, cluster assignments, and inertia updates on blobs and moons.',
  },
  {
    name: 'Decision Tree Visualization',
    path: '/playground/decision-tree',
    description: 'Tune depth and split criteria while connecting 2D decision regions to the fitted tree rules.',
  },
  {
    name: 'Random Forest Playground',
    path: '/playground/random-forest',
    description: 'Compare a single decision tree against a bootstrap-aggregated Random Forest on noisy classes.',
  },
];

const NAMESPACE_TO_SUBPATH = {
  Algebra: 'algebra',
  Base: 'base',
  Bayes: 'bayes',
  Calibration: 'calibration',
  Clusters: 'clusters',
  Compose: 'compose',
  Covariance: 'covariance',
  CrossDecomposition: 'cross_decomposition',
  Data: 'data',
  Datasets: 'datasets',
  Decomposition: 'decomposition',
  DiscriminantAnalysis: 'discriminant_analysis',
  Dummy: 'dummy',
  Ensemble: 'ensemble',
  FeatureExtraction: 'feature_extraction',
  FeatureSelection: 'feature_selection',
  GaussianProcess: 'gaussian_process',
  Impute: 'impute',
  Isotonic: 'isotonic',
  Kernel: 'kernel',
  KMath: 'math',
  Linear: 'linear',
  Manifold: 'manifold',
  Matrix: 'matrix',
  Metrics: 'metrics',
  Mixture: 'mixture',
  MLPipeline: 'pipeline',
  Multiclass: 'multiclass',
  MultiOutput: 'multioutput',
  Neighbors: 'neighbors',
  NeuralNetwork: 'neural_network',
  RandomProjection: 'random_projection',
  SemiSupervised: 'semi_supervised',
  SVM: 'svm',
  Tree: 'tree',
  utils: 'utils',
};

const NAMESPACE_TO_DOC_SLUG = {
  ...NAMESPACE_TO_SUBPATH,
  DiscriminantAnalysis: 'discriminant-analysis',
  KMath: 'KMath',
};

let cachedAstModules = null;

const MARKDOWN_EXTENSIONS = new Set(['.md', '.mdx']);

function toPosix(value) {
  return value.split(path.sep).join('/');
}

function normalizeSiteUrl(value) {
  return (value || DEFAULT_SITE_URL).replace(/\/$/, '');
}

function markdownPathFor(sourceRelative, htmlPath) {
  const sourceName = path.posix.basename(sourceRelative);
  const isIndex = /^index\.mdx?$/i.test(sourceName);
  const normalizedHtmlPath = htmlPath === '/' ? '' : htmlPath.replace(/\/$/, '');

  return isIndex ? `${normalizedHtmlPath}/index.html.md` : `${normalizedHtmlPath}.md`;
}

async function walkMarkdownFiles(directory) {
  const result = [];
  const entries = await fs.readdir(directory, { withFileTypes: true });

  for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    const absolutePath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      result.push(...await walkMarkdownFiles(absolutePath));
    } else if (MARKDOWN_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
      result.push(absolutePath);
    }
  }

  return result;
}

async function readJsonIfPresent(filePath) {
  try {
    return JSON.parse(await fs.readFile(filePath, 'utf8'));
  } catch (error) {
    if (error && error.code === 'ENOENT') return null;
    throw error;
  }
}

function sourceRelativeToSlugs(sourceRelative) {
  const withoutExtension = sourceRelative.replace(/\.mdx?$/i, '');
  const parts = withoutExtension.split('/');
  if (parts.at(-1)?.toLowerCase() === 'index') parts.pop();
  return parts;
}

function getAttribute(node, name, sourceRelative) {
  const attribute = node.attributes.find(
    (candidate) => candidate.type === 'mdxJsxAttribute' && candidate.name === name,
  );
  if (!attribute) {
    throw new Error(`${sourceRelative}: <${node.name}> is missing the ${name} property.`);
  }
  if (typeof attribute.value === 'string') return attribute.value;
  if (!attribute.value || attribute.value.type !== 'mdxJsxAttributeValueExpression') {
    throw new Error(`${sourceRelative}: <${node.name}> has an unsupported ${name} property.`);
  }

  const expression = attribute.value.data?.estree?.body?.[0]?.expression;
  if (expression?.type === 'Literal' && typeof expression.value === 'string') {
    return expression.value;
  }
  if (
    expression?.type === 'TaggedTemplateExpression'
    && expression.tag?.type === 'MemberExpression'
    && expression.tag.object?.name === 'String'
    && expression.tag.property?.name === 'raw'
    && expression.quasi?.expressions?.length === 0
    && expression.quasi?.quasis?.length === 1
  ) {
    return expression.quasi.quasis[0].value.raw;
  }

  throw new Error(
    `${sourceRelative}: <${node.name}> must use a string literal or String.raw template for ${name}.`,
  );
}

function text(value) {
  return { type: 'text', value };
}

function paragraph(value) {
  return { type: 'paragraph', children: [text(value)] };
}

function interactiveNotice(description, record, siteUrl) {
  return [{
    type: 'blockquote',
    children: [{
      type: 'paragraph',
      children: [
        text(description),
        text(' '),
        { type: 'link', url: `${siteUrl}${record.htmlPath}`, children: [text('Open the HTML page')] },
        text('.'),
      ],
    }],
  }];
}

/** Title and summary of every demo in components/demo/families, by id. */
const ALGORITHM_DEMOS = new Map((await Promise.all(
  (await fs.readdir(DEMO_FAMILIES_ROOT)).map((family) => readJsonIfPresent(path.join(DEMO_FAMILIES_ROOT, family, 'demos.json'))),
)).flatMap((demos) => demos ?? []).map((demo) => [demo.id, demo]));

function componentToMarkdown(node, record, siteUrl) {
  if (node.name === 'AlgorithmDemo') {
    const id = getAttribute(node, 'id', record.sourceRelative);
    const demo = ALGORITHM_DEMOS.get(id);
    if (!demo) throw new Error(`${record.sourceRelative}: <AlgorithmDemo> has unknown id="${id}".`);
    return interactiveNotice(
      `The HTML version includes an interactive demo, ${demo.title}, powered by @kanaries/ml. ${demo.summary}`,
      record,
      siteUrl,
    );
  }

  if (node.name === 'AlgorithmComparison') {
    const title = getAttribute(node, 'title', record.sourceRelative);
    const pythonCode = getAttribute(node, 'pythonCode', record.sourceRelative);
    const tsCode = getAttribute(node, 'tsCode', record.sourceRelative);

    return [
      { type: 'heading', depth: 3, children: [text(`${title}: Python and JavaScript / TypeScript`)] },
      paragraph('The Python example uses scikit-learn; the TypeScript example uses @kanaries/ml in browser or Node.js runtimes.'),
      { type: 'heading', depth: 4, children: [text('Python (scikit-learn)')] },
      { type: 'code', lang: 'python', value: pythonCode },
      { type: 'heading', depth: 4, children: [text('JavaScript / TypeScript (@kanaries/ml)')] },
      { type: 'code', lang: 'ts', value: tsCode },
    ];
  }

  if (node.name === 'DecisionTreePlayground') {
    const task = getAttribute(node, 'task', record.sourceRelative);
    const variant = getAttribute(node, 'variant', record.sourceRelative);
    const modelNames = {
      'decision:classification': 'Decision Tree Classifier',
      'decision:regression': 'Decision Tree Regressor',
      'extra:classification': 'Extra Tree Classifier',
      'extra:regression': 'Extra Tree Regressor',
    };
    const modelName = modelNames[`${variant}:${task}`];

    if (!modelName) {
      throw new Error(
        `${record.sourceRelative}: <DecisionTreePlayground> has unsupported task="${task}" and variant="${variant}".`,
      );
    }

    return interactiveNotice(
      `The HTML version includes an interactive ${modelName} playground. You can tune the tree depth, split constraints, dataset noise, and criterion; add observations; and inspect the fitted predictions and tree structure. The guide, runnable example, and API reference continue below.`,
      record,
      siteUrl,
    );
  }

  if (node.name === 'RegressionPlayground') {
    const algorithm = getAttribute(node, 'algorithm', record.sourceRelative);
    const modelNames = {
      linear: 'Linear Regression',
      polynomial: 'Polynomial Regression',
      ridge: 'Ridge Regression',
      lasso: 'Lasso Regression',
      elasticNet: 'ElasticNet',
      robust: 'Robust Regression',
      bayesian: 'Bayesian Regression',
      glm: 'Generalized Linear Models',
      randomForest: 'Random Forest Regression',
      bagging: 'Bagging Regression',
      extraTrees: 'Extra Trees Regression',
      adaBoost: 'AdaBoost Regression',
      gradientBoosting: 'Gradient Boosting Regression',
      xgboost: 'XGBoost Regression',
      knn: 'K-Neighbors Regression',
      radiusNeighbors: 'Radius-Neighbors Regression',
      linearSvr: 'Linear SVR',
      kernelRidge: 'Kernel Ridge Regression',
      pls: 'PLS Regression',
      transformedTarget: 'Transformed-Target Regression',
      regressorChain: 'Regressor Chain',
      mlp: 'Multi-Layer Perceptron Regression',
      gaussianProcess: 'Gaussian Process Regression',
      isotonic: 'Isotonic Regression',
      nystroem: 'Nyström Kernel Approximation',
      rbfSampler: 'RBFSampler Kernel Approximation',
    };
    const modelName = modelNames[algorithm];

    if (!modelName) {
      throw new Error(
        `${record.sourceRelative}: <RegressionPlayground> has unsupported algorithm="${algorithm}".`,
      );
    }

    return interactiveNotice(
      `The HTML version includes an interactive ${modelName} playground powered by @kanaries/ml. You can change the dataset, noise, and model controls; add observations; and inspect live predictions plus train and holdout metrics. The runnable guide and API reference continue below.`,
      record,
      siteUrl,
    );
  }

  const interactiveDescriptions = {
    ClassifierBoundaryPlayground: 'In the interactive decision map, change the training points or classifier parameters to see the fitted regions and holdout accuracy.',
    EMeansPlayground: 'The HTML page includes a live E-Means, Lloyd and MiniBatchKMeans comparison. Switch the data, pass budget and cluster revival setting to inspect held-out error.',
    ClusteringComparison: 'The HTML version includes an interactive comparison of clustering algorithms. The agent-readable algorithm links and selection guidance continue below.',
    ClusteringPlayground: 'The HTML version includes a live clustering playground powered by @kanaries/ml. You can change the dataset and algorithm parameters, add observations, and inspect fitted clusters, noise labels, centers, or exemplars. The runnable guide and API reference continue below.',
    KMeansPlayground: 'The HTML version includes an interactive K-Means playground. You can step through Lloyd iterations, change the data and cluster count, add observations, and compare the animation with a live @kanaries/ml fit. The runnable guide and API reference continue below.',
    LogisticRegressionDemo: 'The HTML version includes an interactive logistic regression visualization. The complete runnable example and API details are included in this Markdown page.',
    KnnPlayground: 'The HTML version includes an interactive KNN map. You can draw labeled points, move a query, and compare k, distance metrics, and vote weights.',
    PcaPlayground: 'The HTML version includes an interactive PCA playground. You can paste multidimensional data and inspect the explained variance and the principal axes.',
    RandomForestPlayground: 'The HTML version includes an interactive comparison of a single decision tree with a random forest on noisy data.',
    CrossValidationPlayground: 'The HTML version includes an interactive split visualizer. You can compare KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, GroupShuffleSplit, and TimeSeriesSplit, and check each fold for class drift and leakage.',
    ConfusionMatrixCalculator: 'The HTML version includes an interactive confusion matrix calculator for counts or pasted label pairs.',
    RocAucCalculator: 'The HTML version includes an interactive ROC and precision-recall calculator for pasted labels and scores.',
    TfidfCalculator: 'The HTML version includes an interactive TF-IDF calculator. You can edit the documents and see the weight of every term.',
    IsolationForestDemo: 'The HTML version includes an interactive Isolation Forest anomaly scoring demo. The complete runnable example and evaluation guidance continue below.',
  };
  const description = interactiveDescriptions[node.name];
  if (description) {
    return interactiveNotice(description, record, siteUrl);
  }

  throw new Error(
    `${record.sourceRelative}: no agent Markdown renderer is registered for <${node.name}>.`,
  );
}

function transformMdxNodes(children, record, siteUrl) {
  return children.flatMap((node) => {
    if (node.type === 'mdxjsEsm') return [];
    if (node.type === 'mdxJsxFlowElement') {
      return componentToMarkdown(node, record, siteUrl);
    }
    if (
      node.type === 'mdxJsxTextElement'
      || node.type === 'mdxFlowExpression'
      || node.type === 'mdxTextExpression'
    ) {
      throw new Error(
        `${record.sourceRelative}: unsupported MDX node ${node.type}${node.name ? ` <${node.name}>` : ''}.`,
      );
    }
    if (Array.isArray(node.children)) {
      node.children = transformMdxNodes(node.children, record, siteUrl);
    }
    return [node];
  });
}

function splitLink(url) {
  const hashIndex = url.indexOf('#');
  if (hashIndex === -1) return { pathname: url, hash: '' };
  return { pathname: url.slice(0, hashIndex), hash: url.slice(hashIndex) };
}

function findRelativePage(record, pathname, recordsBySource) {
  const decodedPath = decodeURIComponent(pathname).replace(/[?#].*$/, '');
  const currentDirectory = path.posix.dirname(record.sourceRelative);
  const resolved = path.posix.normalize(path.posix.join(currentDirectory, decodedPath));
  const extension = path.posix.extname(resolved).toLowerCase();
  const candidates = MARKDOWN_EXTENSIONS.has(extension)
    ? [resolved]
    : [`${resolved}.md`, `${resolved}.mdx`, `${resolved}/index.md`, `${resolved}/index.mdx`];

  for (const candidate of candidates) {
    const page = recordsBySource.get(candidate);
    if (page) return page;
  }
  return null;
}

function rewriteInternalLinks(tree, record, recordsBySource, recordsByHtmlPath) {
  const visitNode = (node) => {
    if (node.type === 'link' || node.type === 'definition') {
      const url = node.url;
      if (
        typeof url === 'string'
        && url
        && !url.startsWith('#')
        && !/^[a-z][a-z\d+.-]*:/i.test(url)
        && !url.startsWith('//')
      ) {
        const { pathname, hash } = splitLink(url);
        let target = null;
        if (pathname.startsWith('/docs')) {
          target = recordsByHtmlPath.get(pathname.replace(/\/$/, ''));
        } else if (!pathname.startsWith('/')) {
          target = findRelativePage(record, pathname, recordsBySource);
        }
        if (target) node.url = `${target.markdownPath}${hash}`;
      }
    }

    if (Array.isArray(node.children)) {
      for (const child of node.children) visitNode(child);
    }
  };

  visitNode(tree);
}

function yamlString(value) {
  return JSON.stringify(value);
}

function serializeAgentMarkdown(record, markdownBody, siteUrl) {
  const metadata = [
    '---',
    `title: ${yamlString(record.title)}`,
    `description: ${yamlString(record.description)}`,
    `canonical_url: ${yamlString(`${siteUrl}${record.htmlPath}`)}`,
    `markdown_url: ${yamlString(`${siteUrl}${record.markdownPath}`)}`,
    '---',
    '',
  ].join('\n');

  return `${metadata}${markdownBody.trim()}\n`;
}

async function renderPage(record, catalog, siteUrl) {
  const processor = unified()
    .use(remarkParse)
    .use(remarkMdx)
    .use(remarkGfm)
    .use(remarkStringify, {
      bullet: '-',
      fences: true,
      listItemIndent: 'one',
    });
  const tree = processor.parse(record.body);
  tree.children = transformMdxNodes(tree.children, record, siteUrl);
  rewriteInternalLinks(tree, record, catalog.bySource, catalog.byHtmlPath);

  if (!tree.children.some((node) => node.type === 'heading' && node.depth === 1)) {
    tree.children.unshift({ type: 'heading', depth: 1, children: [text(record.title)] });
  }

  return serializeAgentMarkdown(record, processor.stringify(tree), siteUrl);
}

async function buildCatalog(contentRoot) {
  const files = await walkMarkdownFiles(contentRoot);
  const records = [];

  for (const absolutePath of files) {
    const sourceRelative = toPosix(path.relative(contentRoot, absolutePath));
    const raw = await fs.readFile(absolutePath, 'utf8');
    const parsed = matter(raw);
    if (typeof parsed.data.title !== 'string' || !parsed.data.title.trim()) {
      throw new Error(`${sourceRelative}: frontmatter title is required.`);
    }
    if (typeof parsed.data.description !== 'string' || !parsed.data.description.trim()) {
      throw new Error(`${sourceRelative}: frontmatter description is required.`);
    }

    const slugs = sourceRelativeToSlugs(sourceRelative);
    const htmlPath = slugs.length === 0 ? '/docs' : `/docs/${slugs.join('/')}`;
    const markdownPath = markdownPathFor(sourceRelative, htmlPath);

    records.push({
      sourceAbsolute: absolutePath,
      sourceRelative,
      sourceBaseName: path.posix.basename(sourceRelative).replace(/\.mdx?$/i, ''),
      slugs,
      htmlPath,
      markdownPath,
      outputRelative: markdownPath.replace(/^\//, ''),
      title: parsed.data.title.trim(),
      description: parsed.data.description.trim().replace(/\s+/g, ' '),
      body: parsed.content,
    });
  }

  return {
    records,
    bySource: new Map(records.map((record) => [record.sourceRelative, record])),
    byHtmlPath: new Map(records.map((record) => [record.htmlPath, record])),
  };
}

function pageOrder(record, metaPages) {
  if (record.sourceBaseName === 'index') return -1;
  const index = metaPages.indexOf(record.sourceBaseName);
  return index === -1 ? Number.MAX_SAFE_INTEGER : index;
}

function llmsListItem(record, siteUrl) {
  return `- [${record.title}](${siteUrl}${record.markdownPath}): ${record.description}`;
}

function essentialGuideRank(htmlPath) {
  const idx = ESSENTIAL_GUIDE_ORDER.indexOf(htmlPath);
  return idx === -1 ? Number.MAX_SAFE_INTEGER : idx;
}

async function parseCoverageReport() {
  try {
    const raw = await fs.readFile(path.join(DOCS_ROOT, 'coverage-vs-sklearn.md'), 'utf8');
    const est = raw.match(/\|\s*estimator\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%/i);
    const trans = raw.match(/\|\s*transformer\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%/i);
    return {
      sklearnVersion: '1.5.2',
      estimators: est
        ? { covered: Number(est[1]), total: Number(est[2]), percent: Number(est[3]) }
        : null,
      transformers: trans
        ? { covered: Number(trans[1]), total: Number(trans[2]), percent: Number(trans[3]) }
        : null,
    };
  } catch {
    return null;
  }
}

async function parseSklearnEquivalents(contentRoot) {
  const map = new Map();
  try {
    const raw = await fs.readFile(path.join(contentRoot, 'sklearn-equivalents.mdx'), 'utf8');
    const rowRe = /^\|\s*`([^`]+)`\s*\|\s*\[`([^`]+)`\]\(([^)]+)\)\s*\|\s*(.+?)\s*\|$/gm;
    for (const match of raw.matchAll(rowRe)) {
      const sklearnApi = match[1].trim();
      const jsRef = match[2].trim();
      const docPath = match[3].trim();
      const notes = match[4].trim();
      const parts = jsRef.split('.');
      const shortName = parts.at(-1)?.trim();
      if (shortName) {
        map.set(shortName, { sklearnEquivalent: sklearnApi, docPath, notes });
      }
      map.set(jsRef, { sklearnEquivalent: sklearnApi, docPath, notes });
    }
  } catch {
    // Optional when running against minimal fixture directories in unit tests.
  }
  return map;
}

function resolveTypeName(checker, type) {
  return checker.typeToString(type, undefined, ts.TypeFormatFlags.NoTruncation).replace(/\s+/g, ' ');
}

function extractConstructorOptions(checker, classType) {
  const signatures = classType.getConstructSignatures();
  if (signatures.length === 0) return [];
  // Prefer the canonical single-props-object overload over deprecated positional overloads.
  const propsSignature =
    signatures.find((sig) => {
      const params = sig.getParameters();
      if (params.length !== 1) return false;
      const paramType = checker.getTypeOfSymbolAtLocation(params[0], params[0].valueDeclaration ?? params[0].declarations?.[0]);
      const nonNullable = paramType.getNonNullableType();
      return nonNullable.getProperties().length > 0 && !checker.isArrayType(nonNullable);
    }) ?? signatures[0];

  const params = propsSignature.getParameters();
  if (params.length === 0) return [];
  const firstParam = params[0];
  const firstDecl = firstParam.valueDeclaration ?? firstParam.declarations?.[0];
  const firstType = checker.getTypeOfSymbolAtLocation(firstParam, firstDecl).getNonNullableType();
  const objectType = firstType.isUnion()
    ? firstType.types.find((t) => t.getProperties().length > 0 && !(t.flags & ts.TypeFlags.NumberLike) && !(t.flags & ts.TypeFlags.StringLike))
    : firstType;

  if (!objectType || checker.isArrayType(objectType) || (objectType.flags & (ts.TypeFlags.Primitive | ts.TypeFlags.Any))) {
    return params.map((param) => {
      const decl = param.valueDeclaration ?? param.declarations?.[0];
      const optional = Boolean(param.flags & ts.SymbolFlags.Optional) || Boolean(decl && ts.isParameter(decl) && (decl.questionToken || decl.initializer));
      const pType = decl ? resolveTypeName(checker, checker.getTypeOfSymbolAtLocation(param, decl)) : 'unknown';
      return { name: param.getName(), type: pType, optional };
    });
  }

  return objectType.getProperties().map((prop) => {
    const decl = prop.valueDeclaration ?? prop.declarations?.[0];
    const optional = Boolean(prop.flags & ts.SymbolFlags.Optional);
    const propType = decl ? resolveTypeName(checker, checker.getTypeOfSymbolAtLocation(prop, decl)) : 'unknown';
    return { name: prop.getName(), type: propType, optional };
  });
}

function extractClassMethods(checker, instanceType) {
  const methods = [];
  for (const prop of instanceType.getProperties()) {
    const name = prop.getName();
    if (name.startsWith('_')) continue;
    const decl = prop.valueDeclaration ?? prop.declarations?.[0];
    if (decl && (ts.getCombinedModifierFlags(decl) & (ts.ModifierFlags.Private | ts.ModifierFlags.Protected))) continue;
    const type = decl ? checker.getTypeOfSymbolAtLocation(prop, decl) : null;
    if (type && type.getCallSignatures().length > 0) {
      methods.push(name);
    }
  }
  return methods.sort();
}

function extractAstModules() {
  if (cachedAstModules) return cachedAstModules;
  const entryPath = path.join(REPO_ROOT, 'src', 'index.ts');
  const program = ts.createProgram([entryPath], {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    strict: false,
    skipLibCheck: true,
    noEmit: true,
  });
  const checker = program.getTypeChecker();
  const sourceFile = program.getSourceFile(entryPath);
  if (!sourceFile) return [];
  const rootSymbol = checker.getSymbolAtLocation(sourceFile);
  if (!rootSymbol) return [];

  const modules = [];
  const rootExports = checker.getExportsOfModule(rootSymbol);

  for (const exp of rootExports) {
    const nsName = exp.getName();
    const resolved = exp.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(exp) : exp;
    const subpath = NAMESPACE_TO_SUBPATH[nsName];
    if (!subpath) continue;

    const nsExports = resolved.exports ? checker.getExportsOfModule(resolved) : [];
    const symbols = [];
    for (const sym of nsExports) {
      const symName = sym.getName();
      if (symName === 'default' || symName.startsWith('_')) continue;
      const target = sym.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(sym) : sym;
      const decl = target.valueDeclaration ?? target.declarations?.[0];
      if (!decl) continue;
      const symType = checker.getTypeOfSymbolAtLocation(target, decl);
      const constructSigs = symType.getConstructSignatures();
      if (constructSigs.length > 0) {
        const instanceType = constructSigs[0].getReturnType();
        const methods = extractClassMethods(checker, instanceType);
        symbols.push({
          name: symName,
          kind: 'class',
          constructorOptions: extractConstructorOptions(checker, symType),
          methods,
          supportsSerialization: methods.includes('toJSON'),
        });
      } else if (symType.getCallSignatures().length > 0) {
        symbols.push({
          name: symName,
          kind: 'function',
        });
      } else if (target.exports && target.exports.size > 0) {
        const nested = [];
        for (const nestedSym of checker.getExportsOfModule(target)) {
          const nName = nestedSym.getName();
          if (nName === 'default' || nName.startsWith('_')) continue;
          nested.push(nName);
        }
        symbols.push({
          name: symName,
          kind: 'namespace',
          members: nested.sort(),
        });
      }
    }

    modules.push({
      namespace: nsName,
      subpath,
      docSlug: NAMESPACE_TO_DOC_SLUG[nsName] ?? subpath,
      symbols: symbols.sort((a, b) => a.name.localeCompare(b.name)),
    });
  }

  cachedAstModules = modules.sort((a, b) => a.namespace.localeCompare(b.namespace));
  return cachedAstModules;
}

async function generateLlms(catalog, contentRoot, siteUrl) {
  const apiMeta = await readJsonIfPresent(path.join(contentRoot, 'apis', 'meta.json'));
  const moduleOrder = (apiMeta?.pages ?? []).filter((entry) => entry !== 'index');
  const startPages = catalog.records.filter(
    (record) => record.slugs.length === 0 || (record.slugs.length === 1 && record.slugs[0] === 'apis'),
  );
  const moduleGroups = new Map();
  const guidePages = [];

  for (const record of catalog.records) {
    if (startPages.includes(record)) continue;
    if (record.slugs[0] === 'apis' && record.slugs[1]) {
      const key = record.slugs[1];
      if (!moduleGroups.has(key)) moduleGroups.set(key, []);
      moduleGroups.get(key).push(record);
    } else {
      guidePages.push(record);
    }
  }

  const lines = [
    '# @kanaries/ml Documentation',
    '',
    '> @kanaries/ml is a zero-dependency, scikit-learn-style classical machine learning library for JavaScript and TypeScript (93/118 sklearn 1.5 estimators, 78.8% parity; 65/88 transformers) running in browsers, Node.js, and edge runtimes.',
    '',
    'Use the Markdown links below or the machine-readable JSON catalog for retrieval and coding. HTML pages are the canonical human-facing documentation. Always prefer props-object constructors (e.g. `new Clusters.KMeans({ n_clusters: 3 })`) and `model.toJSON()` / `loadModel()` for persistence.',
    '',
    'Package: https://www.npmjs.com/package/@kanaries/ml',
    'Repository: https://github.com/Kanaries/ml',
    `Human documentation: ${siteUrl}/docs`,
    `Interactive ML tools: ${siteUrl}/tools`,
    `Algorithm playgrounds: ${siteUrl}/playground`,
    `Agent search: ${siteUrl}/api/agent/search?q={query}&limit={1-20}`,
    `Machine-readable API catalog (JSON): ${siteUrl}/api/agent/catalog.json`,
    `Per-module compact context: ${siteUrl}/llms/{module}.txt`,
    `Full documentation snapshot: ${siteUrl}/llms-full.txt`,
    '',
    '## Start here',
    '',
    ...startPages.sort((a, b) => a.slugs.length - b.slugs.length).map((record) => llmsListItem(record, siteUrl)),
    '',
    '## Quick Task-to-Estimator Routing',
    '',
    '| Task | Recommended @kanaries/ml API | Subpath import | Compact module context |',
    '| --- | --- | --- | --- |',
    `| Classification (tabular) | \`Ensemble.HistGradientBoostingClassifier\`, \`Ensemble.RandomForestClassifier\`, \`Linear.LogisticRegression\`, \`NeuralNetwork.MLPClassifier\`, \`SVM.SVC\` | \`@kanaries/ml/ensemble\`, \`@kanaries/ml/linear\` | ${siteUrl}/llms/ensemble.txt |`,
    `| Regression (tabular / robust) | \`Linear.LinearRegression\`, \`Linear.RidgeRegression\`, \`Linear.LassoRegression\`, \`Linear.HuberRegressor\`, \`Ensemble.HistGradientBoostingRegressor\`, \`NeuralNetwork.MLPRegressor\` | \`@kanaries/ml/linear\`, \`@kanaries/ml/ensemble\` | ${siteUrl}/llms/linear.txt |`,
    `| Clustering & embeddings | \`Clusters.KMeans\`, \`Clusters.EMeans\`, \`Clusters.HDBSCAN\`, \`Clusters.DBSCAN\`, \`Mixture.GaussianMixture\` | \`@kanaries/ml/clusters\`, \`@kanaries/ml/mixture\` | ${siteUrl}/llms/clusters.txt |`,
    `| Anomaly detection | \`Ensemble.IsolationForest\` (1=anomaly, 0=normal), \`Neighbors.LocalOutlierFactor\`, \`Covariance.EllipticEnvelope\`, \`SVM.OneClassSVM\` | \`@kanaries/ml/ensemble\`, \`@kanaries/ml/neighbors\` | ${siteUrl}/llms/ensemble.txt |`,
    `| Dimensionality reduction | \`Decomposition.PCA\`, \`Decomposition.TruncatedSVD\`, \`Decomposition.NMF\`, \`Manifold.TSNE\`, \`Manifold.Isomap\` | \`@kanaries/ml/decomposition\`, \`@kanaries/ml/manifold\` | ${siteUrl}/llms/decomposition.txt |`,
    `| Text & TF-IDF (sparse CSR) | \`FeatureExtraction.TfidfVectorizer\`, \`FeatureExtraction.CountVectorizer\` + \`Bayes.MultinomialNB\` | \`@kanaries/ml/feature_extraction\`, \`@kanaries/ml/bayes\` | ${siteUrl}/llms/feature_extraction.txt |`,
    `| Pipelines & serialization | \`Pipeline\`, \`makePipeline\`, \`ColumnTransformer\`, \`FeatureUnion\`, \`model.toJSON()\`, \`loadModel()\` | \`@kanaries/ml/pipeline\`, \`@kanaries/ml/base\` | ${siteUrl}/llms/pipeline.txt |`,
    `| Metrics & model selection | \`Metrics\` (\`f1Score\`, \`rocAucScore\`, \`confusionMatrix\`, \`r2Score\`), \`utils.ModelSelection.GridSearchCV\`, \`utils.asyncMode\` | \`@kanaries/ml/metrics\`, \`@kanaries/ml/utils\` | ${siteUrl}/llms/metrics.txt |`,
  ];

  if (guidePages.length > 0) {
    lines.push(
      '',
      '## Essential Routing, Migration & Guides',
      '',
      ...guidePages
        .sort((a, b) => {
          const rankDiff = essentialGuideRank(a.htmlPath) - essentialGuideRank(b.htmlPath);
          return rankDiff || a.htmlPath.localeCompare(b.htmlPath);
        })
        .map((record) => llmsListItem(record, siteUrl)),
    );
  }

  lines.push(
    '',
    '## Interactive Browser Tools & Playgrounds',
    '',
    ...INTERACTIVE_TOOLS.map((tool) => `- [${tool.name}](${siteUrl}${tool.path}): ${tool.description}`),
    ...INTERACTIVE_PLAYGROUNDS.map((pg) => `- [${pg.name}](${siteUrl}${pg.path}): ${pg.description}`),
  );

  const orderedModules = [...moduleGroups.keys()].sort((a, b) => {
    const aIndex = moduleOrder.indexOf(a);
    const bIndex = moduleOrder.indexOf(b);
    if (aIndex === -1 && bIndex === -1) return a.localeCompare(b);
    if (aIndex === -1) return 1;
    if (bIndex === -1) return -1;
    return aIndex - bIndex;
  });

  for (const moduleName of orderedModules) {
    const moduleMeta = await readJsonIfPresent(path.join(contentRoot, 'apis', moduleName, 'meta.json'));
    const title = moduleMeta?.title ?? moduleName;
    const metaPages = moduleMeta?.pages ?? [];
    const records = moduleGroups.get(moduleName).sort((a, b) => {
      const order = pageOrder(a, metaPages) - pageOrder(b, metaPages);
      return order || a.title.localeCompare(b.title);
    });
    lines.push(
      '',
      `## ${title}`,
      '',
      `Compact module snapshot: ${siteUrl}/llms/${moduleName}.txt`,
      '',
      ...records.map((record) => llmsListItem(record, siteUrl)),
    );
  }

  return { llms: `${lines.join('\n')}\n`, moduleGroups, guidePages, orderedModules };
}

async function buildAgentCatalog(catalog, renderedByHtmlPath, contentRoot, siteUrl) {
  const [pkg, coverage, sklearnMap] = await Promise.all([
    readJsonIfPresent(path.join(REPO_ROOT, 'package.json')),
    parseCoverageReport(),
    parseSklearnEquivalents(contentRoot),
  ]);
  const astModules = extractAstModules();

  const modules = astModules.map((mod) => {
    const docBase = `/docs/apis/${mod.docSlug}`;
    const docRecord = catalog.byHtmlPath.get(docBase);
    return {
      id: mod.subpath,
      namespace: mod.namespace,
      subpathImport: `@kanaries/ml/${mod.subpath}`,
      llmsUrl: `${siteUrl}/llms/${mod.docSlug}.txt`,
      docsUrl: docRecord ? `${siteUrl}${docRecord.htmlPath}` : `${siteUrl}/docs/apis`,
      markdownUrl: docRecord ? `${siteUrl}${docRecord.markdownPath}` : null,
      symbols: mod.symbols.map((sym) => {
        const eq = sklearnMap.get(`${mod.namespace}.${sym.name}`) ?? sklearnMap.get(sym.name);
        const matchedDoc = eq?.docPath ? catalog.byHtmlPath.get(eq.docPath) : null;
        return {
          ...sym,
          ...(eq ? { sklearnEquivalent: eq.sklearnEquivalent, compatibilityNotes: eq.notes } : {}),
          ...(matchedDoc
            ? { docUrl: `${siteUrl}${matchedDoc.htmlPath}`, markdownUrl: `${siteUrl}${matchedDoc.markdownPath}` }
            : {}),
        };
      }),
    };
  });

  const guides = catalog.records
    .filter((record) => record.htmlPath.startsWith('/docs/guides/') || record.htmlPath === '/docs/sklearn-equivalents')
    .sort((a, b) => {
      const diff = essentialGuideRank(a.htmlPath) - essentialGuideRank(b.htmlPath);
      return diff || a.htmlPath.localeCompare(b.htmlPath);
    })
    .map((record) => ({
      title: record.title,
      description: record.description,
      htmlUrl: `${siteUrl}${record.htmlPath}`,
      markdownUrl: `${siteUrl}${record.markdownPath}`,
    }));

  return {
    schemaVersion: '1.0.0',
    package: {
      name: pkg?.name ?? '@kanaries/ml',
      version: pkg?.version ?? '1.2.0',
      description: pkg?.description ?? '',
      repository: 'https://github.com/Kanaries/ml',
      homepage: `${siteUrl}/docs`,
      npm: 'https://www.npmjs.com/package/@kanaries/ml',
      zeroRuntimeDependencies: true,
      runtimes: ['browser', 'node', 'cloudflare-workers', 'vercel-edge'],
      install: 'npm install @kanaries/ml',
    },
    coverage,
    endpoints: {
      llms: `${siteUrl}/llms.txt`,
      llmsFull: `${siteUrl}/llms-full.txt`,
      llmsModuleTemplate: `${siteUrl}/llms/{module}.txt`,
      search: `${siteUrl}/api/agent/search?q={query}&limit={1-20}`,
      catalog: `${siteUrl}/api/agent/catalog.json`,
    },
    conventions: {
      constructors: 'Prefer single props-object constructors over deprecated positional arguments.',
      serialization: 'Use model.toJSON() and loadModel(json) to persist and restore fitted estimators and Pipelines.',
      isolationForestLabels: 'Ensemble.IsolationForest.predict() returns 1 for anomalies and 0 for normal rows (sklearn returns -1 and 1).',
      subpathImports: 'Import from @kanaries/ml/<module> (e.g. @kanaries/ml/clusters) for lean browser and edge bundles.',
      asyncExecution: 'Wrap synchronous training loops in browser UIs with utils.asyncMode() to execute in a Web Worker.',
    },
    interactiveTools: INTERACTIVE_TOOLS.map((tool) => ({ ...tool, url: `${siteUrl}${tool.path}` })),
    playgrounds: INTERACTIVE_PLAYGROUNDS.map((pg) => ({ ...pg, url: `${siteUrl}${pg.path}` })),
    guides,
    modules,
    stats: {
      moduleCount: modules.length,
      symbolCount: modules.reduce((sum, mod) => sum + mod.symbols.length, 0),
      docPageCount: renderedByHtmlPath.size,
    },
  };
}

export async function generateAgentDocs(options = {}) {
  const contentRoot = path.resolve(options.contentRoot ?? DEFAULT_CONTENT_ROOT);
  const publicRoot = path.resolve(options.publicRoot ?? DEFAULT_PUBLIC_ROOT);
  const siteUrl = normalizeSiteUrl(options.siteUrl ?? process.env.NEXT_PUBLIC_SITE_URL);
  const catalog = await buildCatalog(contentRoot);
  const generatedDocsRoot = path.join(publicRoot, 'docs');
  const generatedLlmsRoot = path.join(publicRoot, 'llms');
  const generatedCatalogPath = path.join(publicRoot, 'api', 'agent', 'catalog.json');
  const fullDocuments = [];
  const renderedByHtmlPath = new Map();

  await Promise.all([
    fs.rm(generatedDocsRoot, { recursive: true, force: true }),
    fs.rm(generatedLlmsRoot, { recursive: true, force: true }),
  ]);

  for (const record of catalog.records) {
    const outputPath = path.join(publicRoot, record.outputRelative);
    const markdown = await renderPage(record, catalog, siteUrl);
    renderedByHtmlPath.set(record.htmlPath, markdown);
    fullDocuments.push(`<!-- Source: ${siteUrl}${record.htmlPath} -->\n\n${markdown.trim()}`);
    await fs.mkdir(path.dirname(outputPath), { recursive: true });
    await fs.writeFile(outputPath, markdown, 'utf8');
  }

  const { llms, moduleGroups, guidePages, orderedModules } = await generateLlms(catalog, contentRoot, siteUrl);
  const llmsFull = `# @kanaries/ml Full Documentation\n\n> Complete agent-readable snapshot. Canonical index: ${siteUrl}/llms.txt\n\n${fullDocuments.join('\n\n---\n\n')}\n`;

  await Promise.all([
    fs.mkdir(publicRoot, { recursive: true }),
    fs.mkdir(generatedLlmsRoot, { recursive: true }),
    fs.mkdir(path.dirname(generatedCatalogPath), { recursive: true }),
  ]);

  const moduleSliceWrites = orderedModules.map(async (moduleName) => {
    const records = moduleGroups.get(moduleName) ?? [];
    const body = records
      .map((record) => `<!-- Source: ${siteUrl}${record.htmlPath} -->\n\n${(renderedByHtmlPath.get(record.htmlPath) ?? '').trim()}`)
      .join('\n\n---\n\n');
    const content = `# @kanaries/ml — ${moduleName} module\n\n> Compact agent-readable module snapshot. Full index: ${siteUrl}/llms.txt\n\n${body}\n`;
    await fs.writeFile(path.join(generatedLlmsRoot, `${moduleName}.txt`), content, 'utf8');
  });

  if (guidePages.length > 0) {
    const guidesBody = guidePages
      .map((record) => `<!-- Source: ${siteUrl}${record.htmlPath} -->\n\n${(renderedByHtmlPath.get(record.htmlPath) ?? '').trim()}`)
      .join('\n\n---\n\n');
    moduleSliceWrites.push(
      fs.writeFile(
        path.join(generatedLlmsRoot, 'guides.txt'),
        `# @kanaries/ml — Essential Guides & Migration\n\n> Compact guides snapshot. Full index: ${siteUrl}/llms.txt\n\n${guidesBody}\n`,
        'utf8',
      ),
    );
  }

  const agentCatalog = await buildAgentCatalog(catalog, renderedByHtmlPath, contentRoot, siteUrl);
  const catalogJson = `${JSON.stringify(agentCatalog, null, 2)}\n`;

  await Promise.all([
    fs.writeFile(path.join(publicRoot, 'llms.txt'), llms, 'utf8'),
    fs.writeFile(path.join(publicRoot, 'llm.txt'), llms, 'utf8'),
    fs.writeFile(path.join(publicRoot, 'llms-full.txt'), llmsFull, 'utf8'),
    fs.writeFile(generatedCatalogPath, catalogJson, 'utf8'),
    ...moduleSliceWrites,
  ]);

  return {
    pageCount: catalog.records.length,
    pages: catalog.records.map(({ body: _body, sourceAbsolute: _sourceAbsolute, ...record }) => record),
    llms,
    llmsFull,
    agentCatalog,
    moduleSlices: orderedModules,
  };
}

const invokedPath = process.argv[1] ? pathToFileURL(path.resolve(process.argv[1])).href : '';
if (invokedPath === import.meta.url) {
  generateAgentDocs()
    .then(({ pageCount }) => {
      process.stdout.write(`Generated ${pageCount} agent-readable documentation pages.\n`);
    })
    .catch((error) => {
      process.stderr.write(`${error.stack ?? error}\n`);
      process.exitCode = 1;
    });
}
