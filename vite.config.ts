import { defineConfig } from 'vite';
import { resolve } from 'path';
import { readFileSync } from 'fs';

// Read package.json to get dependencies
const pkg = JSON.parse(readFileSync('./package.json', 'utf-8'));

const SUBPATH_MODULES = [
  'algebra',
  'base',
  'bayes',
  'calibration',
  'clusters',
  'compose',
  'covariance',
  'cross_decomposition',
  'data',
  'datasets',
  'decomposition',
  'discriminant_analysis',
  'dummy',
  'ensemble',
  'feature_extraction',
  'feature_selection',
  'gaussian_process',
  'impute',
  'isotonic',
  'kernel',
  'linear',
  'manifold',
  'math',
  'matrix',
  'metrics',
  'mixture',
  'multiclass',
  'multioutput',
  'neighbors',
  'neural_network',
  'pipeline',
  'random_projection',
  'semi_supervised',
  'svm',
  'tree',
  'utils',
];

const entry: Record<string, string> = {
  index: resolve(__dirname, 'src/index.ts'),
  ...Object.fromEntries(SUBPATH_MODULES.map((name) => [name, resolve(__dirname, `src/${name}/index.ts`)])),
};

export default defineConfig({
  // Library build configuration
  build: {
    lib: {
      entry,
      formats: ['es', 'cjs'],
      fileName: (format, entryName) => {
        const ext = format === 'es' ? 'mjs' : 'js';
        return entryName === 'index' ? `index.${ext}` : `${entryName}/index.${ext}`;
      },
    },
    outDir: 'build',
    emptyOutDir: true,
    rollupOptions: {
      // Externalize Node.js built-in modules and dependencies
      external: [
        'worker_threads',
        'fs',
        'path',
        'os',
        'crypto',
        'util',
        'stream',
        'events',
        'buffer',
        'url',
        'querystring',
        'http',
        'https',
        'zlib',
        'child_process',
        'cluster',
        'dgram',
        'dns',
        'net',
        'readline',
        'repl',
        'tls',
        'tty',
        'v8',
        'vm',
        'assert',
        ...Object.keys(pkg.dependencies || {}),
        ...Object.keys(pkg.peerDependencies || {}),
      ],
      output: {
        globals: {
          worker_threads: 'worker_threads',
        },
      },
    },
  },
  resolve: {
    extensions: ['.tsx', '.ts', '.js'],
  },
  server: {
    port: 9000,
  },
});
