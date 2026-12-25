import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

export const DOCS_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

/**
 * Bundles a TypeScript module of the docs site and imports it.
 * KANARIES_ML_ENTRY points @kanaries/ml at another build, such as the next major version:
 *   KANARIES_ML_ENTRY=../build/index.mjs node --test scripts/__tests__/demo-engines.test.mjs
 */
export async function loadEngine(file) {
  const entry = process.env.KANARIES_ML_ENTRY;
  const { outputFiles } = await build({
    entryPoints: [path.join(DOCS_ROOT, file)],
    bundle: true, write: false, platform: 'node', format: 'esm', mainFields: ['module', 'main'],
    // Both builds require node:worker_threads through a CommonJS shim that ESM output does not have.
    banner: { js: "import { createRequire } from 'node:module'; const require = createRequire('/');" },
    alias: entry ? { '@kanaries/ml': path.resolve(entry) } : {},
  });
  return import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));
}
