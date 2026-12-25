import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { DOCS_ROOT, loadEngine } from './loadEngine.mjs';

const FAMILIES_ROOT = path.join(DOCS_ROOT, 'components/demo/families');
const API_ROOT = path.join(DOCS_ROOT, 'content/docs/apis');
// Generous for a slow CI machine. In the browser this work runs in a worker.
const BUDGET_MS = 4000;

const families = [];
for (const name of (await fs.readdir(FAMILIES_ROOT)).sort()) {
  const demos = JSON.parse(await fs.readFile(path.join(FAMILIES_ROOT, name, 'demos.json'), 'utf8'));
  families.push({ name, demos });
}

function findNonFinite(value, at = 'output') {
  if (typeof value === 'number') return Number.isFinite(value) ? null : `${at} is ${value}`;
  if (value === null || typeof value !== 'object') return null;
  if (ArrayBuffer.isView(value)) return findNonFinite(Array.from(value), at);
  for (const [key, child] of Object.entries(value)) {
    const found = findNonFinite(child, `${at}.${key}`);
    if (found) return found;
  }
  return null;
}

function checkInputs(engine, id, inputs) {
  inputs.forEach((input, index) => {
    const label = `${id} input ${index}: ${JSON.stringify(input).slice(0, 200)}`;
    const start = performance.now();
    const output = structuredClone(engine.run(structuredClone(input)));
    const elapsed = performance.now() - start;
    assert.equal(findNonFinite(output), null, label);
    assert.ok(elapsed < BUDGET_MS, `${label} took ${Math.round(elapsed)} ms`);
  });
}

test('demo ids are unique and each demo is on the page it names', async () => {
  const demos = families.flatMap(family => family.demos);
  assert.equal(new Set(demos.map(demo => demo.id)).size, demos.length, 'duplicate demo id');
  for (const { id, page, title, summary } of demos) {
    assert.ok(title && summary, `${id} needs a title and a summary`);
    const file = page.startsWith('playground/') ? path.join(DOCS_ROOT, 'app', page, 'page.tsx') : path.join(API_ROOT, `${page}.mdx`);
    const source = await fs.readFile(file, 'utf8');
    assert.ok(source.includes(`<AlgorithmDemo id="${id}" />`), `${page} does not embed ${id}`);
  }
});

test('demo views leave the library to the worker', async () => {
  for (const { name } of families) {
    for (const file of await fs.readdir(path.join(FAMILIES_ROOT, name), { recursive: true })) {
      if (!/\.tsx?$/.test(file) || path.basename(file) === 'engine.ts' || file.endsWith('.worker.ts')) continue;
      const source = await fs.readFile(path.join(FAMILIES_ROOT, name, file), 'utf8');
      const values = [...source.matchAll(/^(?:import|export)\s+(?!type\b)[^;]*?from '(@kanaries\/ml|\.\/engine)'/gm)];
      assert.deepEqual(values.map(match => match[1]), [], `${name}/${file} must not import these at run time`);
    }
  }
});

for (const [name, file] of [['boundary', 'components/playground/classifierBoundaryEngine.ts'], ['regression', 'components/regressionEngine.ts']]) {
  const engine = await loadEngine(file);
  test(`${name}/shared playground computes finite results for every control setting`, () => {
    const inputs = engine.smokeInputs();
    assert.ok(inputs.length > 1, `${name} needs smoke inputs`);
    checkInputs(engine, name, inputs);
  });
}

for (const { name, demos } of families) {
  const engineFile = `components/demo/families/${name}/engine.ts`;
  const hasEngine = await fs.access(path.join(DOCS_ROOT, engineFile)).then(() => true, () => false);
  if (!demos.length || !hasEngine) continue;
  const engine = await loadEngine(engineFile);
  for (const { id } of demos) {
    test(`${name}/${id} computes finite results for every control setting`, () => {
      const inputs = engine.smokeInputs(id);
      assert.ok(inputs.length > 1, `${id} needs smoke inputs for its default and its extremes`);
      checkInputs(engine, id, inputs);
    });
  }
}
